"""Biến thể ViT-Conv thay lớp cắt patch độc lập bằng khối tích chập sớm (Convolutional Stem)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.resnet import count_parameters
from src.models.vit import TransformerBlock


class ConvStem(nn.Module):
    """Chuỗi ba tầng tích chập 3x3 (Conv-BN-GELU) và lớp chiếu 1x1 hạ mẫu ảnh 32x32 về lưới 8x8."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 96,
        stem_channels: tuple[int, int, int] | list[int] = (16, 16, 32),
    ):
        super().__init__()
        if patch_size != 4:
            raise ValueError(f'ConvStem hiện khóa tổng stride=4 (patch_size=4), nhận được {patch_size}')
        if image_size % patch_size != 0:
            raise ValueError(f'image_size {image_size} không chia hết cho patch_size {patch_size}')
        if len(stem_channels) != 3 or any(int(c) <= 0 for c in stem_channels):
            raise ValueError(f'stem_channels cần đúng 3 số kênh dương, nhận được {stem_channels}')

        c1, c2, c3 = (int(c) for c in stem_channels)
        self.patch_size = patch_size
        self.grid_size = (image_size // patch_size, image_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.stem_channels = (c1, c2, c3)

        self.conv_stages = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.projection = nn.Conv2d(c3, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        """Biến ảnh [B, 3, 32, 32] thành chuỗi 64 token [B, 64, embed_dim] với vùng tiếp nhận 11x11."""
        x = self.projection(self.conv_stages(x))
        return x.flatten(2).transpose(1, 2)


class ViTConv(nn.Module):
    """Mô hình Vision Transformer sử dụng ConvStem đầu vào và giữ nguyên thân Pre-LN Encoder."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 96,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 1.5,
        dropout: float = 0.1,
        use_pos_embed: bool = True,
        stem_channels: tuple[int, int, int] | list[int] = (16, 16, 32),
    ):
        super().__init__()
        self.use_pos_embed = use_pos_embed
        self.depth = depth
        self.num_heads = num_heads

        self.stem = ConvStem(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            stem_channels=stem_channels,
        )
        self.grid_size = self.stem.grid_size
        self.num_patches = self.stem.num_patches
        self.num_tokens = 1 + self.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        else:
            self.register_buffer('pos_embed', torch.zeros(1, self.num_tokens, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        """Khởi tạo Kaiming cho lớp tích chập, Xavier cho lớp tuyến tính và chuẩn cắt cụt cho nhúng vị trí."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.use_pos_embed:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Tính logits phân loại từ batch ảnh qua ConvStem và các khối Transformer."""
        b = x.shape[0]
        x = self.stem(x)
        x = torch.cat([self.cls_token.expand(b, -1, -1), x], dim=1)
        x = self.pos_dropout(x + self.pos_embed)
        x = self.blocks(x)
        return self.head(self.norm(x[:, 0]))

    def get_attention_weights(self) -> list[Tensor]:
        """Trả về danh sách trọng số attention của từng tầng sau lượt forward gần nhất."""
        return [
            block.attn._attn_weights
            for block in self.blocks
            if block.attn._attn_weights is not None
        ]

    def get_attention_map(self, layer: int | None = None, head: int | None = None) -> Tensor:
        """Truy xuất tensor attention theo chỉ số layer và/hoặc head."""
        weights = self.get_attention_weights()
        if len(weights) != self.depth:
            raise RuntimeError('Cần gọi model(images) trước khi truy xuất attention map.')
        if layer is None:
            stacked = torch.stack(weights, dim=0)
            return stacked if head is None else stacked[:, :, head, :, :]
        selected = weights[layer]
        return selected if head is None else selected[:, head, :, :]


def build_model(config: dict) -> nn.Module:
    """Khởi tạo ViTConv từ cấu hình YAML."""
    kwargs = dict(config['model'].get('kwargs', {}))
    if 'stem_channels' in kwargs:
        kwargs['stem_channels'] = tuple(kwargs['stem_channels'])
    return ViTConv(**kwargs)


__all__ = ['ConvStem', 'ViTConv', 'count_parameters', 'build_model']
