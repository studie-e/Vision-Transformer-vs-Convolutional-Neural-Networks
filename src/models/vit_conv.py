# Người đóng góp: Lan Anh (mô hình ViT-Conv với convolutional stem và API lấy attention theo layer/head).
"""Vision Transformer với Convolutional Stem (ViT-Conv) tự cài cho ảnh nhỏ 32×32 (CIFAR-10 / CIFAR-100).

Nguồn ý tưởng: Xiao et al. (2021), "Early Convolutions Help Transformers See Better",
https://arxiv.org/abs/2106.14881.

Thiết kế:
- Thay riêng lớp PatchEmbedding (Conv2d 4×4 stride 4) của src/models/vit.py bằng chuỗi
  tích chập sớm 3×3 (Conv-BN-GELU) kết thúc bằng phép chiếu tuyến tính 1×1.
- Giữ nguyên lưới không gian 8×8 = 64 patch token, 1 token CLS (tổng 65 token),
  positional embedding (hỗ trợ use_pos_embed=False cho ablation), 4 khối Pre-LN
  TransformerBlock (tái sử dụng trực tiếp từ src/models/vit.py) và classification head.
- Tổng số tham số tăng +5.936 so với ViT gốc (+2,16% trên CIFAR-10, +2,10% trên CIFAR-100),
  đạt chặt mục tiêu chênh lệch <= 3%.

Cách lấy attention theo layer và head:
    model.eval()
    logits = model(images)                                # [B, num_classes]
    attns = model.get_attention_weights()                 # list 4 tensor [B, 4, 65, 65]
    layer_head = model.get_attention_map(layer=0, head=2) # [B, 65, 65]
    all_layers = model.get_attention_map()                # [4, B, 4, 65, 65]
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.resnet import count_parameters
from src.models.vit import TransformerBlock


class ConvStem(nn.Module):
    """Convolutional stem 4 tầng hạ mẫu 32×32 → 16×16 → 8×8 và chiếu về embed_dim.

    Chuỗi mặc định stem_channels=(16, 16, 32):
      1. Conv3×3(3→16, s=2, p=1) + BN + GELU  : [B, 16, 16, 16]  (464 params)
      2. Conv3×3(16→16, s=1, p=1) + BN + GELU : [B, 16, 16, 16]  (2.336 params)
      3. Conv3×3(16→32, s=2, p=1) + BN + GELU : [B, 32, 8, 8]    (4.672 params)
      4. Conv1×1(32→96, s=1, p=0, bias=True)  : [B, 96, 8, 8]    (3.168 params)
    Tổng stem: 10.640 tham số (so với 4.704 của PatchEmbedding 4×4).
    """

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
        # Lớp chiếu tuyến tính 1×1 cuối stem (theo khuyến nghị của Xiao et al., 2021).
        self.projection = nn.Conv2d(c3, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        # [B, 3, 32, 32] → [B, c3, 8, 8] → [B, embed_dim, 8, 8] → [B, 64, embed_dim]
        x = self.conv_stages(x)
        x = self.projection(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class ViTConv(nn.Module):
    """Vision Transformer dùng ConvStem thay cho PatchEmbedding, giữ nguyên Encoder và Head."""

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

        # --- Convolutional Stem ---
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

        # --- CLS Token & Positional Embedding (giống hệt ViT gốc) ---
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        else:
            self.register_buffer('pos_embed', torch.zeros(1, self.num_tokens, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)

        # --- Transformer Encoder (tái sử dụng TransformerBlock của ViT gốc) ---
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        # --- Classification Head ---
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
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
        B = x.shape[0]
        x = self.stem(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_dropout(x + self.pos_embed)
        x = self.blocks(x)
        logits = self.head(self.norm(x[:, 0]))
        return logits

    def get_attention_weights(self) -> list[Tensor]:
        """Trả danh sách attention của từng encoder block sau lượt forward gần nhất.

        Returns:
            list[Tensor] độ dài `depth`, mỗi tensor shape [B, num_heads, 65, 65]
            (đã softmax theo trục cuối và detach khỏi đồ thị gradient).
        """
        weights = []
        for block in self.blocks:
            w = block.attn._attn_weights
            if w is not None:
                weights.append(w)
        return weights

    def get_attention_map(self, layer: int | None = None, head: int | None = None) -> Tensor:
        """Truy xuất tiện lợi attention theo chỉ số layer và/hoặc head.

        Args:
            layer: chỉ số block (0..depth-1, hỗ trợ số âm như -1); None lấy toàn bộ [L, B, H, N, N].
            head:  chỉ số head (0..num_heads-1, hỗ trợ số âm); None giữ nguyên trục head.
        """
        weights = self.get_attention_weights()
        if len(weights) != self.depth:
            raise RuntimeError('Cần gọi model(images) trước khi truy xuất attention map.')
        if layer is None:
            stacked = torch.stack(weights, dim=0)  # [L, B, H, N, N]
            return stacked if head is None else stacked[:, :, head, :, :]
        selected = weights[layer]  # [B, H, N, N]
        return selected if head is None else selected[:, head, :, :]


def build_model(config: dict) -> nn.Module:
    """Factory function cho trainer — tạo ViT-Conv từ config YAML.

    Factory chuẩn: `src.models.vit_conv:build_model`
    (tên kiến trúc tự tách theo module là `vit_conv`, khớp với scripts/rq1_effects.py).
    """
    kwargs = dict(config['model'].get('kwargs', {}))
    if 'stem_channels' in kwargs:
        kwargs['stem_channels'] = tuple(kwargs['stem_channels'])
    return ViTConv(**kwargs)
