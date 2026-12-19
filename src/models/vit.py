"""Cài đặt Vision Transformer (ViT) dạng Pre-LN cho ảnh nhỏ 32x32, hỗ trợ trích xuất attention."""

import torch
from torch import Tensor, nn

from src.models.resnet import count_parameters


class PatchEmbedding(nn.Module):
    """Chia ảnh thành lưới patch không chồng lấp và chiếu tuyến tính sang không gian nhúng."""

    def __init__(self, image_size: int = 32, patch_size: int = 4,
                 in_channels: int = 3, embed_dim: int = 128):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f'image_size {image_size} không chia hết cho patch_size {patch_size}')
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_size = patch_size
        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        """Biến batch ảnh [B, C, H, W] thành chuỗi token [B, N, D]."""
        return self.projection(x).flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """Khối Multi-Head Self-Attention có lưu lại bản đồ trọng số sau softmax để phân tích."""

    def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim {embed_dim} không chia hết cho num_heads {num_heads}')
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        self._attn_weights: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        """Tính self-attention trên chuỗi [B, N, D] và tách bản sao trọng số khỏi đồ thị đạo hàm."""
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        self._attn_weights = attn.detach()
        attn = self.attn_dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj_dropout(self.out_proj(out))


class MLP(nn.Module):
    """Mạng truyền thẳng hai lớp tuyến tính với hàm kích hoạt GELU ở mỗi khối Transformer."""

    def __init__(self, embed_dim: int = 128, mlp_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Áp dụng phép biến đổi phi tuyến theo từng vị trí token."""
        return self.net(x)


class TransformerBlock(nn.Module):
    """Một tầng Transformer Encoder theo cấu trúc chuẩn hóa trước (Pre-LN)."""

    def __init__(self, embed_dim: int = 128, num_heads: int = 4,
                 mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Cập nhật chuỗi token qua nhánh self-attention và nhánh MLP kèm kết nối tắt."""
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """Mô hình Vision Transformer ghép token CLS, hỗ trợ tắt positional embedding khi làm ablation."""

    def __init__(self, image_size: int = 32, patch_size: int = 4,
                 in_channels: int = 3, num_classes: int = 10,
                 embed_dim: int = 128, depth: int = 4, num_heads: int = 4,
                 mlp_ratio: float = 2.0, dropout: float = 0.1,
                 use_pos_embed: bool = True):
        super().__init__()
        self.use_pos_embed = use_pos_embed
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if use_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        else:
            self.register_buffer('pos_embed', torch.zeros(1, 1 + num_patches, embed_dim))

        self.pos_dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        """Khởi tạo trọng số theo phân phối chuẩn cắt cụt cho token/vị trí và Xavier cho lớp Linear."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.use_pos_embed:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Mã hóa ảnh thành chuỗi token, chạy qua các tầng encoder và phân loại từ token CLS."""
        b = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(b, -1, -1), x], dim=1)
        x = self.pos_dropout(x + self.pos_embed)
        x = self.blocks(x)
        return self.head(self.norm(x[:, 0]))

    def get_attention_weights(self) -> list[Tensor]:
        """Trả về danh sách trọng số attention [B, heads, N, N] của từng tầng sau lượt forward gần nhất."""
        return [
            block.attn._attn_weights
            for block in self.blocks
            if block.attn._attn_weights is not None
        ]


def build_model(config: dict) -> nn.Module:
    """Khởi tạo VisionTransformer từ cấu hình YAML."""
    return VisionTransformer(**config['model']['kwargs'])


__all__ = [
    'PatchEmbedding',
    'MultiHeadSelfAttention',
    'MLP',
    'TransformerBlock',
    'VisionTransformer',
    'count_parameters',
    'build_model',
]
