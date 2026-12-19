"""Khởi tạo Swin Transformer cỡ nhỏ từ torchvision cho ảnh 32x32."""

from torchvision.models.swin_transformer import SwinTransformer


def build_model(config: dict):
    """Tạo mô hình Swin Transformer với patch 2x2 và cửa sổ 4x4 từ cấu hình YAML."""
    kwargs = {
        'patch_size': [2, 2],
        'embed_dim': 26,
        'depths': [2, 2, 2],
        'num_heads': [2, 4, 8],
        'window_size': [4, 4],
        'mlp_ratio': 2.0,
        'dropout': 0.0,
        'attention_dropout': 0.0,
        'stochastic_depth_prob': 0.1,
        'num_classes': 10,
    }
    kwargs.update(config['model'].get('kwargs', {}))
    return SwinTransformer(**kwargs)
