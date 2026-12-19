"""Kiểm thử kiến trúc mô hình, ngân sách tham số, luồng gradient và trích xuất attention."""

from pathlib import Path

import pytest
import torch
from torch import nn
import yaml

from src.models.resnet import CifarResNet, build_model as build_resnet, count_parameters
from src.models.swin import build_model as build_swin
from src.models.vit import (
    MLP,
    MultiHeadSelfAttention,
    PatchEmbedding,
    TransformerBlock,
    build_model as build_vit,
)
from src.models.vit_conv import ConvStem, ViTConv, build_model as build_vit_conv
from src.train import seed_everything

torch.set_num_threads(1)


def _load_yaml(path: str) -> dict:
    """Đọc tệp cấu hình YAML phục vụ khởi tạo mô hình trong bài test."""
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def test_resnet_forward_gradients_and_parameter_counts():
    """Kiểm tra logits, đạo hàm hữu hạn và tổng tham số chuẩn của CifarResNet trên CIFAR-10/100."""
    narrow = CifarResNet(width=8)
    logits = narrow(torch.randn(4, 3, 32, 32))
    assert logits.shape == (4, 10)
    nn.functional.cross_entropy(logits, torch.arange(4)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in narrow.parameters())

    c10_model = build_resnet(_load_yaml('configs/baseline/resnet_10_seed42.yaml'))
    c100_model = build_resnet(_load_yaml('configs/extension/resnet_cifar100.yaml'))
    assert count_parameters(c10_model) == 272_474
    assert count_parameters(c100_model) == 278_324
    assert c100_model(torch.randn(2, 3, 32, 32)).shape == (2, 100)


def test_resnet_can_memorize_small_fixed_batch():
    """Xác nhận CifarResNet hội tụ nhanh trên một lô ảnh cố định."""
    seed_everything(17)
    model = CifarResNet(width=4, blocks_per_stage=1)
    images, labels = torch.randn(8, 3, 32, 32), torch.arange(8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    initial_loss = nn.functional.cross_entropy(model(images), labels).item()

    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
    assert loss.item() < initial_loss / 5


def test_vit_submodules_and_parameter_parity_with_resnet():
    """Kiểm tra kích thước tensor qua từng khối thành phần của ViT và chênh lệch tham số <= 10% so với ResNet."""
    pe = PatchEmbedding(image_size=32, patch_size=4, in_channels=3, embed_dim=96)
    assert pe.num_patches == 64
    assert pe(torch.randn(2, 3, 32, 32)).shape == (2, 64, 96)
    with pytest.raises(ValueError):
        PatchEmbedding(image_size=32, patch_size=5)

    mha = MultiHeadSelfAttention(embed_dim=96, num_heads=4, dropout=0.0)
    tokens = torch.randn(2, 65, 96)
    assert mha(tokens).shape == (2, 65, 96)
    assert mha._attn_weights is not None and mha._attn_weights.shape == (2, 4, 65, 65)
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(embed_dim=96, num_heads=5)

    assert MLP(embed_dim=96, mlp_dim=144)(tokens).shape == (2, 65, 96)
    assert TransformerBlock(embed_dim=96, num_heads=4, mlp_ratio=1.5)(tokens).shape == (2, 65, 96)

    vit = build_vit(_load_yaml('configs/baseline/vit_10_seed42.yaml'))
    vit_params = count_parameters(vit)
    res_params = count_parameters(CifarResNet(width=16, blocks_per_stage=3, num_classes=10))
    assert vit_params == 274_282
    assert abs(vit_params - res_params) / res_params <= 0.10


def test_vit_gradients_attention_extraction_and_ablation_buffer():
    """Kiểm tra backward, chuẩn hóa softmax của trọng số attention và chế độ tắt positional embedding."""
    cfg = _load_yaml('configs/baseline/vit_50_seed42.yaml')
    model = build_vit(cfg)
    logits = model(torch.randn(4, 3, 32, 32))
    assert logits.shape == (4, 10)
    nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3])).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)

    model.eval()
    with torch.no_grad():
        _ = model(torch.randn(2, 3, 32, 32))
    weights = model.get_attention_weights()
    assert len(weights) == 4
    for layer_weights in weights:
        assert layer_weights.shape == (2, 4, 65, 65)
        assert torch.allclose(layer_weights.sum(dim=-1), torch.ones(2, 4, 65), atol=1e-5)

    ablation_model = build_vit(_load_yaml('configs/ablation/ablation_vit_50_seed42.yaml'))
    assert 'pos_embed' not in dict(ablation_model.named_parameters())
    assert 'pos_embed' in dict(ablation_model.named_buffers())
    assert count_parameters(ablation_model) == 268_042
    assert ablation_model(torch.randn(2, 3, 32, 32)).shape == (2, 10)


@pytest.mark.parametrize(
    ('cfg_path', 'num_classes', 'expected_vit_params', 'expected_conv_params'),
    [
        ('configs/extension/vit_conv_cifar10.yaml', 10, 274_282, 280_218),
        ('configs/extension/vit_conv_cifar100.yaml', 100, 283_012, 288_948),
    ],
)
def test_vit_conv_shapes_tokens_and_parameter_budget(
    cfg_path, num_classes, expected_vit_params, expected_conv_params
):
    """Đảm bảo ViT-Conv giữ nguyên 65 token và chỉ tăng không quá 3% tổng số tham số so với ViT gốc."""
    cfg = _load_yaml(cfg_path)
    model = build_vit_conv(cfg)
    assert isinstance(model, ViTConv)
    assert model.grid_size == (8, 8) and model.num_patches == 64 and model.num_tokens == 65

    vit_cfg = {
        'model': {
            'factory': 'src.models.vit:build_model',
            'kwargs': {k: v for k, v in cfg['model']['kwargs'].items() if k != 'stem_channels'},
        }
    }
    vit_params = count_parameters(build_vit(vit_cfg))
    conv_params = count_parameters(model)
    assert vit_params == expected_vit_params
    assert conv_params == expected_conv_params
    assert count_parameters(model.stem) == 10_640
    assert abs(conv_params - vit_params) / vit_params <= 0.03

    logits = model(torch.randn(3, 3, 32, 32))
    assert logits.shape == (3, num_classes) and torch.isfinite(logits).all()


def test_vit_conv_gradients_attention_slicing_and_validation():
    """Kiểm tra gradient qua ConvStem, truy xuất get_attention_map theo layer/head và kiểm tra tham số đầu vào."""
    model = build_vit_conv(_load_yaml('configs/extension/vit_conv_cifar10.yaml'))
    loss = nn.functional.cross_entropy(model(torch.randn(4, 3, 32, 32)), torch.randint(0, 10, (4,)))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    fresh = build_vit_conv(_load_yaml('configs/extension/vit_conv_cifar10.yaml')).eval()
    with pytest.raises(RuntimeError):
        fresh.get_attention_map()
    with torch.inference_mode():
        _ = fresh(torch.randn(2, 3, 32, 32))

    stacked = fresh.get_attention_map()
    assert stacked.shape == (4, 2, 4, 65, 65)
    assert torch.equal(fresh.get_attention_map(head=2), stacked[:, :, 2])
    assert torch.equal(fresh.get_attention_map(layer=1, head=3), stacked[1, :, 3])

    nopos_cfg = _load_yaml('configs/extension/vit_conv_cifar10.yaml')
    nopos_cfg['model']['kwargs']['use_pos_embed'] = False
    nopos = build_vit_conv(nopos_cfg)
    assert count_parameters(nopos) == 280_218 - 65 * 96
    assert torch.count_nonzero(nopos.pos_embed) == 0

    with pytest.raises(ValueError, match='patch_size=4'):
        ConvStem(patch_size=8)
    with pytest.raises(ValueError, match='3 số kênh dương'):
        ConvStem(stem_channels=(16, 32))


def test_swin_transformer_builder_matches_cifar10_budget():
    """Kiểm tra cấu hình Swin Transformer cỡ nhỏ cho ảnh 32x32 có đúng 261.824 tham số."""
    swin = build_swin(_load_yaml('configs/swin/swin_10_seed42.yaml'))
    assert count_parameters(swin) == 261_824
    assert swin(torch.randn(2, 3, 32, 32)).shape == (2, 10)
