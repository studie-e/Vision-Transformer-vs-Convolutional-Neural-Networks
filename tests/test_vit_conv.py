# Người đóng góp: Lan Anh (kiểm thử đơn vị cho ViT-Conv: shape, token, tham số <=3%, gradient và attention theo layer/head).
"""Unit tests for ViT-Conv (convolutional stem variant) on CIFAR-10 and CIFAR-100."""

from pathlib import Path

import pytest
import torch
import yaml

from src.models.resnet import count_parameters
from src.models.vit import build_model as build_vit
from src.models.vit_conv import ConvStem, ViTConv, build_model as build_vit_conv


def _load_yaml(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


@pytest.mark.parametrize(
    ('cfg_path', 'num_classes', 'expected_vit_params', 'expected_conv_params'),
    [
        ('configs/extension/vit_conv_cifar10.yaml', 10, 274_282, 280_218),
        ('configs/extension/vit_conv_cifar100.yaml', 100, 283_012, 288_948),
        ('configs/extension/vit_conv_cifar100_smoke_seed44.yaml', 100, 283_012, 288_948),
    ],
)
def test_vit_conv_shapes_tokens_and_parameter_budget(
    cfg_path: str, num_classes: int, expected_vit_params: int, expected_conv_params: int
):
    cfg = _load_yaml(cfg_path)
    assert cfg['model']['factory'] == 'src.models.vit_conv:build_model'
    assert cfg['model']['factory'].split(':')[0].split('.')[-1] == 'vit_conv'

    model = build_vit_conv(cfg)
    assert isinstance(model, ViTConv)
    assert model.grid_size == (8, 8)
    assert model.num_patches == 64
    assert model.num_tokens == 65

    vit_cfg = {
        'model': {
            'factory': 'src.models.vit:build_model',
            'kwargs': {k: v for k, v in cfg['model']['kwargs'].items() if k != 'stem_channels'},
        }
    }
    vit_model = build_vit(vit_cfg)

    vit_params = count_parameters(vit_model)
    conv_params = count_parameters(model)
    assert vit_params == expected_vit_params
    assert conv_params == expected_conv_params
    assert count_parameters(model.stem) == 10_640
    # Ràng buộc kế hoạch Nhóm 20: chênh tham số so với ViT gốc <= 3%.
    rel_diff = abs(conv_params - vit_params) / vit_params
    assert rel_diff <= 0.03

    x = torch.randn(3, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (3, num_classes)
    assert torch.isfinite(logits).all()


def test_vit_conv_gradients_flow_through_stem_and_encoder():
    cfg = _load_yaml('configs/extension/vit_conv_cifar100.yaml')
    model = build_vit_conv(cfg)
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 100, (4,))
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()

    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) > 0
    for name, p in trainable:
        assert p.grad is not None, f'Thiếu gradient tại {name}'
        assert torch.isfinite(p.grad).all(), f'Gradient không hữu hạn tại {name}'


def test_vit_conv_attention_by_layer_and_head():
    cfg = _load_yaml('configs/extension/vit_conv_cifar10.yaml')
    model = build_vit_conv(cfg)
    model.eval()

    with pytest.raises(RuntimeError):
        model.get_attention_map()

    x = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        _ = model(x)

    attns = model.get_attention_weights()
    assert len(attns) == 4
    for layer_idx, w in enumerate(attns):
        assert w.shape == (2, 4, 65, 65)
        assert not w.requires_grad
        row_sums = w.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
        assert torch.equal(model.get_attention_map(layer=layer_idx), w)
        for head_idx in range(4):
            assert torch.equal(model.get_attention_map(layer=layer_idx, head=head_idx), w[:, head_idx])

    stacked = model.get_attention_map()
    assert stacked.shape == (4, 2, 4, 65, 65)
    assert torch.equal(model.get_attention_map(head=2), stacked[:, :, 2])
    assert torch.equal(model.get_attention_map(layer=-1), attns[-1])


def test_vit_conv_nopos_ablation_reduces_exact_pos_embed_params():
    cfg = _load_yaml('configs/extension/vit_conv_cifar10.yaml')
    cfg['model']['kwargs']['use_pos_embed'] = False
    model = build_vit_conv(cfg)
    assert count_parameters(model) == 280_218 - 65 * 96
    assert torch.count_nonzero(model.pos_embed) == 0


def test_conv_stem_validates_arguments():
    with pytest.raises(ValueError, match='patch_size=4'):
        ConvStem(patch_size=8)
    with pytest.raises(ValueError, match='3 số kênh dương'):
        ConvStem(stem_channels=(16, 32))
