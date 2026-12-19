"""Check the report visualizations without downloading datasets or model weights."""

import torch

from scripts.report_attention import grad_cam, rollout, select_examples
from src.models.resnet import CifarResNet


def test_sample_selection_uses_recall_and_lowest_original_index():
    rows = [
        dict(index=500 * label + i, label=label, vit=label if i < 20 + label else (label + 1) % 10)
        for label in range(10) for i in range(500)
    ]
    chosen = select_examples(list(reversed(rows)))
    assert [r['index'] for r in chosen] == [0, 20, 500, 521, 4000, 4028, 4500, 4529]


def test_rollout_uses_residuals_and_last_layer_on_left():
    early = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
    late = torch.tensor([[0., 0., 1.], [0., 1., 0.], [1., 0., 0.]])
    layers = [m.expand(2, 4, 3, 3) for m in (early, late)]
    result = rollout(layers)
    torch.testing.assert_close(result.sum(-1), torch.ones(2, 3))
    torch.testing.assert_close(result[0, 0], torch.tensor([.25, .25, .5]))


def test_grad_cam_matches_linear_head_over_global_average_pool():
    model = CifarResNet(width=4, blocks_per_stage=1).eval()
    images = torch.randn(3, 3, 32, 32)
    logits, maps = grad_cam(model, images)
    with torch.no_grad():
        torch.testing.assert_close(logits, model(images))
        features = model.stages(model.stem(images))
        weights = model.head.weight[logits.argmax(1)]
        expected = (features * weights[:, :, None, None]).sum(1).relu() / 64
        torch.testing.assert_close(maps, expected)
    assert all(param.grad is None for param in model.parameters())
