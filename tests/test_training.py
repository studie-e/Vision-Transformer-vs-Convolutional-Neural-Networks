"""Kiểm thử bộ huấn luyện theo epoch/bước, khôi phục checkpoint tất định, đánh giá và suy luận đơn ảnh."""

import copy
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from scripts.audit_baselines import load_runs, summarize
from src.checkpoint import load_checkpoint
import src.data as data
from src.evaluate import append_run, build_run_row, checked_config, compute_accuracy, evaluate_checkpoint, protocol_id
import src.models.resnet as resnet
from src.train import fit, run_epoch, seed_everything
import src.visualize as visualize

torch.set_num_threads(1)

EPOCH_CONFIG = {
    'seed': 17,
    'training': {
        'epochs': 3,
        'lr': 0.05,
        'optimizer': 'sgd',
        'momentum': 0.9,
        'weight_decay': 0.0,
    },
}


def _resume_loaders(n_samples=12, batch_size=4):
    """Tạo cặp DataLoader nhỏ có bộ sinh ngẫu nhiên cố định để kiểm thử khôi phục trạng thái."""
    g = torch.Generator().manual_seed(123)
    dataset = TensorDataset(torch.randn(n_samples, 4, generator=g), torch.arange(n_samples) % 2)
    return (
        DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(17)),
        DataLoader(dataset, batch_size=5, generator=torch.Generator().manual_seed(18)),
    )


def _tiny_mlp():
    """Khởi tạo mạng hai tầng có Dropout dùng để kiểm tra đồng bộ RNG khi resume."""
    seed_everything(17)
    return nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.3), nn.Linear(8, 2))


def test_validation_epoch_weights_all_samples_without_mutating_batchnorm():
    """Đảm bảo run_epoch ở chế độ đánh giá giữ nguyên running_mean của BatchNorm và tính đúng trung bình theo mẫu."""
    model = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 2))
    x, y = torch.randn(5, 2), torch.tensor([0, 1, 0, 1, 0])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    before = model[0].running_mean.clone()

    model.eval()
    with torch.no_grad():
        expected_loss = nn.functional.cross_entropy(model(x), y).item()

    result = run_epoch(model, loader, torch.device('cpu'))
    assert result['loss'] == pytest.approx(expected_loss)
    assert result['samples'] == 5
    assert torch.equal(model[0].running_mean, before)
    assert all(p.grad is None for p in model.parameters())


def test_epoch_resume_matches_uninterrupted_training_and_guards_config(tmp_path):
    """So khớp tuyệt đối trọng số, bộ lập lịch LR và RNG khi ngắt rồi khôi phục từ last.pt."""
    full = _tiny_mlp()
    fit(full, *_resume_loaders(), EPOCH_CONFIG, tmp_path / 'full', device='cpu')

    fit(_tiny_mlp(), *_resume_loaders(), EPOCH_CONFIG, tmp_path / 'resumed', device='cpu', stop_after_epoch=1)
    with pytest.raises(FileExistsError):
        fit(_tiny_mlp(), *_resume_loaders(), EPOCH_CONFIG, tmp_path / 'resumed', device='cpu')
    with pytest.raises(ValueError, match='config'):
        fit(
            _tiny_mlp(), *_resume_loaders(), {**EPOCH_CONFIG, 'seed': 99},
            tmp_path / 'resumed', device='cpu', resume=tmp_path / 'resumed' / 'last.pt',
        )

    resumed = _tiny_mlp()
    fit(resumed, *_resume_loaders(), EPOCH_CONFIG, tmp_path / 'resumed',
        device='cpu', resume=tmp_path / 'resumed' / 'last.pt')

    for key, value in full.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)

    a = load_checkpoint(tmp_path / 'full' / 'last.pt')
    b = load_checkpoint(tmp_path / 'resumed' / 'last.pt')
    assert a['global_step'] == b['global_step'] == 9
    assert a['scheduler'] == b['scheduler']
    assert a['best_val_accuracy'] == b['best_val_accuracy']
    rows = list(csv.DictReader((tmp_path / 'resumed' / 'metrics.csv').open(encoding='utf-8')))
    assert [int(r['epoch']) for r in rows] == [1, 2, 3]
    assert (tmp_path / 'resumed' / 'best.pt').exists()
    assert list((tmp_path / 'resumed' / 'tensorboard').glob('events.*'))


def test_resume_rejects_changed_manifest_fingerprint(tmp_path):
    """Chặn tiếp tục huấn luyện khi chữ ký manifest của DataLoader khác với trạng thái lưu trong last.pt."""
    dataset = TensorDataset(torch.ones(4, 2), torch.tensor([0, 1, 0, 1]))
    train_loader = DataLoader(dataset, batch_size=2)
    val_loader = DataLoader(dataset, batch_size=2)
    train_loader.manifest_sha256 = 'original'
    config = {'seed': 42, 'training': {'epochs': 2, 'lr': 0.01, 'optimizer': 'sgd'}}
    fit(nn.Linear(2, 2), train_loader, val_loader, config, tmp_path, device='cpu', stop_after_epoch=1)

    train_loader.manifest_sha256 = 'changed'
    with pytest.raises(ValueError, match='manifest'):
        fit(nn.Linear(2, 2), train_loader, val_loader, config, tmp_path,
            device='cpu', resume=tmp_path / 'last.pt')


def test_fixed_updates_step_boundaries_and_lr_schedule_parity(tmp_path):
    """Kiểm tra ranh giới bước 175/176/177 và đối chiếu lịch cosine LR khớp 100 mốc đánh giá của baseline 50%."""
    cfg = {
        'seed': 17,
        'training': {
            'max_steps': 17600,
            'eval_every_steps': 176,
            'optimizer': 'sgd',
            'lr': 0.05,
            'momentum': 0.9,
            'weight_decay': 0.0,
        },
    }
    fit(_tiny_mlp(), *_resume_loaders(10, 4), cfg, tmp_path / 's175', device='cpu', stop_after_step=175)
    st175 = load_checkpoint(tmp_path / 's175' / 'last.pt')
    assert st175['global_step'] == 175 and len(st175['history']) == 0
    assert not (tmp_path / 's175' / 'best.pt').exists()
    assert st175['step_state']['passes_completed'] == 58 and st175['step_state']['samples_seen'] == 584

    fit(_tiny_mlp(), *_resume_loaders(10, 4), cfg, tmp_path / 's176', device='cpu', stop_after_step=176)
    st176 = load_checkpoint(tmp_path / 's176' / 'last.pt')
    baseline_resnet = load_runs(Path('results/baseline/logs/resnet_50_metrics.csv'))
    assert st176['global_step'] == 176 and len(st176['history']) == 1
    assert (tmp_path / 's176' / 'best.pt').exists()
    assert st176['scheduler']['_last_lr'][0] == pytest.approx(float(baseline_resnet[1]['lr']), rel=0, abs=1e-12)

    fit(_tiny_mlp(), *_resume_loaders(10, 4), cfg, tmp_path / 's177', device='cpu', stop_after_step=177)
    st177 = load_checkpoint(tmp_path / 's177' / 'last.pt')
    assert st177['global_step'] == 177 and st177['step_state']['passes_completed'] == 59
    assert st177['step_state']['samples_seen'] == 590

    for opt_name, lr_csv in (
        ('sgd', Path('results/baseline/logs/resnet_50_metrics.csv')),
        ('adamw', Path('results/baseline/logs/vit_50_metrics.csv')),
    ):
        train_cfg = (
            {'max_steps': 200, 'eval_every_steps': 2, 'optimizer': 'sgd', 'lr': 0.05, 'momentum': 0.9, 'weight_decay': 0.0005}
            if opt_name == 'sgd' else
            {'max_steps': 200, 'eval_every_steps': 2, 'optimizer': 'adamw', 'lr': 0.0003, 'weight_decay': 0.05}
        )
        history = fit(_tiny_mlp(), *_resume_loaders(10, 4), {'seed': 17, 'training': train_cfg},
                      tmp_path / f'lr_{opt_name}', device='cpu')
        expected_lrs = [float(r['lr']) for r in load_runs(lr_csv)]
        actual_lrs = [float(h['lr']) for h in history]
        assert len(actual_lrs) == len(expected_lrs) == 100
        for actual, expected in zip(actual_lrs, expected_lrs, strict=True):
            assert actual == pytest.approx(expected, rel=0, abs=1e-12)


@pytest.mark.parametrize('stop_step', [175, 176, 177])
def test_fixed_updates_resume_across_step_boundaries(tmp_path, stop_step):
    """Đảm bảo khôi phục huấn luyện theo bước tại các mốc trước, đúng và sau điểm đánh giá khớp lượt chạy liền."""
    cfg = {
        'seed': 17,
        'training': {
            'max_steps': 352,
            'eval_every_steps': 176,
            'optimizer': 'adamw',
            'lr': 0.0003,
            'weight_decay': 0.05,
        },
    }
    full = _tiny_mlp()
    fit(full, *_resume_loaders(10, 4), cfg, tmp_path / 'full', device='cpu')

    fit(_tiny_mlp(), *_resume_loaders(10, 4), cfg, tmp_path / f'res_{stop_step}',
        device='cpu', stop_after_step=stop_step)
    resumed = _tiny_mlp()
    fit(resumed, *_resume_loaders(10, 4), cfg, tmp_path / f'res_{stop_step}',
        device='cpu', resume=tmp_path / f'res_{stop_step}' / 'last.pt')

    for key, value in full.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
    a = load_checkpoint(tmp_path / 'full' / 'last.pt')
    b = load_checkpoint(tmp_path / f'res_{stop_step}' / 'last.pt')
    assert a['global_step'] == b['global_step'] == 352
    assert a['step_state']['samples_seen'] == b['step_state']['samples_seen']


def test_evaluator_checks_accuracy_protocol_and_duplicate_exports(tmp_path, monkeypatch):
    """Kiểm tra compute_accuracy, protocol_id, checked_config và chặn ghi trùng lượt đánh giá vào CSV."""
    assert compute_accuracy([0, 1, 2, 3, 4], [0, 1, 2, 9, 9]) == {'accuracy': 0.6, 'correct': 3, 'total': 5}
    with pytest.raises(ValueError):
        compute_accuracy([1, 2], [1])
    with pytest.raises(ValueError):
        compute_accuracy([], [])

    config = yaml.safe_load(Path('configs/baseline/resnet_10_seed42.yaml').read_text(encoding='utf-8'))
    other = copy.deepcopy(config)
    other['data']['split_seed'] = 2027
    other['seed'] = 43
    with pytest.raises(ValueError, match='differs'):
        checked_config({'config': config}, other)
    assert protocol_id(config) == protocol_id(other)
    other['training']['lr'] = 0.1
    assert protocol_id(config) != protocol_id(other)

    class KnownDataset:
        def __init__(self, **kwargs):
            self.targets = [i % 10 for i in range(50_000)]

        def __len__(self):
            return 50_000

        def __getitem__(self, idx):
            label = self.targets[idx]
            return nn.functional.one_hot(torch.tensor(label), 10).float(), label

    monkeypatch.setattr(data.datasets, 'CIFAR10', KnownDataset)
    monkeypatch.setattr(resnet, 'build_model', lambda cfg: nn.Identity())
    split = data.make_splits(2026)
    data.save_manifest(split, tmp_path / 'splits')
    config['data']['splits_dir'] = str(tmp_path / 'splits')
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    ckpt_path = tmp_path / 'best.pt'
    torch.save(
        dict(model={}, config=config, manifest_sha256=data.manifest_digest(split),
             history=[{'train_seconds': 1.0}], best_val_accuracy=1.0, best_epoch=1, global_step=36),
        ckpt_path,
    )
    (tmp_path / 'metadata.json').write_text(
        json.dumps(dict(config=config, commit='fixture', parameters=0,
                        source_sha256='fixture', git_status='')),
        encoding='utf-8',
    )

    result = evaluate_checkpoint(ckpt_path, config)
    assert result['correct'] == result['total'] == 5_000
    row = build_run_row(cfg_path, ckpt_path, result, 'val')
    out_csv = tmp_path / 'runs.csv'
    append_run(row, out_csv)
    with pytest.raises(ValueError, match='Duplicate'):
        append_run(row, out_csv)
    summary = summarize(load_runs(out_csv, 'val'))
    assert summary[0]['mean_accuracy'] == 1.0 and math.isnan(summary[0]['std_accuracy'])


def test_reject_lfs_checkpoint_pointer(tmp_path):
    """Kiểm tra thông báo lỗi khi gặp con trỏ Git LFS."""
    fake_lfs = tmp_path / 'pointer.pt'
    fake_lfs.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 123\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Git LFS'):
        load_checkpoint(fake_lfs)


def test_single_image_predict_cli_matches_saved_demo_output(tmp_path):
    """Đối chiếu dự đoán ảnh mẫu với kết quả đã lưu."""
    ckpt = Path('runs/week2/resnet_d100_s42/best.pt')
    if not ckpt.is_file() or ckpt.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1'):
        pytest.skip('Extract weights.zip to run the saved demo')

    out_json = tmp_path / 'pred.json'
    subprocess.run(
        [
            sys.executable, '-X', 'utf8', '-m', 'src.predict',
            '--image', 'results/baseline/demo/demo_input.png',
            '--checkpoint', 'runs/week2/resnet_d100_s42/best.pt',
            '--device', 'cpu',
            '--out', str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    actual = json.loads(out_json.read_text(encoding='utf-8'))
    expected = json.loads(Path('results/baseline/demo/demo_resnet.json').read_text(encoding='utf-8'))
    assert actual['label'] == expected['label']
    assert actual['class_name'] == expected['class_name']
    assert actual['checkpoint_sha256'] == expected['checkpoint_sha256']
    assert sum(actual['probabilities'].values()) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize('requested,expected', [('cuda', 'cuda'), (None, 'cuda'), ('cpu', 'cpu')])
def test_visualize_inspect_run_routes_evaluation_device(tmp_path, monkeypatch, requested, expected):
    """Kiểm tra inspect_run ưu tiên thiết bị truyền vào hoặc kế thừa thiết bị từ metadata.json."""
    config = {'data': {'split_seed': 2026}, 'model': {'factory': 'src.models.vit:build_model'}}
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    (tmp_path / 'metadata.json').write_text(json.dumps({'device': 'cuda'}), encoding='utf-8')
    with (tmp_path / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['epoch', 'val_accuracy'])
        writer.writeheader()
        writer.writerow({'epoch': 1, 'val_accuracy': 0.5})

    called = []
    monkeypatch.setattr(
        visualize, 'evaluate_checkpoint',
        lambda path, cfg, split='val', device='cpu': (called.append(device) or {'accuracy': 0.5}),
    )
    monkeypatch.setattr(visualize, 'build_run_row', lambda *args: {
        'best_epoch': 1, 'checkpoint_epoch': 1, 'commit': 'fixture', 'params': 1,
        'manifest_sha256': 'fixture', 'checkpoint_sha256': 'fixture', 'protocol_id': 'fixture',
        'global_step': 1, 'train_seconds_total': 1.0, 'ratio': '0.10',
    })
    monkeypatch.setattr(visualize, 'load_manifest', lambda *args: {'subsets': {'0.10': [0, 1]}})
    _, _, row, _ = visualize.inspect_run(tmp_path, device=requested)
    assert called == [expected] and row['evaluation_device'] == expected
