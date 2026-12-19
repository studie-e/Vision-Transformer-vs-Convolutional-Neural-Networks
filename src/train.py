"""Bộ huấn luyện mô hình độc lập kiến trúc, hỗ trợ cả chế độ đếm epoch và chế độ đếm bước (Fixed Updates)."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.checkpoint import load_checkpoint, random_state, restore_random_state, save_checkpoint
from src.models.resnet import count_parameters


def seed_everything(seed):
    """Khóa seed toàn cục và bật chế độ thuật toán tất định trên PyTorch/cuDNN."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def sync(device):
    """Chờ hàng đợi nhân CUDA hoàn tất trước khi ghi nhận mốc thời gian."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def run_epoch(model, loader, device, optimizer=None):
    """Chạy một vòng qua toàn bộ DataLoader để cập nhật trọng số (nếu có optimizer) hoặc đánh giá."""
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, samples, steps = 0.0, 0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; inspect data/config before restarting')
            if training:
                loss.backward()
                optimizer.step()

            size = labels.size(0)
            loss_sum += loss.item() * size
            correct += (logits.argmax(1) == labels).sum().item()
            samples += size
            steps += 1

    if samples == 0:
        raise ValueError('Empty DataLoader')
    return {
        'loss': loss_sum / samples,
        'accuracy': correct / samples,
        'samples': samples,
        'steps': steps,
    }


def environment():
    """Thu thập thông tin phiên bản Python/PyTorch/CUDA, trạng thái Git và mã băm thư mục src."""
    def git(*args):
        return subprocess.run(['git', *args], capture_output=True, text=True, check=False).stdout.strip()

    digest = hashlib.sha256()
    for file in sorted(Path('src').rglob('*.py')):
        digest.update(file.as_posix().encode())
        digest.update(file.read_bytes())

    return {
        'python': platform.python_version(),
        'torch': str(torch.__version__),
        'cuda_runtime': torch.version.cuda,
        'platform': platform.platform(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'commit': git('rev-parse', 'HEAD'),
        'git_status': git('status', '--porcelain'),
        'source_sha256': digest.hexdigest(),
    }


def write_metrics(path, history):
    """Ghi toàn bộ danh sách lịch sử huấn luyện ra tệp CSV."""
    if history:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


def _fit_steps(model, train_loader, val_loader, optimizer, config, run_dir, device,
               resume=None, stop_after_step=None):
    """Huấn luyện theo tổng số bước cập nhật cố định và đánh giá định kỳ mỗi eval_every_steps bước."""
    settings = config['training']
    max_steps = int(settings['max_steps'])
    eval_every_steps = int(settings['eval_every_steps'])
    if max_steps < 1 or eval_every_steps < 1:
        raise ValueError('max_steps and eval_every_steps must be positive')
    if stop_after_step is not None and not 1 <= stop_after_step <= max_steps:
        raise ValueError('stop_after_step must lie within [1, max_steps]')

    t_max = int(settings.get('scheduler_t_max', max(1, math.ceil(max_steps / eval_every_steps))))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)

    train_dataset = train_loader.dataset
    n_train = len(train_dataset)
    batch_size = train_loader.batch_size or n_train
    use_random_sampler = isinstance(train_loader.sampler, torch.utils.data.RandomSampler)
    drop_last = bool(getattr(train_loader, 'drop_last', False))
    manifest_sha = getattr(train_loader, 'manifest_sha256', None)

    global_step = 0
    eval_index = 0
    best = -math.inf
    best_epoch = 0
    history = []
    step_state = {
        'pass_indices': [],
        'pass_batch_offset': 0,
        'passes_completed': 0,
        'samples_seen': 0,
        'interval_loss_sum': 0.0,
        'interval_correct': 0,
        'interval_samples': 0,
        'interval_steps': 0,
        'interval_train_seconds': 0.0,
        'interval_epoch_seconds': 0.0,
    }

    if resume:
        state = load_checkpoint(resume)
        if state['config'] != config:
            raise ValueError('Resume config differs; use the original config/horizon')
        if state.get('manifest_sha256') != manifest_sha:
            raise ValueError('Resume manifest differs from checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        global_step = int(state['global_step'])
        eval_index = int(state['epoch'])
        best = float(state['best_val_accuracy'])
        best_epoch = int(state['best_epoch'])
        history = list(state['history'])
        if 'step_state' not in state:
            raise ValueError('Step-based resume requires step_state in last.pt')
        step_state = {k: (list(v) if isinstance(v, list) else v) for k, v in state['step_state'].items()}
        restore_random_state(state['random'], (train_loader, val_loader))

    target_step = stop_after_step if stop_after_step is not None else max_steps
    run_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        metadata = {
            **environment(),
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'parameters': count_parameters(model),
            'device': str(device),
            'config': config,
            'manifest_sha256': manifest_sha,
        }
        (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    if global_step >= target_step:
        return history

    def _build_state_dict():
        return {
            'epoch': eval_index,
            'global_step': global_step,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_val_accuracy': best,
            'best_epoch': best_epoch,
            'config': config,
            'random': random_state((train_loader, val_loader)),
            'history': history,
            'manifest_sha256': manifest_sha,
            'step_state': {k: (list(v) if isinstance(v, list) else v) for k, v in step_state.items()},
        }

    writer = SummaryWriter(str(run_dir / 'tensorboard'), purge_step=global_step + 1 if resume else None)
    last_saved_step = global_step
    try:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        while global_step < target_step:
            if not step_state['pass_indices']:
                if use_random_sampler:
                    gen = train_loader.generator
                    step_state['pass_indices'] = torch.randperm(n_train, generator=gen).tolist()
                else:
                    step_state['pass_indices'] = list(range(n_train))
                step_state['pass_batch_offset'] = 0

            offset = step_state['pass_batch_offset']
            remaining = len(step_state['pass_indices']) - offset
            if drop_last and remaining < batch_size:
                step_state['passes_completed'] += 1
                step_state['pass_indices'] = []
                step_state['pass_batch_offset'] = 0
                continue

            batch_indices = step_state['pass_indices'][offset:offset + batch_size]
            step_state['pass_batch_offset'] = offset + len(batch_indices)
            pass_finished = step_state['pass_batch_offset'] >= len(step_state['pass_indices'])

            sync(device)
            step_started = time.perf_counter()
            images, labels = train_loader.collate_fn([train_dataset[i] for i in batch_indices])
            model.train(True)
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; inspect data/config before restarting')
            loss.backward()
            optimizer.step()
            sync(device)
            step_train_dt = time.perf_counter() - step_started

            size = labels.size(0)
            step_state['interval_loss_sum'] += loss.item() * size
            step_state['interval_correct'] += (logits.argmax(1) == labels).sum().item()
            step_state['interval_samples'] += size
            step_state['interval_steps'] += 1
            step_state['samples_seen'] += size
            step_state['interval_train_seconds'] += step_train_dt
            step_state['interval_epoch_seconds'] += step_train_dt
            global_step += 1

            if pass_finished:
                step_state['passes_completed'] += 1
                step_state['pass_indices'] = []
                step_state['pass_batch_offset'] = 0

            if global_step % eval_every_steps == 0:
                eval_started = time.perf_counter()
                lr = optimizer.param_groups[0]['lr']
                val = run_epoch(model, val_loader, device)
                sync(device)
                model.train(True)
                eval_dt = time.perf_counter() - eval_started

                eval_index += 1
                improved = val['accuracy'] > best
                if improved:
                    best, best_epoch = val['accuracy'], eval_index

                interval_samples = step_state['interval_samples']
                passes_fraction = step_state['passes_completed'] + (
                    step_state['pass_batch_offset'] / n_train if n_train else 0.0
                )
                row = {
                    'epoch': eval_index,
                    'eval_index': eval_index,
                    'global_step': global_step,
                    'passes_completed': step_state['passes_completed'],
                    'passes_fraction': round(passes_fraction, 6),
                    'samples_seen': step_state['samples_seen'],
                    'interval_samples': interval_samples,
                    'interval_steps': step_state['interval_steps'],
                    'lr': lr,
                    'train_loss': step_state['interval_loss_sum'] / interval_samples,
                    'train_accuracy': step_state['interval_correct'] / interval_samples,
                    'val_loss': val['loss'],
                    'val_accuracy': val['accuracy'],
                    'train_seconds': step_state['interval_train_seconds'],
                    'epoch_seconds': step_state['interval_epoch_seconds'] + eval_dt,
                    'peak_cuda_mb': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0,
                }
                history.append(row)
                scheduler.step()

                step_state['interval_loss_sum'] = 0.0
                step_state['interval_correct'] = 0
                step_state['interval_samples'] = 0
                step_state['interval_steps'] = 0
                step_state['interval_train_seconds'] = 0.0
                step_state['interval_epoch_seconds'] = 0.0
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)

                state = _build_state_dict()
                if improved:
                    save_checkpoint(run_dir / 'best.pt', state)
                save_checkpoint(run_dir / 'last.pt', state)
                last_saved_step = global_step
                write_metrics(run_dir / 'metrics.csv', history)
                for key, value in row.items():
                    if key not in ('epoch', 'eval_index', 'global_step'):
                        writer.add_scalar(key, value, global_step)
                writer.flush()
                print(json.dumps(row), flush=True)

        if global_step > last_saved_step:
            save_checkpoint(run_dir / 'last.pt', _build_state_dict())
            write_metrics(run_dir / 'metrics.csv', history)
    finally:
        writer.close()
    return history


def fit(model, train_loader, val_loader, config, run_dir, *, device='cpu',
        resume=None, stop_after_epoch=None, stop_after_step=None):
    """Điều phối quá trình huấn luyện, đánh giá validation, lưu best.pt/last.pt và khôi phục từ last.pt."""
    device, run_dir = torch.device(device), Path(run_dir)
    settings = config['training']
    step_mode = 'max_steps' in settings

    if step_mode:
        if stop_after_epoch is not None:
            raise ValueError('Cannot pass stop_after_epoch in max_steps mode; use stop_after_step')
    else:
        if stop_after_step is not None:
            raise ValueError('stop_after_step requires training.max_steps in config')
        epochs = settings['epochs']
        if epochs < 1 or (stop_after_epoch is not None and not 1 <= stop_after_epoch <= epochs):
            raise ValueError('Epoch bounds must be positive and within the configured horizon')

    if any(loader.num_workers != 0 for loader in (train_loader, val_loader)):
        raise ValueError('Deterministic resume requires DataLoader num_workers=0')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu for a smoke test')
    if resume is None and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f'Run already exists: {run_dir}; resume or choose another --run-dir')
    if resume is not None and Path(resume).resolve() != (run_dir / 'last.pt').resolve():
        raise ValueError('Resume must use last.pt from this run directory')

    seed_everything(config['seed'])
    model.to(device)

    optimizer_name = settings.get('optimizer', 'sgd')
    if optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=settings['lr'],
            momentum=settings.get('momentum', 0.9),
            weight_decay=settings.get('weight_decay', 0),
        )
    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings['lr'],
            weight_decay=settings.get('weight_decay', 0),
        )
    else:
        raise ValueError(f'Unsupported optimizer: {optimizer_name}')

    if step_mode:
        return _fit_steps(
            model, train_loader, val_loader, optimizer, config, run_dir, device,
            resume=resume, stop_after_step=stop_after_step,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    start, global_step, best, best_epoch, history = 0, 0, -math.inf, 0, []

    if resume:
        state = load_checkpoint(resume)
        if state['config'] != config:
            raise ValueError('Resume config differs; use the original config/horizon')
        if state.get('manifest_sha256') != getattr(train_loader, 'manifest_sha256', None):
            raise ValueError('Resume manifest differs from checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, global_step = state['epoch'], state['global_step']
        best, best_epoch, history = state['best_val_accuracy'], state['best_epoch'], state['history']
        restore_random_state(state['random'], (train_loader, val_loader))

    run_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        metadata = {
            **environment(),
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'parameters': count_parameters(model),
            'device': str(device),
            'config': config,
            'manifest_sha256': getattr(train_loader, 'manifest_sha256', None),
        }
        (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        (run_dir / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    end = stop_after_epoch if stop_after_epoch is not None else epochs
    writer = SummaryWriter(str(run_dir / 'tensorboard'), purge_step=start + 1 if resume else None)
    try:
        for epoch in range(start + 1, end + 1):
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            sync(device)
            started = time.perf_counter()
            lr = optimizer.param_groups[0]['lr']
            train = run_epoch(model, train_loader, device, optimizer)
            sync(device)
            train_seconds = time.perf_counter() - started
            val = run_epoch(model, val_loader, device)
            sync(device)

            global_step += train['steps']
            improved = val['accuracy'] > best
            if improved:
                best, best_epoch = val['accuracy'], epoch

            row = {
                'epoch': epoch,
                'global_step': global_step,
                'lr': lr,
                'train_loss': train['loss'],
                'train_accuracy': train['accuracy'],
                'val_loss': val['loss'],
                'val_accuracy': val['accuracy'],
                'train_seconds': train_seconds,
                'epoch_seconds': time.perf_counter() - started,
                'peak_cuda_mb': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0,
            }
            history.append(row)
            scheduler.step()

            state = {
                'epoch': epoch,
                'global_step': global_step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_val_accuracy': best,
                'best_epoch': best_epoch,
                'config': config,
                'random': random_state((train_loader, val_loader)),
                'history': history,
                'manifest_sha256': getattr(train_loader, 'manifest_sha256', None),
            }
            if improved:
                save_checkpoint(run_dir / 'best.pt', state)
            save_checkpoint(run_dir / 'last.pt', state)
            write_metrics(run_dir / 'metrics.csv', history)
            for key, value in row.items():
                if key != 'epoch':
                    writer.add_scalar(key, value, epoch)
            writer.flush()
            print(json.dumps(row), flush=True)
    finally:
        writer.close()
    return history


def factory(path):
    """Nạp hàm khởi tạo mô hình hoặc DataLoader theo định dạng 'module:function'."""
    module, name = path.split(':')
    return getattr(importlib.import_module(module), name)


def main():
    """Đọc cấu hình YAML, khởi tạo mô hình cùng DataLoader và bắt đầu huấn luyện."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--resume')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--stop-after-step', type=int)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    seed_everything(config['seed'])
    model = factory(config['model']['factory'])(config)
    train_loader, val_loader = factory(config['data']['factory'])(config)
    fit(
        model,
        train_loader,
        val_loader,
        config,
        args.run_dir,
        device=args.device,
        resume=args.resume,
        stop_after_epoch=args.stop_after_epoch,
        stop_after_step=args.stop_after_step,
    )


if __name__ == '__main__':
    main()
