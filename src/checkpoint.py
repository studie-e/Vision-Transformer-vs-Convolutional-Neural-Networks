"""Lưu, nạp checkpoint an toàn và chụp/khôi phục trạng thái bộ sinh ngẫu nhiên khi tiếp tục huấn luyện."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def random_state(loaders):
    """Chụp trạng thái RNG hiện tại của Python, NumPy, PyTorch, CUDA và các DataLoader."""
    numpy_state = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'loaders': [loader.generator.get_state() if loader.generator else None for loader in loaders],
    }


def restore_random_state(state, loaders):
    """Khôi phục trạng thái RNG đã lưu cho toàn bộ thư viện và các DataLoader tương ứng."""
    random.setstate(state['python'])
    name, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
    for loader, saved in zip(loaders, state['loaders'], strict=True):
        if (loader.generator is None) != (saved is None):
            raise ValueError('DataLoader generator differs from checkpoint')
        if saved is not None:
            loader.generator.set_state(saved.cpu())


def save_checkpoint(path: Path, state: dict):
    """Ghi checkpoint ra file tạm rồi đổi tên nguyên tử sang đường dẫn đích."""
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    """Nạp checkpoint về CPU ở chế độ weights_only=True và báo lỗi rõ nếu tệp mới là con trỏ Git LFS."""
    ckpt_path = Path(path)
    with ckpt_path.open('rb') as stream:
        header = stream.read(64)
    if header.startswith(b'version https://git-lfs.github.com/spec/v1'):
        raise RuntimeError(
            f'{ckpt_path} đang là con trỏ Git LFS. Hãy giải nén weights.zip theo hướng dẫn trong README.'
        )
    return torch.load(ckpt_path, map_location='cpu', weights_only=True)
