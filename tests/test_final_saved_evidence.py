# Người phụ trách: Hiền (kiểm thử khóa danh tính và mã băm của bằng chứng test cuối).
"""Verify saved test evidence without requiring training weights or CUDA."""
import shutil
from pathlib import Path

import pytest

from scripts.reproduce_week4 import load_runs, write_csv
from scripts.week4_tables import check_test


def test_saved_test_identity_cannot_change_with_same_checkpoint_hash(tmp_path):
    audit = tmp_path / 'audit'
    folder = tmp_path / 'test'
    audit.mkdir()
    shutil.copyfile('results/hien_week4/checkpoint_registry.csv', audit / 'checkpoint_registry.csv')
    shutil.copytree('results/final_test', folder)
    check_test(audit, folder)
    rows = load_runs(folder / 'runs.csv')
    rows[0]['ratio'] = '0.50'
    write_csv(folder / 'runs.csv', rows, list(rows[0]))
    with pytest.raises(ValueError, match='identity'):
        check_test(audit, folder)


def test_saved_locked_seed_cannot_change_with_same_hash(tmp_path):
    audit = tmp_path / 'audit'
    folder = tmp_path / 'test'
    audit.mkdir()
    shutil.copyfile('results/hien_week4/checkpoint_registry.csv', audit / 'checkpoint_registry.csv')
    shutil.copytree('results/final_test', folder)
    rows = load_runs(folder / 'selected_registry.csv')
    rows[0]['train_seed'] = '999'
    write_csv(folder / 'selected_registry.csv', rows, list(rows[0]))
    with pytest.raises(ValueError, match='identity'):
        check_test(audit, folder)
