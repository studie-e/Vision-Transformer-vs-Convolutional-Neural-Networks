# Người phụ trách: Hiền (kiểm thử quy tắc kiểm toán log, độ lệch chuẩn mẫu và chế độ strict tuần 4).
import pytest
from scripts.reproduce_week4 import check_history, mean_std


def known_run():
    history = [dict(epoch='1', global_step='36', train_accuracy=str(1000/4500),
                    val_accuracy=str(2608/5000), train_loss='2', val_loss='2',
                    train_seconds='1', epoch_seconds='2', lr='0.0003', peak_cuda_mb='300')]
    row = dict(ratio='0.10', best_epoch='1', total='5000', accuracy=str(2608/5000),
               correct='2608', split='val', global_step='36', train_seconds_total='1')
    return history, row


def test_accuracy_must_correspond_to_integer_number_of_images():
    history, row = known_run()
    assert check_history(history, row, epochs=1) == []
    history[0]['val_accuracy'] = '0.2647'
    assert 'epoch_1:val_accuracy_noninteger_correct' in check_history(history, row, epochs=1)


def test_negative_time_is_rejected():
    history, row = known_run()
    history[0]['train_seconds'] = '-0.09'
    assert 'epoch_1:train_seconds_invalid' in check_history(history, row, epochs=1)


def test_standard_deviation_requires_repeated_seeds():
    assert mean_std([0.7, 0.72, 0.74]) == pytest.approx((0.72, 0.02))
    import math
    assert math.isnan(mean_std([0.7])[1])


def test_strict_collect_rejects_missing_run_config_or_metadata(tmp_path):
    import shutil
    from pathlib import Path
    from scripts.reproduce_week4 import collect

    for rel in ('configs', 'results/splits', 'results/team_week2', 'results/week3'):
        shutil.copytree(Path(rel), tmp_path / rel)
    # Without runs/, non-strict collect checks saved CSV logs only, whereas strict must fail.
    _, non_strict_issues, _ = collect(tmp_path, require_swin=True, strict=False)
    assert non_strict_issues == []
    _, strict_issues, _ = collect(tmp_path, require_swin=True, strict=True)
    issue_names = {item['issue'] for item in strict_issues}
    assert 'missing_config' in issue_names
    assert 'missing_metadata' in issue_names
    assert 'missing_checkpoint' in issue_names


def test_strict_audit_fails_when_checkpoints_exist_but_config_is_missing(tmp_path):
    import hashlib
    import shutil
    from pathlib import Path
    from scripts.reproduce_week4 import collect

    for rel in ('configs', 'results/splits', 'results/team_week2', 'results/week3'):
        shutil.copytree(Path(rel), tmp_path / rel)
    # Create dummy best.pt/last.pt matching expected SHA-256? Even simpler: copy one real run's best.pt/last.pt
    # and omit config.yaml -> strict must still report missing_config.
    for _, _, reg in [collect(tmp_path, require_swin=True, strict=False)]:
        for row in reg:
            ckpt = tmp_path / row['checkpoint_path']
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row['checkpoint_path'], ckpt)
            shutil.copy2(Path(row['checkpoint_path']).with_name('last.pt'), ckpt.with_name('last.pt'))
    _, strict_issues, strict_reg = collect(tmp_path, require_swin=True, strict=True)
    assert all(r['checkpoint_sha256_verified'] for r in strict_reg)
    assert all(not r['config_present'] for r in strict_reg)
    assert any(item['issue'] == 'missing_config' for item in strict_issues)


