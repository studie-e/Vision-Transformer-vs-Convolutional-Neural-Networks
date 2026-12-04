# Hồ sơ Thực thi GPU CUDA (Tuần 4) — 6 lượt ViT P1 & 3 lượt Ablation (Đã hoàn tất)

**Người phụ trách:** Lan Anh (kiến trúc ViT, cấu hình YAML, các lượt ViT/Ablation và kiểm thử).  
**Môi trường thực thi CUDA:** `torch==2.11.0+cu128`.  
**Đối chiếu & đánh giá cuối:** Hiền (audit, ghép lỗi, attention đa lớp, test cuối).

---

## 1. Trạng thái hoàn tất trên `main`

1. **Toàn bộ 9/9 lượt ViT chính và 3/3 lượt Ablation đã hoàn thành & xác minh độc lập bằng checkpoint thật trên cùng môi trường CUDA (`torch==2.11.0+cu128`):**
   - **3 lượt ViT P0 (`seed=42`, `split_seed=2026`):** `week2_vit_{10,50,100}_seed42` (`52,16% / 67,66% / 75,90%`).
   - **6 lượt ViT P1 (`seed=43, 44`):** `vit_10_seed{43,44}` (`52,60% / 52,36%`), `vit_50_seed{43,44}` (`68,64% / 68,28%`), `vit_100_seed{43,44}` (`75,74% / 74,54%`).
   - **3 lượt Ablation bỏ Positional Embedding ở 50% dữ liệu (T16, 268.042 tham số):** `ablation_vit_50_seed{42,43,44}` (`63,00% / 62,36% / 62,52%`, giảm trung bình `-5,57 ± 0,83` điểm % so với baseline ViT 50%).

2. **Danh sách các cấu hình YAML đã thực thi:**
   - **ViT chính (T13):**
     - `configs/week3/vit_10_seed43.yaml`, `configs/week3/vit_50_seed43.yaml`, `configs/week3/vit_100_seed43.yaml` (`split_seed=2027, seed=43`)
     - `configs/week3/vit_10_seed44.yaml`, `configs/week3/vit_50_seed44.yaml`, `configs/week3/vit_100_seed44.yaml` (`split_seed=2028, seed=44`)
   - **Ablation bỏ Positional Embedding ở 50% dữ liệu (T16, 268.042 tham số):**
     - `configs/week3/ablation_vit_50_seed42.yaml` (`split_seed=2026, seed=42, ratio=0.50`)
     - `configs/week3/ablation_vit_50_seed43.yaml` (`split_seed=2027, seed=43, ratio=0.50`)
     - `configs/week3/ablation_vit_50_seed44.yaml` (`split_seed=2028, seed=44, ratio=0.50`)

---

## 2. Lệnh thực thi chuẩn trên môi trường GPU CUDA

Chạy từ thư mục gốc repo trong môi trường CUDA (`Python 3.13.7`, `torch==2.11.0+cu128`):

### Bước 1: Đồng bộ nhánh và kiểm tra dữ liệu CIFAR-10
```powershell
git fetch origin
git checkout main
git pull origin main
python -X utf8 -m src.data --verify --verify-labels
```

### Bước 2: Chạy 4 lượt ViT 50% và 100% (`seed 43, 44`)
Script `scripts/run_lanh_week3.py` đã được bổ sung cờ `--ratios` để chỉ chạy đúng 4 lượt `50%` và `100%` (tự động hỗ trợ `--resume` nếu ngắt quãng):
```powershell
python -X utf8 -m scripts.run_lanh_week3 --stage train --model vit --ratios 50 100 --device cuda
```
*(Để chạy đủ cả 6 lượt P1 trên cùng môi trường CUDA + `torch 2.11.0+cu128`, chỉ cần bỏ `--ratios 50 100`.)*

### Bước 3: Đối chiếu độc lập và đóng gói ZIP cho ViT
- Nếu đã có đủ cả 6 thư mục `runs/week3/vit_{10,50,100}_seed{43,44}`:
```powershell
python -X utf8 -m scripts.run_lanh_week3 --stage collect --model vit --device cuda
```
- Nếu chỉ thu thập riêng 4 lượt `50%` và `100%`:
```powershell
python -X utf8 -m scripts.run_lanh_week3 --stage collect --model vit --ratios 50 100 --device cuda
```

### Bước 4: Chạy và thu thập 3 lượt Ablation bỏ Positional Embedding (`seed 42, 43, 44`)
```powershell
python -X utf8 -m scripts.run_lanh_week3 --stage train --model ablation --device cuda
python -X utf8 -m scripts.run_lanh_week3 --stage collect --model ablation --device cuda
```
Lệnh `collect --model ablation` sẽ tự động kiểm tra `best.pt` trên CUDA, xác nhận 100 epoch TensorBoard, đóng gói 3 file ZIP kèm `.sha256.txt` tại `runs/handoff/week3/ablation/`, đồng thời ghi `results/week3/ablation_runs.csv`, `results/week3/ablation_summary.csv` và `results/ablation.csv`.

---

## 3. Kết quả nghiệm thu và đánh giá Test cuối (Đã hoàn tất)

Chạy kiểm tra nghiệm thu từ dữ liệu và trọng số đã công bố trên `main` (`git lfs pull`):

```powershell
python -X utf8 -m scripts.reproduce_week4 --strict
python -X utf8 -m scripts.evaluate_final
python -X utf8 -m scripts.check_saved_delivery
```

**Kết quả đã xác nhận:**
1. `results/hien_week4/audit.json` đạt `"main_records": 18`, `"ablation_records": 3`, `"extension_records": 6`, `"invalid_run_ids": []`, `"verified_checkpoint_hashes": 28`, `"verified_configs": 28`, `"test_evaluated": true`.
2. `scripts.evaluate_final` xác nhận `"selected": 18`, `"errors": []`.
3. Tập test 10.000 ảnh đã được khóa và đánh giá một lần duy nhất tại `results/final_test/` (`ViT test`: `51,44 ± 0,25%` / `67,07 ± 0,10%` / `74,97 ± 0,58%`).
