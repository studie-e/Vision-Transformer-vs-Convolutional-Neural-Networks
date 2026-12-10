# Nhóm 20 · Bàn giao cấu hình 100 epoch, quy ước registry và lịch GPU — Minh

**Người phụ trách:** Nguyễn Nhật Minh (`24022406`, cặp seed `2027/43`).  
**Người tiếp nhận:** Nguyễn Thị Hiền (`24022321`, cặp seed `2028/44`), Nguyễn Thị Lan Anh (`24022256`, cặp seed `2026/42`).  
**Phạm vi:** Gói mở rộng `ViT-Conv` và `CIFAR-100` theo [`Ke_hoach_phan_cong_nhom_20.md`](../Ke_hoach_phan_cong_nhom_20.md). Toàn bộ mã cốt lõi `src/` (ResNet, ViT, ViT-Conv, DataLoader CIFAR-10/100, Evaluator) dùng thống nhất; mọi lượt đánh giá trung gian chỉ dùng `split: val`, khóa chặt `split: test` của CIFAR-100 tới Buổi 15.

---

## 1. Cấu hình 100 epoch đã chốt (ResNet, ViT gốc, ViT-Conv)

Cả hai bộ dữ liệu dùng chung **batch size `128`**, **100 epoch**, lịch giảm tốc độ học **`CosineAnnealingLR(T_max=100)` theo từng epoch**, chọn `best.pt` theo top-1 validation accuracy cao nhất (hòa điểm giữ epoch sớm hơn) và lưu `last.pt` để resume đầy đủ RNG/optimizer/scheduler. **Không đổi công thức tối ưu giữa CIFAR-10 và CIFAR-100.**

| Kiến trúc | Dataset | Factory (`model.factory`) | Optimizer & Hyperparameters đã khóa | Tham số (`10` / `100` lớp) | Tệp YAML mẫu |
|---|---|---|---|---:|---|
| **ResNet** | CIFAR-10 / CIFAR-100 | `src.models.resnet:build_model` | `sgd`, `lr: 0.05`, `momentum: 0.9`, `weight_decay: 0.0005` (`width: 16`, `blocks_per_stage: 3`) | `272.474` / **`278.324`** | [`resnet_cifar100.yaml`](../configs/extension/resnet_cifar100.yaml) |
| **ViT gốc** | CIFAR-10 / CIFAR-100 | `src.models.vit:build_model` | `adamw`, `lr: 0.0003`, `weight_decay: 0.05`, `dropout: 0.1` (`patch_size: 4`, `embed_dim: 96`, `depth: 4`, `num_heads: 4`, `mlp_ratio: 1.5`, `use_pos_embed: true`) | `274.282` / **`283.012`** | [`vit_cifar100.yaml`](../configs/extension/vit_cifar100.yaml) |
| **ViT-Conv** | CIFAR-10 / CIFAR-100 | `src.models.vit_conv:build_model` | `adamw`, `lr: 0.0003`, `weight_decay: 0.05`, `dropout: 0.1` (`stem_channels: [16, 16, 32]`, giữ nguyên encoder/PE/head) | `280.218` / **`288.948`** | [`vit_conv_cifar10.yaml`](../configs/extension/vit_conv_cifar10.yaml), [`vit_conv_cifar100.yaml`](../configs/extension/vit_conv_cifar100.yaml) |

### Lưu ý khóa dữ liệu trong YAML (`data`)
- **CIFAR-10:** `dataset: cifar10`, `splits_dir: results/splits`.
- **CIFAR-100:** `dataset: cifar100`, `splits_dir: results/splits/cifar100` (chuẩn hóa cố định `mean=(0.5071, 0.4867, 0.4408)`, `std=(0.2675, 0.2565, 0.2761)` trong `src/data.py`).
- **Tỷ lệ `ratio`:** Luôn ghi dạng chuỗi `'0.10'`, `'0.50'`, `'1.00'` (không ghi số thực `0.1`/`1.0`) để khớp khóa manifest và hàm kiểm tra giao thức trong `src/evaluate.py` + `scripts/paired_extension.py`.
- **Cặp hạt giống cố định:** `(split_seed=2026, seed=42)` (Lan Anh), `(split_seed=2027, seed=43)` (Minh), `(split_seed=2028, seed=44)` (Hiền).
- **Trọn bộ 36 YAML đã sinh sẵn và kiểm thử tự động:** nằm tại [`configs/extension/runs/`](../configs/extension/runs/) (mỗi tệp đặt tên đúng `{run_id}.yaml`). Ngoài ra có sẵn YAML smoke ResNet seed 43 tại [`configs/extension/resnet_cifar100_smoke_seed43.yaml`](../configs/extension/resnet_cifar100_smoke_seed43.yaml).

---

## 2. Quy ước `run_id`, cấu trúc registry và nơi lưu checkpoint/log

### 2.1. Quy ước đặt tên `run_id`
- **Mẫu chuẩn:** `{dataset}_{architecture}_{pct}_seed{train_seed}`
  - `dataset`: `cifar10` hoặc `cifar100`
  - `architecture`: `resnet`, `vit`, `vit_conv`
  - `pct`: `10`, `50`, `100` (tương ứng `ratio: '0.10'`, `'0.50'`, `'1.00'`)
  - `train_seed`: `42`, `43`, `44` (đi kèm `split_seed = train_seed + 1984`, tức `2026`, `2027`, `2028`)
- Ví dụ cho cặp `2028/44` của Hiền:
  - Mốc A (9 lượt): `cifar10_vit_conv_{10,50,100}_seed44`, `cifar100_resnet_{10,100}_seed44`, `cifar100_vit_{10,100}_seed44`, `cifar100_vit_conv_{10,100}_seed44`.
  - Mốc B (+3 lượt): `cifar100_resnet_50_seed44`, `cifar100_vit_50_seed44`, `cifar100_vit_conv_50_seed44`.
- Lượt smoke, profiling hay thử nghiệm lỗi không ghi vào thư mục run chính hoặc registry chính.

### 2.2. Nơi lưu checkpoint, log, dự đoán và checksum
- **Thư mục run thực nghiệm:** `runs/extension/{run_id}/`
  Mỗi thư mục chứa đúng 6 thành phần bắt buộc:
  1. `config.yaml` (ảnh chụp YAML đã chạy)
  2. `metadata.json` (`python`, `torch`, `cuda_runtime`, `commit`, `git_status`, `source_sha256`, `parameters`, `device`, `manifest_sha256`)
  3. `metrics.csv` (đủ epoch `1..100`, bước cập nhật `3.600 / 17.600 / 35.200`)
  4. `best.pt` (trọng số tại `best_epoch` trên validation)
  5. `last.pt` (trọng số + optimizer + scheduler + RNG tại epoch 100, hỗ trợ `--resume`)
  6. `tensorboard/events.out.tfevents.*` (đủ 100 điểm `val_accuracy`)
  7. Sau khi chạy `collect`, sinh thêm `predictions_val.json` (có `image_ids`, `labels`, `predictions`, `probabilities`, `manifest_sha256`, `checkpoint_sha256`) để Hiền đưa thẳng vào `scripts/paired_extension.py`.
- **Thư mục registry & checksum:** `results/extension/registry/`
  - `seed{42,43,44}_runs.csv`: bảng kiểm toán & đánh giá validation của từng người.
  - `seed{42,43,44}_checksums.json` và `seed{42,43,44}_checksums.sha256.txt`: mã băm SHA-256 của `best.pt`, `last.pt`, `config.yaml`, `metadata.json`, `metrics.csv`, `predictions_val.json` và `manifest_sha256`.
  - `extension_registry.csv`: bảng hợp nhất gồm 18 baseline CIFAR-10 đã khóa (`milestone=baseline_v1`) cộng toàn bộ các lượt `seed{42,43,44}_runs.csv` đã hoàn tất.
  - `rq1_val_input.csv`: bảng rút gọn đúng 9 cột đầu vào cho [`scripts/rq1_effects.py`](../scripts/rq1_effects.py) (`dataset,split,ratio,split_seed,train_seed,architecture,manifest_sha256,correct,total`).
- **Quy tắc đồng bộ Git / LFS:** `.gitattributes` đang theo dõi `runs/**/*.pt` bằng Git LFS và `-text` cho file TensorBoard; khi bàn giao kết quả từng seed cần commit cả trọng số `.pt` (LFS) cùng `config.yaml`, `metadata.json`, `metrics.csv`, `tensorboard/` và thư mục `results/extension/registry/`. Không đưa `predictions_val.json` lớn (~10 MB/run) lên Git nếu vượt dung lượng, hoặc nén bàn giao kèm `seed{s}_checksums.sha256.txt`.

### 2.3. Lược đồ cột trong `seed{s}_runs.csv` và `extension_registry.csv`
`run_id, milestone, dataset, architecture, model, ratio, split, split_seed, train_seed, params, manifest_path, manifest_sha256, config_path, checkpoint_path, checkpoint_sha256, last_checkpoint_sha256, metrics_path, metrics_sha256, predictions_path, predictions_sha256, commit, source_sha256, best_epoch, correct, total, accuracy, global_step, train_seconds_total, device, gpu, python, torch, status, evaluated_utc`

---

## 3. Môi trường thực thi, smoke Buổi 3 & kết quả profiling CUDA thực đo

- **Môi trường chuẩn đã kiểm chứng:** `Python 3.13.7`, `PyTorch 2.11.0+cu128`, CUDA runtime `12.8`, thư mục môi trường `runs/week4_env` (trên Windows gọi qua `runs/week4_env/Scripts/python.exe`).
- **Kiểm tra smoke Buổi 3 (CIFAR-100 seed 43 trên CUDA, 1 epoch, 4.500 ảnh train / 5.000 val):**
  - `resnet` CIFAR-100: `168/5000` (`3,36%`), `peak_cuda_mb = 276,31 MiB`, ma trận nhầm lẫn `(100, 100)`, kiểm tra nạp lại `best.pt` khớp tuyệt đối từng prediction.
  - `vit_conv` CIFAR-100: `116/5000` (`2,32%`), `peak_cuda_mb = 321,68 MiB`, kiểm tra nạp lại `best.pt` khớp tuyệt đối.
  - `scripts.paired_extension` với `--hierarchy results/splits/cifar100/hierarchy.json`: xác nhận bảo toàn tổng lỗi (`resnet`: `intra=397 + inter=4.435 = 4.832`, `top5=15,06%`; `vit_conv`: `intra=271 + inter=4.613 = 4.884`, `top5=10,20%`).
- **Số đo profiling thực tế 1 epoch trên GPU CUDA cục bộ (16 GB VRAM) + dự toán 100 epoch (kèm 15% dự phòng, lưu tại [`profiling_summary.json`](../results/extension/registry/profiling_summary.json)):**

| Dataset & Mô hình | 10% (`epoch_seconds`) | 100% (`epoch_seconds`) | Peak VRAM (`MiB`) | Dự toán 100 ep: 10% / 50% / 100% (có +15% buffer) |
|---|---:|---:|---:|---:|
| `cifar10` · `vit_conv` | `2,504 s` | `10,128 s` | `321,51` | `4,80` / `9,71` / `19,41` phút |
| `cifar100` · `resnet` | `2,651 s` | `10,390 s` | `276,31` | `5,08` / `9,96` / `19,92` phút |
| `cifar100` · `vit` | `2,296 s` | `9,673 s` | `305,96` | `4,40` / `9,27` / `18,54` phút |
| `cifar100` · `vit_conv` | `2,451 s` | `10,061 s` | `321,68` | `4,70` / `9,64` / `19,28` phút |

- **Tổng thời gian dự toán cho mỗi seed (12 lượt Mốc A+B):**
  - Mốc A (9 lượt): **`105,84 phút` (~1,76 giờ)** trên GPU CUDA cục bộ (hoặc ~`3,2–3,9 giờ` trên Colab T4).
  - Mốc B (+3 lượt 50% CIFAR-100): **`28,87 phút` (~0,48 giờ)**.
  - Trọn bộ Mốc A+B (12 lượt): **`134,71 phút` (~2,25 giờ)**. Cả 3 seed = ~`6,7 giờ` GPU (đủ dư địa chạy thêm Mốc C Fixed Updates ~`1,1 giờ` tổng cộng).

---

## 4. Lịch GPU & Lệnh thực thi cho cặp seed `2028/44` của Hiền

### 4.1. Hàng đợi ưu tiên theo buổi (thống nhất cho cả 3 cặp seed `42`, `43`, `44`)
- **Buổi 4 — Mức 10% (4 lượt/người, ~19 phút/seed trên GPU cục bộ):**
  1. `{dataset=cifar10}_vit_conv_10_seed{s}`
  2. `cifar100_resnet_10_seed{s}`
  3. `cifar100_vit_10_seed{s}`
  4. `cifar100_vit_conv_10_seed{s}`
- **Buổi 5–6 — Mức 100% (4 lượt/người, ~77 phút/seed trên GPU cục bộ):**
  5. `cifar10_vit_conv_100_seed{s}`
  6. `cifar100_resnet_100_seed{s}`
  7. `cifar100_vit_100_seed{s}`
  8. `cifar100_vit_conv_100_seed{s}`
- **Buổi 7–8 — Mức 50% (4 lượt/người: 1 Mốc A + 3 Mốc B, ~39 phút/seed):**
  9. `cifar10_vit_conv_50_seed{s}` *(hoàn tất Mốc A)*
  10. `cifar100_resnet_50_seed{s}` *(Mốc B)*
  11. `cifar100_vit_50_seed{s}` *(Mốc B)*
  12. `cifar100_vit_conv_50_seed{s}` *(Mốc B)*

**Quy tắc phối hợp hàng đợi GPU:**
- Nếu chạy trên GPU riêng (Colab/Kaggle hoặc máy cá nhân của Hiền/Lan Anh), mỗi thành viên chạy thẳng cặp seed của mình song song.
- Nếu chạy trên cùng một máy GPU cục bộ của nhóm, **chỉ một tiến trình `src.train` được chạy tại một thời điểm** (`Get-Process python*` trước khi mở lượt mới): ưu tiên xong trọn vẹn **Mốc A+B của seed 43 (Minh) → seed 44 (Hiền) → seed 42 (Lan Anh)**, hoặc ưu tiên xong toàn bộ Mốc A (4 lượt 10% rồi 4 lượt 100%) trước khi mở Mốc B/C. Thời gian runtime và peak VRAM cho bảng chi phí (Buổi 12–13) sẽ do Minh benchmark lại tập trung trên một máy chuẩn duy nhất.

### 4.2. Lệnh chạy trực tiếp cho Hiền (`split_seed=2028`, `train_seed=44`)
Từ thư mục gốc repo:

```powershell
# 1. Kiểm tra dữ liệu CIFAR-100 & các YAML đã khóa
python -X utf8 -m src.data --dataset cifar100 --verify --verify-labels

# 2. Chạy Mốc A trước (9 lượt: 10% -> 100% -> cifar10 50%); tự động resume từ last.pt nếu ngắt giữa chừng
python -X utf8 -m scripts.extension_registry --stage train --seed 44 --milestone A --device cuda

# 3. Thu thập kết quả validation, tạo predictions_val.json, seed44_runs.csv và checksums
python -X utf8 -m scripts.extension_registry --stage collect --seed 44 --milestone A --device cuda

# 4. Khi đủ quota chạy tiếp Mốc B (3 lượt CIFAR-100 50%), sau đó collect --milestone AB và merge registry
python -X utf8 -m scripts.extension_registry --stage train --seed 44 --milestone B --device cuda
python -X utf8 -m scripts.extension_registry --stage collect --seed 44 --milestone AB --device cuda
python -X utf8 -m scripts.extension_registry --stage merge
```

*(Trên máy có môi trường `runs/week4_env`, thay `python` bằng `runs/week4_env/Scripts/python.exe`. Nếu Hiền dùng GPU của máy nhóm cho seed 44, thông báo trước để tránh hai tiến trình cùng giữ GPU.)*

---

## 5. Đường dẫn checkpoint, config, log và checksum của Minh (Seed `2027/43`)

Toàn bộ **12/12 lượt Mốc A+B** của cặp seed `2027/43` (`split_seed=2027`, `train_seed=43`, 100 epoch mỗi lượt) đã huấn luyện hoàn tất trên GPU CUDA, kiểm toán đầy đủ `config.yaml`, `metadata.json`, `metrics.csv`, `last.pt` và `tensorboard/` (`1..100` epoch), và đánh giá lại `best.pt` trên `split: val` (5.000 ảnh, khóa test CIFAR-100):

- **Bảng registry đầy đủ:** [`results/extension/registry/seed43_runs.csv`](../results/extension/registry/seed43_runs.csv)
- **Bảng tổng hợp toàn nhóm (gồm 18 baseline CIFAR-10 + 12 lượt seed 43):** [`extension_registry.csv`](../results/extension/registry/extension_registry.csv) và [`rq1_val_input.csv`](../results/extension/registry/rq1_val_input.csv)
- **Tệp checksum độc lập:** [`seed43_checksums.json`](../results/extension/registry/seed43_checksums.json) · [`seed43_checksums.sha256.txt`](../results/extension/registry/seed43_checksums.sha256.txt)
- *(Ghi chú thời gian cho Hiền: các lượt #6–#12 chạy song song trên GPU để rút ngắn thời gian hoàn thành, nên cột `train_seconds_total` không dùng so tốc độ; phần benchmark tốc độ/VRAM sẽ đo đơn luồng riêng ở Buổi 12–13. Riêng `manifest_sha256` cố định của `2027` là `6a5141049401c5a22f6332f847d076074d136c1a6c181f157873b8c65123d9dd` cho CIFAR-10 và `20ff019c2fb1ae5e8f6a4fe883c96cc3bf759bd355c3b959c4a23662bde6a58e` cho CIFAR-100.)*

| `run_id` | Mốc | Đúng / 5.000 (`val`) | Val Acc | Best Epoch | Thư mục run (`best.pt`, `config.yaml`, `metrics.csv`, `predictions_val.json`) | SHA-256 `best.pt` |
|---|---|---:|---:|---:|---|---|
| `cifar10_vit_conv_10_seed43` | A | `2.660` | **53,20%** | 84 | `runs/extension/cifar10_vit_conv_10_seed43/` | `b659e2158b0147f172f881dd6900017655e4ac7d068112ea6291f557b64e6cd7` |
| `cifar10_vit_conv_50_seed43` | A | `3.394` | **67,88%** | 86 | `runs/extension/cifar10_vit_conv_50_seed43/` | `7d91ebb251a910e15a2c0f0481f0bf6c42b6ba5a7f6abf18c190f99724d38a98` |
| `cifar10_vit_conv_100_seed43` | A | `3.778` | **75,56%** | 90 | `runs/extension/cifar10_vit_conv_100_seed43/` | `7f080dfe71da8b12d00c58b745a4132d0e7cec1975313e68dbb06fe3e7410d2c` |
| `cifar100_resnet_10_seed43` | A | `1.492` | **29,84%** | 85 | `runs/extension/cifar100_resnet_10_seed43/` | `2e1c923df0ff4c2cb617f325dc06100876e03b204deb0907852c003543e0da0e` |
| `cifar100_resnet_50_seed43` | B | `2.937` | **58,74%** | 85 | `runs/extension/cifar100_resnet_50_seed43/` | `81c742b34cf940083842666888cca3f98371127ba5f5b9f81a93a57173f97074` |
| `cifar100_resnet_100_seed43` | A | `3.364` | **67,28%** | 92 | `runs/extension/cifar100_resnet_100_seed43/` | `94c6c31116778dc4d47fb4dca0c9100669bc589cad5e3f3574401b556db7874c` |
| `cifar100_vit_10_seed43` | A | `919` | **18,38%** | 82 | `runs/extension/cifar100_vit_10_seed43/` | `be211b5f146cf3cb5584a96ba68f14a1e4d3d36c91a39f41d0cc39c8936d6163` |
| `cifar100_vit_50_seed43` | B | `1.815` | **36,30%** | 88 | `runs/extension/cifar100_vit_50_seed43/` | `5ff3bdb03d3ac0ea2801d20d1553ead38ef5b21569bd1c08ef66a5545fe05fff` |
| `cifar100_vit_100_seed43` | A | `2.334` | **46,68%** | 84 | `runs/extension/cifar100_vit_100_seed43/` | `64c601d88475ce63db0fce547ee3d9580fbc9f94f48e1642ab082cb918af1232` |
| `cifar100_vit_conv_10_seed43` | A | `1.022` | **20,44%** | 93 | `runs/extension/cifar100_vit_conv_10_seed43/` | `27d6e23192e6366420dabafed57354b08a7cb69a10f63c2bd3efd928fada2bca` |
| `cifar100_vit_conv_50_seed43` | B | `1.816` | **36,32%** | 82 | `runs/extension/cifar100_vit_conv_50_seed43/` | `20794b7729b4ae5078a63efc51535f821c27b82eba5b2dc0436d592312952b61` |
| `cifar100_vit_conv_100_seed43` | A | `2.313` | **46,26%** | 79 | `runs/extension/cifar100_vit_conv_100_seed43/` | `4f0e12e8ea95b12b0911ad010e67d30d4d6cef1db26fe0d47a5b2a78ef77c357` |

- **Kiểm tra ghép cặp sơ bộ trên seed 43 (`scripts/paired_extension.py`, chỉ đọc validation):**
  - CIFAR-100 10%: `ViT` vs `ViT-Conv` (`top-1` `18,38%` vs `20,44%`, $\Delta(10\%, 43) = +2,06$ điểm %; `top-5` `44,14%` vs `46,32%`; cùng đúng `572`, chỉ `ViT-Conv` đúng `450`, chỉ `ViT` đúng `347`, cùng sai `3.631`).
  - CIFAR-100 100%: `ViT` vs `ViT-Conv` (`top-1` `46,68%` vs `46,26%`, $\Delta(100\%, 43) = -0,42$ điểm %; `top-5` `77,24%` vs `76,66%`; cùng đúng `1.820`, chỉ `ViT-Conv` đúng `493`, chỉ `ViT` đúng `514`, cùng sai `2.173`).
  - Với riêng cặp seed `2027/43` trên CIFAR-100: $I(43) = \Delta(10\%, 43) - \Delta(100\%, 43) = +2{,}48$ điểm %; còn chờ ghép đủ cặp `42` (Lan Anh) và `44` (Hiền) trước khi kết luận qua 3 seed.
  - Để kiểm tra chéo mã băm SHA-256 trên máy khác sau khi tải các tệp `runs/extension/*/`, chạy:
    ```powershell
    Get-Content results/extension/registry/seed43_checksums.sha256.txt | ForEach-Object {
        $hash, $path = $_ -split '\s+', 2
        $actual = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()
        if ($actual -ne $hash) { throw "Mismatch: $path" }
    }
    ```
