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

---

## 6. Bàn giao tệp `predictions_val.json` gốc seed 43 & Đối chiếu ID ảnh GPU vs CPU

Toàn bộ **12 tệp dự đoán validation gốc chạy trên CUDA** của seed 43 đã được xuất và đồng bộ theo cùng quy ước của nhóm tại [`results/extension/predictions/`](../results/extension/predictions/) (`{run_id}.json`, lưu qua Git LFS), trùng khớp từng byte và SHA-256 với [`seed43_checksums.json`](../results/extension/registry/seed43_checksums.json) và trường `predictions_sha256` trong `seed43_runs.csv` (mỗi tệp đã tự động được [`scripts/hien_seed_validation.py`](../scripts/hien_seed_validation.py) nhận diện).

- **Hai tệp CIFAR-100 100% Hiền yêu cầu đối chiếu trực tiếp:**
  - `cifar100_vit_100_seed43`: [`results/extension/predictions/cifar100_vit_100_seed43.json`](../results/extension/predictions/cifar100_vit_100_seed43.json) · SHA-256 `d69ec2ea33c6447f799027949642593bd1614ce6ea498f4e0e6310d61ca5b0c0` (`2.334/5.000` đúng trên CUDA).
  - `cifar100_vit_conv_100_seed43`: [`results/extension/predictions/cifar100_vit_conv_100_seed43.json`](../results/extension/predictions/cifar100_vit_conv_100_seed43.json) · SHA-256 `b877187fd53d8437bb93d73f1e75f6be950d1b355f5537fd64856b9e1ce1a20c` (`2.313/5.000` đúng trên CUDA).

- **Đối chiếu từng `image_id` giữa bản CUDA gốc và đánh giá lại trên CPU (`5.000` ảnh validation, lưu tại [`seed43_gpu_cpu_diff.json`](../results/extension/registry/seed43_gpu_cpu_diff.json)):**
  - `cifar100_vit_10_seed43`: `919` (GPU) vs `919` (CPU) — **`0` ảnh lệch nhãn** (`max_abs_prob_diff = 1,23e-3`).
  - `cifar100_vit_conv_10_seed43`: `1.022` (GPU) vs `1.022` (CPU) — **`0` ảnh lệch nhãn** (`max_abs_prob_diff = 3,91e-4`).
  - `cifar100_vit_conv_100_seed43`: `2.313` (GPU) vs `2.313` (CPU) — **`0` ảnh lệch nhãn** (`max_abs_prob_diff = 1,45e-3`).
  - `cifar100_vit_100_seed43`: `2.334` (GPU) vs `2.332` (CPU) — **đúng `3` ảnh cận biên top-2 đổi `argmax`** (`max_abs_prob_diff = 2,52e-3`), làm giảm ròng `2` ảnh đúng trên CPU:

| `val_index` | `image_id` | Nhãn thật | Dự đoán GPU (`p_top1` / `p_alt`) | Dự đoán CPU (`p_top1` / `p_alt`) | `max_prob_diff` | Tác động đếm đúng |
|---:|---:|---|---|---|---|---|
| `810` | `4502` | `16` (`can`) | `10` (`bowl`: `0,2312` vs `0,2310`) | `87` (`television`: `0,2313` vs `0,2306`) | `6,53e-4` | Cả hai sai (`0`) |
| `1917` | `43506` | `38` (`kangaroo`) | `38` (`kangaroo`: `0,11971` vs `0,11963`) | `64` (`possum`: `0,11973` vs `0,11964`) | `1,08e-4` | Đúng GPU $\rightarrow$ sai CPU (`-1`) |
| `3839` | `18536` | `76` (`skyscraper`) | `76` (`skyscraper`: `0,17315` vs `0,17288`) | `23` (`cloud`: `0,17323` vs `0,17313`) | `3,52e-4` | Đúng GPU $\rightarrow$ sai CPU (`-1`) |

---

## 7. Bảng chi phí tính toán RQ3 trên cùng GPU & Cấu hình đo

Toàn bộ phép đo được thực hiện đơn luồng trên một GPU CUDA duy nhất qua [`scripts/benchmark_cost.py`](../scripts/benchmark_cost.py), ghi đầy đủ tại [`cost_benchmark.csv`](../results/extension/registry/cost_benchmark.csv) và [`cost_benchmark.json`](../results/extension/registry/cost_benchmark.json).

### 7.1. Cấu hình đo cố định
- **Phần cứng & Phần mềm:** 1 GPU CUDA (`16.275,75 MiB` VRAM, compute capability `12.0`, `84` multiprocessors), Windows 11, Python `3.13.7`, PyTorch `2.11.0+cu128`, CUDA runtime `12.8`, cuDNN `91900`.
- **Precision & Determinism (khớp `src/train.py`):** `fp32`, `amp=False`, `float32_matmul_precision=highest`, `allow_tf32=False` cho matmul (`cudnn.allow_tf32=True`), `cudnn.benchmark=False`, `cudnn.deterministic=True`, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `seed=43`.
- **Dữ liệu & Lịch lặp:** Tensor tổng hợp `3×32×32` tạo sẵn trên GPU (không tính chi phí `DataLoader`/CPU-to-GPU copy); **50 vòng warm-up** trước khi đặt lại peak stats (`torch.cuda.reset_peak_memory_stats`) và đo **300 vòng lặp** bằng `torch.cuda.Event(enable_timing=True)` kèm `torch.cuda.synchronize()` sau mỗi bước.
- **Đếm MACs/FLOPs (`FlopCounterMode`, `batch_size=1`, ảnh `3×32×32`, quy ước `1 MAC = 2 FLOPs`):**
  - *ResNet:* đếm `aten.convolution`, `aten.addmm`; **chưa đếm** `BatchNorm2d`, `ReLU`, `AdaptiveAvgPool2d`, phép cộng nhánh residual.
  - *ViT:* đếm `aten.convolution`, `aten.addmm`, `aten.bmm`; **chưa đếm** `LayerNorm`, `GELU`, `Dropout`, `Softmax`, chia `scale`, cộng `pos_embed`, phép cộng residual.
  - *ViT-Conv:* đếm `aten.convolution`, `aten.addmm`, `aten.bmm`; **chưa đếm** `BatchNorm2d`, `LayerNorm`, `GELU`, `Dropout`, `Softmax`, chia `scale`, cộng `pos_embed`, phép cộng residual.

### 7.2. Tham số, MACs/FLOPs, Latency, Throughput và Peak Memory

| Dataset | Kiến trúc | Params (`vs ViT`) | MACs (`vs ViT`) | FLOPs | Infer `B=1` (`ms` / `img/s` / `alloc MiB`) | Infer `B=128` (`ms/batch` / `img/s` / `alloc MiB`) | Train step `B=128` (`ms/step` / `img/s` / `alloc MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cifar10` | `resnet` | `272.474` (`-0,66%`) | `40,813M` (`+100,91%`) | `81,626M` | `1,667` / `599,9` / `36,68` | `1,741` / `73.542,0` / `83,60` | `9,536` / `13.422,9` / `275,70` |
| `cifar10` | `vit` | `274.282` (`0,00%`) | `20,314M` (`0,00%`) | `40,628M` | `1,841` / `543,2` / `66,60` | `1,977` / `64.750,9` / `137,33` | `7,674` / `16.680,6` / `305,79` |
| `cifar10` | `vit_conv` | `280.218` (`+2,16%`) | `21,211M` (`+4,42%`) | `42,422M` | `2,011` / `497,2` / `66,63` | `2,311` / `55.384,8` / `137,36` | `10,112` / `12.658,0` / `322,08` |
| `cifar100` | `resnet` | `278.324` (`-1,66%`) | `40,819M` (`+100,86%`) | `81,638M` | `1,755` / `569,7` / `68,70` | `1,860` / `68.833,1` / `115,62` | `9,949` / `12.865,4` / `275,81` |
| `cifar100` | `vit` | `283.012` (`0,00%`) | `20,322M` (`0,00%`) | `40,645M` | `1,909` / `523,8` / `66,63` | `2,059` / `62.171,1` / `137,36` | `7,867` / `16.270,0` / `305,96` |
| `cifar100` | `vit_conv` | `288.948` (`+2,10%`) | `21,219M` (`+4,41%`) | `42,439M` | `2,077` / `481,4` / `66,66` | `2,253` / `56.816,2` / `137,39` | `9,768` / `13.104,6` / `322,26` |

- Lệnh tái lập:
  ```powershell
  runs/week4_env/Scripts/python.exe -X utf8 -m scripts.benchmark_cost --device cuda --warmup 50 --iters 300
  ```

---

## 8. Mốc C (`Fixed Updates` — RQ4: Đối chứng 10% ở 17.600 bước trên CIFAR-10)

> **Công bố phạm vi & thời điểm thực hiện:** Mốc C được triển khai **sau khi nhóm đã hoàn tất và quan sát kết quả đánh giá test chính thức tại commit [`e60fe9a`](https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks/commit/e60fe9a)**. Phạm vi diễn giải chỉ giới hạn trên **`split: val` (`5.000` ảnh)** của **`CIFAR-10`** cho hai kiến trúc baseline **`ResNet`** và **`ViT` gốc** qua 3 cặp seed (`2026/42`, `2027/43`, `2028/44`), không mở rộng sang `ViT-Conv` hay `CIFAR-100`.

### 8.1. Giao thức khớp bước & Kiểm chứng đối chứng
- **Vòng lặp theo bước (`src/train.py::_fit_steps`):** Thay vì dừng ở `100 epoch × 36 bước = 3.600` bước như baseline 10%, huấn luyện kéo dài tới **`max_steps = 17.600`** và đánh giá `val` + bước `CosineAnnealingLR(T_max=100)` mỗi **`eval_every_steps = 176` bước** (`100` lần chọn `best.pt`, hòa giữ mốc sớm hơn).
- **Đối chiếu dãy LR & số mẫu:** Toàn bộ `6/6` lượt đo được **`lr_parity_max_abs_diff = 0.00e+00`** so với dãy `lr` 100 điểm của baseline 50% (`results/team_week2/{resnet,vit}_50_metrics.csv`). Mỗi lượt 10% đi qua **`488` lượt quét đầy đủ + `32` batch đầu của lượt quét `489`**, tổng **`2.200.096` mẫu** (do batch cuối mỗi lượt quét 4.500 ảnh chỉ có 20 mẫu, so với `2.250.000` mẫu của baseline 50% qua 100 epoch).
- **Kiểm thử tự động ([`tests/test_fixed_updates.py`](../tests/test_fixed_updates.py)):** Kiểm tra ranh giới `175 / 176 / 177` bước (không eval/step LR ở `175` và `177`, eval + step đúng 1 lần ở `176`), khớp chính xác 100 điểm `lr` SGD/AdamW với baseline 50%, và resume xác định tại cả `175`, `176`, `177` khớp từng bit (`rtol=0, atol=0`) với lượt chạy liền.

### 8.2. Kết quả từng lượt & Tổng hợp RQ4 (`split: val`, `5.000` ảnh)

| Kiến trúc | Seed (`split/train`) | `10% (3.6k bước)` | `10% Fixed Updates (17.6k)` (best eval / step) | `50% Baseline (17.6k)` | Tăng do thêm bước | Khoảng cách còn lại thuộc dữ liệu | Tỉ lệ phần trăm giải thích bởi số bước |
|---|---|---:|---:|---:|---:|---:|---:|
| `resnet` | `2026 / 42` | `74,24%` (`3.712`) | **`78,54%`** (`3.927`, eval `89` / `15.664`) | `88,40%` (`4.420`) | `+4,30` điểm % | `+9,86` điểm % | `30,37%` |
| `resnet` | `2027 / 43` | `74,14%` (`3.707`) | **`78,66%`** (`3.933`, eval `82` / `14.432`) | `88,28%` (`4.414`) | `+4,52` điểm % | `+9,62` điểm % | `31,97%` |
| `resnet` | `2028 / 44` | `74,64%` (`3.732`) | **`78,86%`** (`3.943`, eval `84` / `14.784`) | `88,28%` (`4.414`) | `+4,22` điểm % | `+9,42` điểm % | `30,94%` |
| **`resnet`** | **Mean ± SD (3 seed)** | **`74,34 ± 0,26%`** | **`78,69 ± 0,16%`** | **`88,32 ± 0,07%`** | **`+4,35 ± 0,16`** | **`+9,63 ± 0,22`** | **`31,09%` / `68,91%`** |
| `vit` | `2026 / 42` | `52,16%` (`2.608`) | **`55,12%`** (`2.756`, eval `30` / `5.280`) | `67,66%` (`3.383`) | `+2,96` điểm % | `+12,54` điểm % | `19,10%` |
| `vit` | `2027 / 43` | `52,60%` (`2.630`) | **`55,10%`** (`2.755`, eval `29` / `5.104`) | `68,64%` (`3.432`) | `+2,50` điểm % | `+13,54` điểm % | `15,59%` |
| `vit` | `2028 / 44` | `52,36%` (`2.618`) | **`55,48%`** (`2.774`, eval `38` / `6.688`) | `68,28%` (`3.414`) | `+3,12` điểm % | `+12,80` điểm % | `19,60%` |
| **`vit`** | **Mean ± SD (3 seed)** | **`52,37 ± 0,22%`** | **`55,23 ± 0,21%`** | **`68,19 ± 0,50%`** | **`+2,86 ± 0,32`** | **`+12,96 ± 0,52`** | **`18,08%` / `81,92%`** |

- **Diễn giải RQ4:** Khi giữ cố định ngân sách **`17.600` bước cập nhật** trên CIFAR-10, tăng số bước từ `3.600` lên `17.600` chỉ bù được **`+4,35 ± 0,16` điểm % (`31,09%`)** cho `ResNet` và **`+2,86 ± 0,32` điểm % (`18,08%`)** cho `ViT` gốc (trong đó `ViT` đạt đỉnh sớm ở bước `5.104–6.688` rồi quá khớp trên tập `4.500` ảnh, còn `ResNet` tiếp tục tăng tới bước `14.432–15.664`). Phần chênh lệch còn lại (**`+9,63 ± 0,22` điểm % / `68,91%`** ở `ResNet` và **`+12,96 ± 0,52` điểm % / `81,92%`** ở `ViT`) thuộc về **lợi thế của nhiều dữ liệu huấn luyện hơn** ở mức 50%.
- **Bằng chứng & Tái lập ([`scripts/fixed_updates_rq4.py`](../scripts/fixed_updates_rq4.py)):**
  - Configs: [`configs/extension/fixed_updates/`](../configs/extension/fixed_updates/) · Runs & Checkpoints: `runs/extension/fixed_updates/` · Predictions: `results/extension/predictions/*_fixed17600_seed*.json`
  - Bảng & Biểu đồ: [`fixed_updates_runs.csv`](../results/extension/fixed_updates/fixed_updates_runs.csv) · [`rq4_comparison.csv`](../results/extension/fixed_updates/rq4_comparison.csv) · [`rq4_learning_curves.csv`](../results/extension/fixed_updates/rq4_learning_curves.csv) · [`rq4_summary.json`](../results/extension/fixed_updates/rq4_summary.json) · [`rq4_learning_curves.png`](../results/extension/fixed_updates/rq4_learning_curves.png) · [`fixed_updates_checksums.sha256.txt`](../results/extension/fixed_updates/fixed_updates_checksums.sha256.txt)
  ```powershell
  runs/week4_env/Scripts/python.exe -X utf8 -m scripts.fixed_updates_rq4 --stage train --device cuda
  runs/week4_env/Scripts/python.exe -X utf8 -m scripts.fixed_updates_rq4 --stage collect --device cuda
  ```
