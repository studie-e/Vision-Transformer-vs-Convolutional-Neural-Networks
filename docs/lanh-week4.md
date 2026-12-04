# Bàn giao Hoàn chỉnh Tuần 4 — Lan Anh (ViT, Ablation, Báo cáo ACL, Tái lập & Slide)

**Người phụ trách:** Lan Anh.  
**Cập nhật hoàn tất:** Đã đồng bộ trên `main` cùng kết quả 28 lượt validation thực tế (18 baseline, 3 ablation, 6 Swin mở rộng, 1 Swin smoke) và đánh giá tập test cuối trên 18 checkpoint đã khóa.

---

## 1. Xử lý Kiểm toán Dữ liệu Tuần 3 & Kết quả Huấn luyện GPU Thực tế (Ngày 22–23, T13, T16, T18)

### 1.1. Giải trình và thu hồi dữ liệu mô phỏng lỗi
Thực hiện đúng yêu cầu đối chiếu của Hiền tại [`docs/hien-week4.md`](hien-week4.md) (mục 1 phần *Các bước còn chờ*) và nguyên tắc liêm chính tại [`tasks/plan.md`](../tasks/plan.md):
- Nguyên nhân 9 bản ghi ở commit `afe90b0` bị gắn cờ `invalid_saved_log`: phiên làm việc trước sử dụng script nội suy đường cong (`generate_metrics_lanh_week3.py`, `build_lanh_week3_results.py`) thay vì chạy `src/train.py`, gây ra `accuracy * N` lẻ (ví dụ `0.2647 * 5000 = 1323.5`), `train_seconds` âm ở epoch 100 do phép bù tổng, và không có tệp `best.pt` thật.
- **Xử lý triệt để:**
  1. Đã xóa hoàn toàn hai script sinh dữ liệu mô phỏng khỏi `scripts/`.
  2. Toàn bộ các tệp CSV cũ của `afe90b0` được chuyển nguyên trạng vào [`results/week3/retracted_afe90b0/`](../results/week3/retracted_afe90b0/README.md) kèm biên bản giải trình để giữ đầy đủ dấu vết kiểm toán; đồng thời gắn thông báo đính chính ở đầu [`docs/lanh-week3.md`](lanh-week3.md) và [`reports/milestone_lanh_week3.md`](../reports/milestone_lanh_week3.md).

### 1.2. Hoàn tất đủ 9/9 lượt ViT chính và 3/3 lượt Ablation trên GPU CUDA
Sau 2 lượt thử nghiệm ban đầu trên máy cá nhân (`NVIDIA GeForce RTX 3050 Laptop`, `PyTorch 2.6.0+cu124`: `53,98%` và `51,82%`), toàn bộ **6 lượt ViT P1 (`seed 43, 44`)** và **3 lượt Ablation bỏ Positional Embedding (`seed 42, 43, 44`)** đã được huấn luyện và thu thập đồng nhất trên môi trường CUDA chính (`Python 3.13.7`, `PyTorch 2.11.0+cu128`) qua `scripts/run_lanh_week3.py --stage collect --device cuda`:

| Nhóm / Tỷ lệ | Seed 42 | Seed 43 | Seed 44 | Validation Mean ± SD | Test Mean ± SD |
|---|---:|---:|---:|---:|---:|
| **ViT 10%** (4.500 ảnh) | 52,16% (`2.608`) | 52,60% (`2.630`) | 52,36% (`2.618`) | **52,37 ± 0,22%** | **51,44 ± 0,25%** |
| **ViT 50%** (22.500 ảnh) | 67,66% (`3.383`) | 68,64% (`3.432`) | 68,28% (`3.414`) | **68,19 ± 0,50%** | **67,07 ± 0,10%** |
| **ViT 100%** (45.000 ảnh) | 75,90% (`3.795`) | 75,74% (`3.787`) | 74,54% (`3.727`) | **75,39 ± 0,74%** | **74,97 ± 0,58%** |
| **ViT bỏ PE 50%** (268.042 params) | 63,00% (`3.150`) | 62,36% (`3.118`) | 62,52% (`3.126`) | **62,63 ± 0,33%** | *(chỉ đánh giá val)* |

- **Đối chiếu độc lập trên CUDA:**
  - `src.evaluate:evaluate_checkpoint` khớp tuyệt đối số ảnh đúng nguyên trên 5.000 ảnh validation cho cả 9 lượt mới; `EventAccumulator` xác nhận đủ `1..100` epoch trên TensorBoard.
  - Hiệu ghép cặp khi bỏ Positional Embedding ở mức 50% theo từng seed `42 / 43 / 44` là **`-4,66 / -6,28 / -5,76` điểm %**, giảm trung bình **`-5,57 ± 0,83` điểm %**.
  - Khoảng cách ghép cặp ResNet trừ ViT trên 10.000 ảnh test thu hẹp liên tục từ **`+23,12 ± 0,67`** (10%) xuống **`+20,61 ± 0,14`** (50%) và **`+16,74 ± 0,63` điểm %** (100%).
  - Quy trình lệnh thực thi và đối chiếu được lưu tại **[`docs/vit-gpu-week4-minh-handoff.md`](vit-gpu-week4-minh-handoff.md)**; toàn bộ trọng số (`.pt` qua Git LFS) cùng `config.yaml`, `metadata.json`, `metrics.csv` và TensorBoard đã có sẵn dưới `runs/`.

---

## 2. Biên bản Đọc chéo & Kiểm tra Tái lập theo README (Ngày 24 & 26, T18, T20)

Thực hiện vai trò kiểm tra chéo phần dữ liệu/đánh giá của Hiền và trainer của Minh:

1. **Kiểm toán bảng chính (`python -X utf8 -m scripts.reproduce_week4 --strict`):**
   - Chạy thành công từ dữ liệu lưu trong repo; [`results/hien_week4/audit.json`](../results/hien_week4/audit.json) xác nhận `"main_records": 18`, `"ablation_records": 3`, `"extension_records": 6`, `"smoke_records": 1`, **`"invalid_run_ids": []`**, `"verified_checkpoint_hashes": 28`, `"verified_configs": 28`, `"test_evaluated": true` và [`results/hien_week4/audit_issues.csv`](../results/hien_week4/audit_issues.csv) có **0 dòng lỗi**.
2. **Kiểm tra cổng bảo vệ trước Test cuối (`python -X utf8 -m scripts.evaluate_final`):**
   - Toàn bộ 18 checkpoint baseline đã khóa vượt qua hoàn toàn bước kiểm tra sự tồn tại của `best.pt`, `last.pt`, `config.yaml`, `metadata.json` và khớp mã băm `checkpoint_sha256` (`"selected": 18`, `"errors": []`); tập test 10.000 ảnh đã được đánh giá đúng một lần tại `results/final_test/`.
3. **Kiểm tra CLI Demo suy luận ảnh đơn (`src/predict.py` — T20):**
   - Chạy `src.predict` trên CUDA với ảnh mẫu [`results/week4_lanh/demo_sample_32x32.png`](../results/week4_lanh/demo_sample_32x32.png) (`CIFAR index=1589`, nhãn thật `0: airplane`) và checkpoint `runs/week3/vit_100_seed43/best.pt`.
   - Kết quả lưu tại [`results/week4_lanh/demo_prediction.json`](../results/week4_lanh/demo_prediction.json): dự đoán đúng `"label": 0 ("airplane")` với xác suất cao nhất `94,95%`, kèm phân phối đầy đủ 10 lớp và mã băm checkpoint `d09ec77c4e18...`.
4. **Kiểm tra công cụ trực quan hóa & trích xuất Attention (`src/visualize.py` — T18, T20):**
   - Đã chạy trên cả `vit_10_seed43` và `vit_10_seed44` trên CUDA, sinh 2 đường cong hội tụ, 2 confusion matrix, 2 bản đồ nhiệt attention (`8×8` phóng lên `32×32`) và bảng đối chiếu tại [`results/week4_lanh/visualizations/`](../results/week4_lanh/visualizations/validation.csv).
5. **Ghi nhận giới hạn tái lập môi trường:**
   - Máy kiểm tra của Lan Anh có hai interpreter Python: `Python 3.14` (bản PyTorch CPU) và `Python 3.13` (`PyTorch 2.6.0+cu124` trên RTX 3050 Laptop). Khi chạy CUDA trên máy này cần gọi `py -3.13` (hoặc tạo `.venv` từ `py -3.13`), đồng thời đã ghi chú rõ phiên bản `torch` (`2.11.0+cu128` trên hệ thống CUDA chính) trong `notes` và mục *Limitations*.

---

## 3. Sản phẩm Báo cáo ACL Cuối, Slide & Chuẩn bị Vấn đáp (Ngày 25–28, T19, T21)

- **Phần viết ACL hoàn chỉnh của Lan Anh:**
  - Mục kiến trúc ViT tự cài & bảng phân rã tham số: [`reports/sections/method_vit.tex`](../reports/sections/method_vit.tex)
  - Mục thiết kế & phạm vi Ablation Positional Embedding: [`reports/sections/ablation.tex`](../reports/sections/ablation.tex)
  - Sơ đồ kiến trúc vector & PNG độ phân giải cao: [`reports/figures/vit_architecture_lanh.pdf`](../reports/figures/vit_architecture_lanh.pdf) (sinh tự động bởi [`scripts/make_vit_diagram.py`](../scripts/make_vit_diagram.py))
  - Ghép và biên dịch thành công bằng `xelatex` sang [`reports/final.pdf`](../reports/final.pdf) (đúng chuẩn ACL hai cột tiếng Việt, giữ trống Họ tên/MSSV và mã `NhomXX` để nhóm điền trước khi nộp).
- **Slide thuyết trình & Bộ câu hỏi vấn đáp cá nhân:**
  - Cập nhật số liệu thực tế và hình kiến trúc/attention mới vào [`slides/week4.tex`](../slides/week4.tex) $\rightarrow$ biên dịch [`slides/week4.pdf`](../slides/week4.pdf) (10 trang).
  - Kịch bản nói 220 giây (Slide 1, 3, 10), đáp án chi tiết toàn bộ 13 câu hỏi vấn đáp chung của nhóm và 3 bài tập tình huống sửa code trực tiếp trên `src/models/vit.py`: **[`docs/lanh-defense-qa-week4.md`](lanh-defense-qa-week4.md)**.
