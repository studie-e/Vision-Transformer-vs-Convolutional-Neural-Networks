# So sánh Vision Transformer và CNN khi thay đổi lượng dữ liệu huấn luyện

**Đề tài 3 · Bài tập lớn môn Học sâu · Nhóm 20**

Python · PyTorch · torchvision · TensorBoard

Trên CIFAR-10, ResNet đạt độ chính xác test cao hơn ViT ở cả ba mức dữ liệu. Khi tăng tập huấn luyện từ 4.500 lên 45.000 ảnh, khoảng cách trung bình thu hẹp từ **23,12 xuống 16,74 điểm phần trăm**. Từ kết quả cơ sở này, nhóm khảo sát tiếp hai câu hỏi mở rộng: chèn khối tích chập vào đầu ViT giúp cải thiện ở quy mô dữ liệu nào, và việc kéo dài số bước cập nhật trên tập nhỏ bù được bao nhiêu phần chênh lệch.

## 1. Tổng quan cấu trúc dự án

Nhóm tự cài đặt Vision Transformer cỡ nhỏ và ResNet kiểu CIFAR bằng PyTorch với ngân sách tham số tương đương (chênh 0,66% trên CIFAR-10), huấn luyện từ đầu trên 10%, 50% và 100% dữ liệu qua ba cặp seed cố định. Phần mở rộng đánh giá biến thể bỏ positional embedding, nhánh Swin Transformer, biến thể lai tích chập ViT-Conv trên cả CIFAR-10 và CIFAR-100, phân rã lỗi phân cấp theo từng ảnh, định lượng bản đồ attention theo tầng, đo độ bền dịch ảnh/chi phí GPU và đối chứng cân bằng 17.600 bước cập nhật.

```text
configs/
  baseline/          18 cấu hình YAML khóa cho ResNet và ViT trên CIFAR-10
  ablation/          3 cấu hình tắt positional embedding của ViT ở mức 50%
  swin/              6 cấu hình Swin Transformer ở mức 10% và 100%
  extension/         Cấu hình mẫu, 36 cấu hình mở rộng (CIFAR-100 / ViT-Conv) và 6 cấu hình Fixed Updates
src/
  models/            Cài đặt CifarResNet, VisionTransformer, ViTConv và bộ khởi tạo Swin
  data.py            Chia phân tầng train/validation lồng nhau, xác thực manifest và tạo DataLoader
  train.py           Bộ huấn luyện tất định hỗ trợ chế độ epoch và chế độ đếm bước (Fixed Updates)
  checkpoint.py      Lưu/nạp checkpoint nguyên tử kèm trạng thái bộ sinh ngẫu nhiên
  evaluate.py        Đánh giá checkpoint trên validation/test và xuất dự đoán từng ảnh
  predict.py         Suy luận đơn ảnh 32x32 từ checkpoint đã lưu
  inspect_model.py   Đếm số tham số mô hình và dò độ rộng kênh
  visualize.py       Vẽ đường cong học, ma trận nhầm lẫn và bản đồ attention
scripts/
  audit_baselines.py Kiểm toán 27 lượt chạy CIFAR-10 và sinh các bảng LaTeX
  evaluate_test.py   Kiểm tra khóa preflight và đánh giá tập test cho baseline cùng phần mở rộng
  extension_registry.py  Quản lý cấu hình, huấn luyện, thu thập và hợp nhất registry 54 lượt chạy
  fixed_updates_rq4.py   Huấn luyện và phân tích đối chứng 17.600 bước cập nhật (RQ4)
  paired_analysis.py     Ghép cặp dự đoán theo ID ảnh, phân rã lỗi CIFAR-100 và tổng hợp RQ1/RQ2/RQ3
  attention_rq2.py       Định lượng khoảng cách, entropy và tỷ trọng cục bộ của attention theo tầng
  spatial_robustness.py  Đo độ bền dịch chuyển ảnh 1, 2, 4 pixel có đệm phản chiếu
  benchmark_cost.py      Đo tham số, MACs/FLOPs, độ trễ, thông lượng và bộ nhớ đỉnh
  plot_figures.py        Vẽ sơ đồ kiến trúc và các biểu đồ thực nghiệm từ CSV
  report_attention.py    Vẽ điểm kiểm thử, chú ý CLS, attention rollout và Grad-CAM
  verify_run_sources.py  Đối chiếu mã nguồn của 69 lượt huấn luyện với lịch sử Git
tests/               Bộ kiểm thử tự động pytest cho dữ liệu, mô hình, huấn luyện, phân tích và tái lập
runs/                Cấu hình, metadata, metrics.csv và log TensorBoard của 69 lượt chạy
results/
  artifacts.json     Danh sách tệp và SHA-256 của từng gói trên GitHub Releases
  splits/            Manifest chỉ số ảnh CIFAR-10, CIFAR-100 và cây phân cấp 20 superclass
  baseline/          Báo cáo kiểm toán, bảng LaTeX, biểu đồ scaling, lỗi ghép cặp và mẫu demo CIFAR-10
  final_test/        Kết quả đánh giá một lần trên tập test CIFAR-10 của 18 mô hình cơ sở
  extension/         Registry 54 lượt chạy, kết quả test mở rộng, attention, độ bền dịch ảnh và RQ4
reports/             Mã nguồn LaTeX định dạng ACL và bản biên dịch final.pdf
slides/              Slide thuyết trình tổng kết của nhóm
```

## 2. Dữ liệu và giao thức chia tập

CIFAR-10 gồm 10 lớp; CIFAR-100 gồm 100 lớp con thuộc 20 superclass (5 lớp con mỗi nhóm). Mỗi bộ dữ liệu có 50.000 ảnh huấn luyện gốc và 10.000 ảnh test chính thức giữ riêng tới bước đánh giá cuối.

- Với mỗi `split_seed`, 50.000 ảnh gốc được tách phân tầng thành 45.000 ảnh train và 5.000 ảnh validation.
- Ba tỷ lệ 10% (4.500 ảnh), 50% (22.500 ảnh) và 100% (45.000 ảnh) được rút phân tầng cân bằng lớp và lồng nhau chặt chẽ: `D_10% ⊂ D_50% ⊂ D_100%`.
- Mọi kiến trúc đối chiếu trực tiếp trên cùng ba cặp `(split_seed, train_seed)` khóa trước: `(2026, 42)`, `(2027, 43)` và `(2028, 44)`.

## 3. Mô hình và thiết lập huấn luyện

| Mô hình | Cấu trúc cho ảnh 32 × 32 | Tham số (CIFAR-10 / CIFAR-100) |
|---|---|---:|
| ResNet | Conv 3 × 3 đầu vào + 3 stage (16 / 32 / 64 kênh, 3 BasicBlock mỗi stage, nhánh tắt chiếu 1 × 1) | 272.474 / 278.324 |
| ViT | Patch 4 × 4 (64 token ảnh + 1 CLS), 4 khối Pre-LN Encoder, 4 head, chiều ẩn 96, MLP 96 → 144 → 96 | 274.282 / 283.012 |
| ViT-Conv | Thay lớp cắt patch bằng 3 tầng Conv 3 × 3 (BN + GELU, vùng tiếp nhận 11 × 11) và Conv 1 × 1, giữ 65 token | 280.218 / 288.948 |

Tất cả lượt chạy chính thức huấn luyện 100 epoch với kích thước lô 128, hàm mất mát cross-entropy và lịch `CosineAnnealingLR` (`T_max=100`). ResNet dùng SGD (`lr=0.05`, `momentum=0.9`, `weight_decay=5e-4`); ViT và ViT-Conv dùng AdamW (`lr=3e-4`, `weight_decay=0.05`, `dropout=0.1`). Checkpoint `best.pt` được chọn theo độ chính xác validation cao nhất (ưu tiên epoch sớm hơn nếu bằng điểm).

## 4. Kết quả chính

**Thí nghiệm cơ sở trên tập test CIFAR-10 (10.000 ảnh, trung bình ± SD mẫu qua 3 cặp seed):**

| Tỷ lệ train | Số ảnh | ResNet (%) | ViT (%) |
|---|---:|---:|---:|
| 10% | 4.500 | 74,56 ± 0,46 | 51,44 ± 0,25 |
| 50% | 22.500 | 87,68 ± 0,04 | 67,07 ± 0,10 |
| 100% | 45.000 | 91,72 ± 0,05 | 74,97 ± 0,58 |

![Đường cong scaling trên tập validation CIFAR-10](results/baseline/figures/validation_scaling.png)

**Tóm tắt bốn câu hỏi nghiên cứu mở rộng:**

| Câu hỏi | Kết quả thực nghiệm |
|---|---|
| RQ1 · Hiệu quả của Convolutional Stem theo lượng dữ liệu | Trên test CIFAR-100, hiệu số ViT-Conv trừ ViT đạt **+1,72 / +0,79 / −0,09 điểm %** ở mức 10% / 50% / 100% (chỉ số tương tác `I = +1,81 ± 1,38` điểm %). Trên CIFAR-10, chênh lệch test xấp xỉ 0 ở cả ba mức. |
| RQ2 · Phân rã lỗi phân cấp và dịch chuyển attention | Ở CIFAR-100 validation 10%, ViT-Conv giảm mạnh lỗi nhầm sang superclass khác (−207, −103, −65 ảnh qua 3 seed). Attention tầng đầu giảm tỷ trọng cục bộ ở cả 10% lẫn 100% dữ liệu. |
| RQ3 · Độ bền dịch chuyển ảnh và chi phí thực thi | ViT-Conv giữ nhãn dự đoán ổn định hơn khi dịch 1–2 pixel, nhưng suy giảm accuracy mạnh hơn ViT tại mốc dịch 4 pixel (đúng 1 bước patch) trong cả 12/12 cặp thử. Chi phí bước huấn luyện tăng 24,2–31,8% và bộ nhớ đỉnh tăng +16,30 MiB. |
| RQ4 · Cân bằng ngân sách 17.600 bước cập nhật | Trên tập thẩm định CIFAR-10, tăng từ 3.600 lên 17.600 bước ở mức 10% thu hẹp **31,09% khoảng cách 10%–50% ở ResNet** và **18,08% ở ViT** khi chọn mốc tốt nhất. Nếu dùng mốc cuối, ViT chỉ thu hẹp 4,08%. |

Chi tiết phương pháp và bảng biểu xem tại [báo cáo PDF](reports/final.pdf) và [slide thuyết trình](slides/Nhom20_Slide_Thuyet_Trinh.pdf).

## 5. Hướng dẫn cài đặt và tái lập

Dự án đã được kiểm chứng trên Windows với Python 3.13.7 và PyTorch 2.11.0+cu128 (các lệnh kiểm thử đơn vị và suy luận demo chạy trực tiếp được trên CPU).

### Tải trọng số và dự đoán

**[Tải từ Google Drive của Nhóm 20](https://drive.google.com/drive/folders/15__0fNJYstx5irkEjftl-nrc08vheCpe)** · 4 gói ZIP và `SHA256SUMS.txt` (khoảng 818 MB).

Sau khi clone hoặc cập nhật nhánh `main` từ bản dùng Git LFS, hãy giải nén các gói cần dùng vào thư mục dự án. Git không còn theo dõi 219 tệp này.

Nếu Drive yêu cầu quyền truy cập, bạn có thể tải ngay các gói tương ứng từ GitHub Releases bên dưới.

| Gói | Nội dung |
|---|---|
| `weights.zip` | 138 checkpoint gồm `best.pt` và `last.pt` của 69 lượt huấn luyện |
| `predictions-val.zip` | 42 tệp dự đoán trên tập thẩm định |
| `predictions-test.zip` | 36 tệp dự đoán trên tập kiểm thử |
| `baseline-paired.zip` | 3 bảng đối chiếu lỗi theo từng ảnh CIFAR-10 |

Khi giải nén, giữ nguyên cấu trúc `runs/` và `results/`. Demo chỉ cần `weights.zip`. Để khôi phục đủ 219 tệp, tải cả bốn gói. Có thể đối chiếu mã SHA-256 của từng gói với `SHA256SUMS.txt` trước khi giải nén.

**Tải dự phòng từ GitHub Releases**

[Trọng số 69 lượt chạy](https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks/releases/download/nhom20-detai03-artifacts-v1/weights.zip) · [Dự đoán validation](https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks/releases/download/nhom20-detai03-artifacts-v1/predictions-val.zip) · [Dự đoán test](https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks/releases/download/nhom20-detai03-artifacts-v1/predictions-test.zip) · [Lỗi ghép cặp CIFAR-10](https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks/releases/download/nhom20-detai03-artifacts-v1/baseline-paired.zip) · [SHA-256](https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks/releases/download/nhom20-detai03-artifacts-v1/SHA256SUMS.txt)

### Cài đặt môi trường

```powershell
git clone https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks.git
cd Vision-Transformer-vs-Convolutional-Neural-Networks
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

**Chạy demo suy luận một ảnh 32 × 32 trên CPU:**

```powershell
python -m src.predict --image results/baseline/demo/demo_input.png --checkpoint runs/week2/resnet_d100_s42/best.pt --device cpu
```

**Kiểm tra manifest dữ liệu và huấn luyện thử một cấu hình baseline:**

```powershell
python -X utf8 -m src.data --dataset cifar10 --verify --verify-labels
python -X utf8 -m src.data --dataset cifar100 --verify --verify-labels
python -m src.train --config configs/baseline/vit_10_seed42.yaml --run-dir runs/repro_vit10_seed42
```

**Vẽ đường cong độ chính xác và bản đồ chú ý** với CIFAR-10 gốc trong `data/`, `weights.zip` và `baseline-paired.zip` đã giải nén

```powershell
python -m scripts.report_attention
```

Biểu đồ đọc điểm kiểm thử đã lưu trong `results/final_test/summary.csv`. Bản đồ chú ý dùng tập thẩm định CIFAR-10 ở mức 50% dữ liệu huấn luyện, cặp seed 2026/42. Trong hai lớp có tỷ lệ nhận diện thấp nhất và hai lớp cao nhất của ViT, mỗi lớp lấy ảnh đúng và ảnh sai có chỉ số gốc nhỏ nhất. Script kiểm tra mã băm checkpoint, nhãn thật và dự đoán của cả hai mạng trước khi vẽ.

**Kiểm tra mã nguồn khi huấn luyện**

Chạy `python -m scripts.verify_run_sources` trong bản clone có đầy đủ lịch sử Git. Lệnh đối chiếu mã băm các tệp Python trong `src/` với 69 lượt huấn luyện và tạo `reports/run_sources.csv` trên máy. Cấu hình, dữ liệu và trọng số được kiểm tra riêng.

**Kiểm thử và kiểm toán kết quả**

Chạy `python -m pytest -q` ngay sau khi cài môi trường. Khi chưa tải trọng số, hai kiểm thử cần checkpoint sẽ được bỏ qua. Giải nén đủ bốn gói để kiểm tra toàn bộ tệp theo [danh sách SHA-256](results/artifacts.json), rồi chạy các lệnh sau.

```powershell
python -m pytest -q
python -X utf8 -m scripts.audit_baselines --strict --tables --check-test
python -X utf8 -m scripts.evaluate_test --suite baseline
python -X utf8 -m scripts.evaluate_test --suite extension
```

## 6. Thành viên thực hiện

| Họ và tên | MSSV | Tỷ lệ | Nội dung đóng góp |
|---|---|---:|---|
| Nguyễn Thị Lan Anh | 24022256 | 33,3% | Cài đặt ViT, ablation positional embedding, ViT-Conv và phân tích attention |
| Nguyễn Nhật Minh | 24022406 | 33,3% | Cài đặt ResNet, nhánh Swin, bộ huấn luyện/checkpoint, registry, đo chi phí, đối chứng số bước và demo |
| Nguyễn Thị Hiền | 24022321 | 33,3% | Chia phân tầng dữ liệu, đánh giá/thống kê ghép cặp, phân rã lỗi phân cấp, độ bền dịch ảnh, kết quả test và tổng hợp báo cáo |
