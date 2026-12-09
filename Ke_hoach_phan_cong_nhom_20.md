# KẾ HOẠCH PHÂN CHIA CÔNG VIỆC CHI TIẾT – NHÓM 20

**Đề tài:** Nghiên cứu ảnh hưởng của Inductive Bias đến hiệu quả sử dụng dữ liệu và khả năng tổng quát hóa của CNN và Vision Transformer.

- **Thời gian đề xuất:** 10 ngày, 20 buổi; mỗi buổi 2–3 giờ làm việc chủ động, chưa tính thời gian GPU chạy.
- **Nhân sự:** 3 thành viên.
- **Tài nguyên dự kiến:** Colab, Kaggle.
- **Phạm vi tiêu chuẩn:** 42 lượt huấn luyện mới, tận dụng 18 lượt baseline CIFAR-10 đã hoàn thành.
- **Phạm vi nâng cao:** 51 lượt huấn luyện mới nếu đủ tài nguyên (chưa tính tuning, smoke test và các baseline ablation còn thiếu).
- **Nguyên tắc:** Giữ nguyên mã nguồn, checkpoint và kết quả hợp lệ hiện có; không làm lại các phần đã hoàn thành.

> Lịch theo buổi là mục tiêu dự kiến, không phải cam kết về thời gian chạy GPU. Deadline và quota GPU thực tế chưa được xác nhận. Sau buổi 3, nhóm cần điều chỉnh lịch theo profiling và mức độ sẵn sàng của tài nguyên.

## I. Mục tiêu và phạm vi

| Mã | Nội dung | Ưu tiên |
|---|---|---|
| E01 | Mở rộng pipeline sang CIFAR-100 | P0 |
| E02 | ResNet trên CIFAR-100 | P0 |
| E03 | ViT trên CIFAR-100 | P0 |
| E04 | Cải tiến ViT bằng Convolutional Stem | P0 |
| E05 | ViT-Conv trên CIFAR-10 | P0 |
| E06 | ViT-Conv trên CIFAR-100 | P0 |
| E07 | Phân tích Attention định lượng | P0 |
| E08 | Phân tích lỗi ghép cặp và theo lớp | P0 |
| E09 | Phân tích lỗi phân cấp CIFAR-100 | P0 |
| E10 | Robustness trước biến đổi không gian | P0 |
| E11 | Đối chứng số bước cập nhật (Fixed Updates) | P1 |
| E12 | Phân tích hội tụ và tổng quát hóa | P1 |
| E13 | Phân tích chi phí tính toán | P1 |
| E14 | Đối chứng Optimizer | P2 |
| E15 | Phân tích không gian biểu diễn | P2 |
| E16 | Ablation ViT-Conv-NoPos | P2 |
| E17 | Phân tích thống kê và kiểm toán | P0 |
| E18 | Hoàn thiện báo cáo, slide và demo | P0 |

**P0:** Bắt buộc. **P1:** Ưu tiên sau P0. **P2:** Thực hiện nếu còn tài nguyên.

## II. Phân công trách nhiệm

| Thành viên | MSSV | Vai trò chính | Cặp seed (split, train) |
|---|---|---|---|
| Nguyễn Thị Lan Anh | 24022256 | Architecture Development & Attention Analysis | (2026, 42) |
| Nguyễn Nhật Minh | 24022406 | Baseline & Optimization Analysis | (2027, 43) |
| Nguyễn Thị Hiền | 24022321 | Experimental Design & Scientific Evaluation | (2028, 44) |

### 1. Ma trận trách nhiệm

| Công việc | Lan Anh | Minh | Hiền |
|---|---|---|---|
| Lý thuyết CNN, ResNet, Swin | | Chính | |
| Lý thuyết ViT, Conv Stem | Chính | | |
| CIFAR-100, manifest, superclass | | Phối hợp | Chính |
| ViT-Conv và kiểm thử | Chính | Kiểm tra | |
| Tích hợp training pipeline | Phối hợp | Chính | |
| Huấn luyện theo seed | Chính | Chính | Chính |
| Attention Analysis | Chính | | |
| Positional Embedding Ablation | Chính | | |
| Optimizer Control | Phối hợp | Chính | |
| Fixed Updates | Phối hợp | Chính | Phối hợp |
| Learning Curve, Generalization Gap | | Chính | |
| FLOPs, latency, throughput, memory | | Chính | |
| Phân tích Swin | | Chính | |
| Data Scaling, Sample Efficiency | | | Chính |
| Paired Error, Class Error, Superclass Error | | | Chính |
| Robustness | Phối hợp | | Chính |
| Feature Analysis | Chính | | Phối hợp |
| Thống kê, kiểm toán | Phối hợp | Phối hợp | Chính |
| Viết báo cáo và slide | Chính | Chính | Chính |

Mỗi người chịu trách nhiệm từ mã nguồn đến kết quả, bảng biểu, diễn giải và phần báo cáo của mình. Hiền tổng hợp chung, không phải viết lại toàn bộ phần của hai thành viên khác.

### 2. Phân chia ngân sách huấn luyện

Mỗi thành viên chạy tất cả cấu hình mới dưới cặp seed được giao, thay vì chia GPU theo kiến trúc.

| Dataset | Mô hình | 10% | 50% | 100% | Tổng/người |
|---|---|---:|---:|---:|---:|
| CIFAR-100 | ResNet | 1 | 1 | 1 | 3 |
| CIFAR-100 | ViT | 1 | 1 | 1 | 3 |
| CIFAR-100 | ViT-Conv | 1 | 1 | 1 | 3 |
| CIFAR-10 | ViT-Conv | 1 | 1 | 1 | 3 |
| CIFAR-10 | ResNet Fixed Updates | 1 | – | – | 1 |
| CIFAR-10 | ViT Fixed Updates | 1 | – | – | 1 |
| **Tổng** | | **6** | **4** | **4** | **14** |

- 36 run chính mới (12/người); 6 run Fixed Updates (2/người): tổng 42 run mới.
- Nâng cao: thêm 2 run optimizer và 1 run ViT-Conv-NoPos mỗi người, tổng 51 run mới. Nếu ViT-NoPos cũ thiếu seed, phải tính thêm run tương ứng.
- 18 run baseline CIFAR-10 cũ không tính lại. Tổng số run chính trên hai dataset sau mở rộng là 54, hoặc 60 nếu tính thêm Fixed Updates.

## III. Giao thức thực nghiệm cần khóa trước khi chạy

| Hạng mục | Quy định |
|---|---|
| Dataset | CIFAR-10 và CIFAR-100, ảnh RGB 32×32 |
| Train/validation/test | 45.000 / 5.000 / 10.000 ảnh trên mỗi dataset |
| Tỷ lệ train | 10%, 50%, 100% tương ứng 4.500 / 22.500 / 45.000 ảnh |
| Chia dữ liệu | Phân tầng, lồng nhau, dùng chung manifest giữa các kiến trúc trong cùng seed |
| Training | Khởi tạo từ đầu, 100 epoch, batch size 128 theo baseline; xác minh cấu hình thực tế |
| Augmentation | RandomCrop, RandomHorizontalFlip; validation/test không augmentation ngẫu nhiên |
| Normalization | Khóa riêng theo dataset, không tính từ validation/test |
| Checkpoint | Chọn theo best validation accuracy, hòa điểm chọn epoch sớm hơn |
| So sánh | Mean ± sample SD qua 3 cặp seed; chênh lệch ghép cặp |
| ViT-Conv | Giữ số token, embedding dim, encoder, head; mục tiêu chênh lệch tham số khoảng 3% |
| Test | Không dùng để tuning hoặc chọn mô hình; CIFAR-100 test được giữ riêng đến đánh giá cuối |

**Lưu ý:** CIFAR-10 test đã được quan sát trong phiên bản trước; các cải tiến tiếp theo trên CIFAR-10 cần mô tả là mở rộng hậu nghiệm. CIFAR-100 dùng để tái kiểm chứng, không được chọn kết quả nhằm khớp giả thuyết. Cần xác nhận patch size, embedding dimension, số bước cập nhật và cấu hình optimizer từ code/log thật, không mặc định theo ví dụ thiết kế.

## IV. Tiến độ tổng quan

| Ngày | Buổi | Trọng tâm | Mốc tích lũy run mới |
|---|---|---|---:|
| 1 | 1–2 | Khóa protocol, phát triển pipeline và ViT-Conv | 0 |
| 2 | 3–4 | Smoke test, profiling, chạy mức 10% | 12 |
| 3 | 5–6 | Chạy mức 50%, xây dựng công cụ phân tích | 24 |
| 4 | 7–8 | Chạy mức 100%, robustness và benchmark | 36 |
| 5 | 9–10 | Kiểm toán validation, Fixed Updates ResNet | 39 |
| 6 | 11–12 | Fixed Updates ViT, mở rộng tùy chọn | 42 |
| 7 | 13–14 | Phân tích chuyên sâu, thống kê, phản biện | 42 (hoặc thêm run P2) |
| 8 | 15–16 | Final test, khóa kết quả, sinh bảng biểu | 42 (hoặc 51) |
| 9 | 17–18 | Viết và review báo cáo | – |
| 10 | 19–20 | Slide, demo, tập bảo vệ | – |

Các mốc run là mục tiêu hoàn thành nếu GPU đủ. Có thể chạy nối tiếp ngoài buổi làm việc và dùng checkpoint để resume; không được tính run chưa hoàn tất là đã nghiệm thu. Nếu chậm, áp dụng phương án rút gọn ở mục X.

## V. Công việc chi tiết từng buổi

### NGÀY 1 — Khảo sát và hoàn thiện nền tảng

#### Buổi 1 — Khóa thiết kế nghiên cứu và kiểm tra dự án hiện tại

**Lan Anh**

- [ ] Đọc `src/models/vit.py`; xác định patch size, embedding dimension, số head/block, MLP ratio.
- [ ] Lập bảng kích thước tensor qua từng tầng; đọc *Early Convolutions Help Transformers See Better*.
- [ ] Thiết kế Conv Stem giữ nguyên số token; tính số tham số dự kiến.
- **Bàn giao:** `vit_conv_design.md`, bảng cấu hình kiến trúc.

**Minh**

- [ ] Kiểm tra ResNet, Swin và khả năng thay đổi `num_classes`.
- [ ] Rà soát `train.py`, `checkpoint.py`, optimizer, scheduler, resume.
- [ ] Thống kê optimizer step thực tế và thời gian huấn luyện từ log baseline.
- **Bàn giao:** `training_audit.md`, bảng ngân sách huấn luyện.

**Hiền**

- [ ] Tổng hợp kết quả CIFAR-10; kiểm tra manifest, checkpoint, prediction của 18 run.
- [ ] Thiết kế phân chia CIFAR-100, danh sách Research Question, Hypothesis và thực nghiệm.
- [ ] Chốt metric, quy tắc đánh giá và nguyên tắc giữ riêng test.
- **Bàn giao:** `experiment_protocol.md`, `experiment_registry.csv`.

**Nghiệm thu chung:** thống nhất phạm vi, dữ liệu, seed, metric và cách đặt tên run.

#### Buổi 2 — Cài đặt các thành phần mới

**Lan Anh**

- [ ] Cài `ConvPatchEmbedding`, tạo `vit_conv.py`; giữ nguyên Transformer Encoder.
- [ ] Viết unit test shape, gradient; đếm tham số ViT-Conv; kiểm tra đầu ra 10/100 lớp.
- **Bàn giao:** `src/models/vit_conv.py`, `tests/test_models.py`, cấu hình ViT-Conv.

**Minh**

- [ ] Tổng quát hóa `num_classes` của ResNet; tích hợp model mới vào training factory.
- [ ] Bổ sung lưu optimizer steps; kiểm tra resume và RNG; tạo config huấn luyện.
- **Bàn giao:** `src/models/resnet.py`, training factory và config huấn luyện.

**Hiền**

- [ ] Tích hợp CIFAR-100 vào `data.py`; tạo manifest cho ba split seed.
- [ ] Tạo tập con 10%, 50%, 100%; kiểm tra số mẫu theo lớp và quan hệ lồng nhau.
- [ ] Kiểm tra train/val/test không giao nhau; tạo ánh xạ 100 fine class → 20 superclass.
- **Bàn giao:** `src/data.py`, `manifests/cifar100/`, `tests/test_data.py`, bảng ánh xạ superclass.

**Nghiệm thu:** Input `(B,3,32,32)`, output đúng số lớp; token count giữ nguyên; dữ liệu phân tầng, lồng nhau; tham số được kiểm chứng, mục tiêu chênh lệch khoảng 3%.

### NGÀY 2 — Kiểm thử và bắt đầu huấn luyện

#### Buổi 3 — Smoke test, profiling, khóa cấu hình

**Lan Anh**

- [ ] Smoke test ViT-Conv và ViT 100 lớp; kiểm tra shape, loss, gradient, tham số.
- [ ] Kiểm tra trích xuất attention của mọi layer/head.

**Minh**

- [ ] Smoke test ResNet CIFAR-100; kiểm tra SGD, AdamW, scheduler, save/load.
- [ ] Đo thời gian mỗi epoch và dự toán GPU theo mô hình/tỷ lệ dữ liệu.

**Hiền**

- [ ] Kiểm tra loader, image ID, prediction export, accuracy và manifest hash.
- [ ] Rà soát run registry và tiêu chí lựa chọn checkpoint.

**Nghiệm thu:** Cả nhóm pilot/tuning giới hạn trên validation nếu cần, với ngân sách tương đương; khóa cấu hình chính thức. Không dùng CIFAR-100 test. Điều chỉnh lịch và phạm vi theo profiling.

#### Buổi 4 — Huấn luyện mức 10%

Mỗi người chạy theo seed đã giao:

- [ ] CIFAR-100 ResNet 10%.
- [ ] CIFAR-100 ViT 10%.
- [ ] CIFAR-100 ViT-Conv 10%.
- [ ] CIFAR-10 ViT-Conv 10%.

**Lan Anh:** [ ] Xây dựng module trích attention theo layer/head.

**Minh:** [ ] Xây dựng script thống kê tham số và chi phí huấn luyện.

**Hiền:** [ ] Xây dựng script tổng hợp accuracy, SD và chênh lệch ghép cặp.

**Bàn giao:** 4 gói run/người cùng log, config, manifest, checkpoint và kết quả validation; mục tiêu 12/36 run chính.

### NGÀY 3 — Huấn luyện mức 50% và xây dựng công cụ phân tích

#### Buổi 5 — Baseline CIFAR-100 mức 50%

Mỗi người chạy: [ ] CIFAR-100 ResNet 50%; [ ] CIFAR-100 ViT 50%.

**Lan Anh**

- [ ] Cài Attention Distance; xây dựng ma trận khoảng cách patch.
- [ ] Xử lý CLS token và kiểm tra với attention đều.
- **Bàn giao:** `src/analysis/attention_metrics.py` (phần Distance).

**Minh**

- [ ] Cài trích xuất learning curve từ `history.csv`, thống kê train/val loss và best epoch.
- **Bàn giao:** `src/analysis/learning_curves.py`.

**Hiền**

- [ ] Cài paired error analysis: n11, n10, n01, n00; accuracy theo lớp.
- [ ] Kiểm tra ghép đúng image ID và ground truth.
- **Bàn giao:** `src/analysis/paired_errors.py`.

**Mục tiêu:** 18/36 run chính.

#### Buổi 6 — ViT-Conv mức 50%

Mỗi người chạy: [ ] CIFAR-10 ViT-Conv 50%; [ ] CIFAR-100 ViT-Conv 50%.

**Lan Anh**

- [ ] Cài Attention Entropy, Local Attention Ratio.
- [ ] Xử lý attention vào chính token; viết unit test; chạy thử trên checkpoint cũ.

**Minh**

- [ ] Tính Generalization Gap (train và val dùng eval transform).
- [ ] Vẽ learning curve theo epoch và optimizer step; chuẩn bị Fixed Updates.

**Hiền**

- [ ] Cài phân tích lỗi phân cấp CIFAR-100: Top-1, Top-5, superclass accuracy, intra/inter-superclass error.
- [ ] Kiểm tra tổng hai loại lỗi bằng 1 − fine accuracy.
- **Bàn giao:** `src/analysis/hierarchical_errors.py`.

**Mục tiêu:** 24/36 run chính; ba metric attention có unit test.

### NGÀY 4 — Huấn luyện toàn bộ dữ liệu

#### Buổi 7 — Baseline CIFAR-100 mức 100%

Mỗi người chạy: [ ] CIFAR-100 ResNet 100%; [ ] CIFAR-100 ViT 100%.

**Lan Anh**

- [ ] Chạy attention trên checkpoint ViT CIFAR-10 cũ; tổng hợp theo layer, head, data ratio.

**Minh**

- [ ] Hoàn thiện Fixed Updates: scheduler theo step, tần suất validation, dừng đúng số bước.

**Hiền**

- [ ] Cài Translation Robustness: 1, 2, 4 pixel; cố định padding, hướng dịch và bộ ảnh dùng chung.
- **Bàn giao:** `src/analysis/robustness.py` (phần translation).

**Mục tiêu:** 30/36 run chính.

#### Buổi 8 — ViT-Conv mức 100%

Mỗi người chạy: [ ] CIFAR-10 ViT-Conv 100%; [ ] CIFAR-100 ViT-Conv 100%.

**Lan Anh**

- [ ] Hoàn thiện phân tích attention ViT-Conv; vẽ Distance, Entropy, Local Ratio.

**Minh**

- [ ] Cài benchmark latency, throughput, peak GPU memory, MACs/FLOPs.
- [ ] Kiểm tra toán tử không được công cụ đếm hỗ trợ; khóa môi trường benchmark.
- **Bàn giao:** `src/analysis/benchmark.py`.

**Hiền**

- [ ] Cài Rotation (5°, 10°, 15°), Occlusion (4×4, 8×8, 12×12).
- [ ] Tính accuracy drop, prediction consistency và correct retention.
- [ ] Cố định quy tắc interpolation, padding, occlusion, seed trước khi chạy.

**Nghiệm thu cuối ngày 4:** mục tiêu 36/36 run chính (12/người), tương ứng 36/42 run tiêu chuẩn. Nếu thiếu GPU hoặc run lỗi, dùng buổi 9 để chạy bù trước các đối chứng mới.

### NGÀY 5 — Kiểm tra kết quả và đối chứng số bước cập nhật

#### Buổi 9 — Tổng hợp kết quả chính trên validation

**Lan Anh**

- [ ] Kiểm tra checkpoint, model config ViT và ViT-Conv; tính Attention Metrics.
- [ ] Ghi nhận kết quả bất thường, không loại bỏ run chỉ vì accuracy thấp.

**Minh**

- [ ] Kiểm tra ResNet, log lỗi/NaN, số epoch, step, môi trường.
- [ ] Chạy bù các run thất bại về kỹ thuật; giữ nguyên config/seed đã khóa.

**Hiền**

- [ ] Thu thập 36 run mới và ghép 18 run cũ.
- [ ] Tạo bảng mean ± SD của 3 mô hình × 2 dataset × 3 tỷ lệ.
- [ ] Vẽ scaling curve, tính mức cải thiện ViT-Conv và khoảng cách ResNet−ViT.
- **Bàn giao:** `scaling_validation.csv`, `scaling_cifar10.png`, `scaling_cifar100.png`.

**Nghiệm thu:** đủ bằng chứng validation cho các run chính theo phạm vi đã chọn; chưa dùng CIFAR-100 test.

#### Buổi 10 — Fixed Updates: ResNet

Mỗi người chạy: [ ] ResNet 10% CIFAR-10 với 17.600 optimizer steps (xác nhận từ log baseline 50%).

**Lan Anh:** [ ] Phân tích attention giữa các tỷ lệ và giữa ViT/ViT-Conv; chọn bộ ảnh minh họa theo quy tắc định trước.

**Minh:** [ ] Giám sát step, scheduler và validation interval; so sánh ResNet 10% và 50% cùng ngân sách cập nhật.

**Hiền:** [ ] Chạy robustness CIFAR-10 trên các checkpoint; tổng hợp theo mô hình, data ratio, seed.

**Nghiệm thu:** 39/42 run tiêu chuẩn nếu đủ GPU. Fixed Updates chỉ được coi là hợp lệ khi số bước, lịch learning rate và quy tắc chọn checkpoint được kiểm soát.

### NGÀY 6 — Hoàn thành đối chứng và phân tích nâng cao

#### Buổi 11 — Fixed Updates: ViT

Mỗi người chạy: [ ] ViT 10% CIFAR-10 với 17.600 optimizer steps.

**Lan Anh:** [ ] Phân tích ViT-NoPos cũ, vai trò positional embedding, trích attention và xây dựng bảng ablation.

**Minh:** [ ] So sánh Fixed Epoch và Fixed Updates của ViT; phân tích learning curve theo step và ngân sách tối ưu.

**Hiền:** [ ] Chạy robustness CIFAR-100; tính suy giảm accuracy, consistency, correct retention và kết quả theo superclass.

**Nghiệm thu:** mục tiêu 42/42 run tiêu chuẩn.

#### Buổi 12 — Optimizer và Feature Analysis (mở rộng nếu đủ tài nguyên)

Nếu đã hoàn thành P0/P1 và có ngân sách tuning công bằng, mỗi người chạy:

- [ ] ResNet + AdamW trên 50% CIFAR-10.
- [ ] ViT + SGD trên 50% CIFAR-10.

**Lan Anh:** [ ] Trích CLS embedding của ViT, ViT-Conv và NoPos; chuẩn bị PCA/t-SNE.

**Minh:** [ ] Thiết kế tuning LR/weight decay tương đương; chạy đối chứng; benchmark FLOPs, latency, throughput, memory.

**Hiền:** [ ] Tính accuracy từng lớp, mức cải thiện ViT-Conv theo lớp/seed; confusion matrix CIFAR-100.

**Nghiệm thu:** nếu thực hiện optimizer đầy đủ, có 48 run mới. Nếu không đủ GPU, bỏ run P2, giữ các phân tích checkpoint.

### NGÀY 7 — Phân tích chuyên sâu và kiểm chứng giả thuyết

#### Buổi 13 — Hoàn thiện phân tích cơ chế

**Lan Anh**

- [ ] Hoàn thành attention heatmap và ba metric theo layer/head/seed.
- [ ] Phân tích feature (nếu làm), hoàn thiện ablation positional embedding.

**Minh**

- [ ] Hoàn thành bảng hiệu quả tính toán, generalization gap, tốc độ hội tụ.
- [ ] Phân tích Fixed Updates, đối chiếu Swin với ViT (nhánh thăm dò, không phải ablation trực tiếp).

**Hiền**

- [ ] Hoàn thiện paired error, fine/coarse error, lỗi theo superclass và robustness.
- [ ] Tính chênh lệch ghép cặp qua seed, kiểm tra tính nhất quán.

**Run tùy chọn:** mỗi người [ ] ViT-Conv-NoPos 50% CIFAR-10. Bảng ablation mục tiêu gồm ViT, ViT-NoPos, ViT-Conv, ViT-Conv-NoPos. Nếu ViT-NoPos thiếu ba seed tương ứng, bổ sung hoặc giới hạn phạm vi kết luận. Nếu thực hiện đủ optimizer và ablation mới, mục tiêu 51 run (chưa tính baseline còn thiếu).

#### Buổi 14 — Thống kê và phản biện nội bộ

**Lan Anh:** [ ] Kiểm tra giả thuyết attention, tác động Conv Stem, positional embedding; đánh dấu diễn giải thiếu bằng chứng.

**Minh:** [ ] Kiểm tra tác động số bước và optimizer (nếu có), cân bằng tham số, chi phí tính toán, Swin.

**Hiền:** [ ] Tính mean, sample SD, paired difference; paired bootstrap; McNemar nếu phù hợp; lập bảng Research Question → bằng chứng → giới hạn.

**Phản biện chéo:** Lan Anh review thiết kế dữ liệu/đánh giá của Hiền; Minh review ViT-Conv; Hiền review training protocol của Minh.

**Nghiệm thu:** khóa toàn bộ cấu hình và quy trình đánh giá trước khi mở CIFAR-100 test. Chỉ khóa giả thuyết, phương pháp và tiêu chí diễn giải, không khóa trước kết luận thực nghiệm.

### NGÀY 8 — Đánh giá cuối cùng và khóa kết quả

#### Buổi 15 — Final Test Evaluation

Mỗi người đánh giá checkpoint thuộc seed được giao trên test chính thức theo protocol đã khóa.

**Lan Anh:** [ ] Kiểm tra kiến trúc, trạng thái positional embedding, checkpoint ViT/ViT-Conv; xuất prediction và logits.

**Minh:** [ ] Kiểm tra ResNet, `eval()`, preprocessing và việc chọn checkpoint bằng validation.

**Hiền:** [ ] Điều phối script đánh giá; kiểm tra số ảnh, image ID, ground truth, prediction; thu thập và lưu hash.

**Nghiệm thu:** không tuning sau khi xem test; đánh giá test chính thức theo giao thức đã thống nhất. CIFAR-10 mở rộng hậu nghiệm, CIFAR-100 là tái kiểm chứng với test được giữ riêng.

#### Buổi 16 — Tổng hợp và kiểm toán bằng chứng

**Lan Anh:** [ ] Kiểm tra bảng ablation, sơ đồ ViT-Conv, attention plot, feature visualization; đối chiếu mọi số liệu ViT.

**Minh:** [ ] Kiểm tra training config, FLOPs, latency, learning curve, optimizer step; đối chiếu số liệu ResNet/Swin.

**Hiền:** [ ] Tổng hợp `all_results.csv`, sinh bảng LaTeX, scaling/robustness plot, kiểm toán toàn bộ số liệu.

**Bàn giao:** thư mục `results/` có đủ CSV, figures, latex tables, log và báo cáo audit. Mỗi số liệu phải truy về run/config/manifest/checkpoint tương ứng.

### NGÀY 9 — Hoàn thiện báo cáo

#### Buổi 17 — Viết báo cáo theo từng phần

**Lan Anh — kiến trúc và attention**

- [ ] Cơ sở lý thuyết ViT, related work ViT trên dữ liệu nhỏ.
- [ ] Kiến trúc ViT tự cài, ViT-Conv; công thức, tham số, sơ đồ.
- [ ] Positional Embedding Ablation, Attention Analysis, Feature Analysis (nếu có).
- **Bàn giao:** file LaTeX hoàn chỉnh, hình/bảng, BibTeX tương ứng.

**Minh — CNN và tối ưu hóa**

- [ ] Cơ sở lý thuyết CNN, Residual Learning; kiến trúc ResNet và Swin.
- [ ] Thiết lập huấn luyện, hyperparameter, Fixed Updates, Optimizer Control (nếu có).
- [ ] Learning Curve, Generalization Gap, hiệu quả tính toán.
- **Bàn giao:** file LaTeX hoàn chỉnh, bảng cấu hình, hình/bảng, BibTeX.

**Hiền — thiết kế và kết quả**

- [ ] Giới thiệu, động lực, câu hỏi nghiên cứu, mô tả dataset, quy trình phân chia.
- [ ] Data Scaling, Sample Efficiency, Error Analysis, Hierarchical Error, Robustness, thống kê.
- [ ] Discussion, Limitations, Conclusion; tổng hợp báo cáo theo form arXiv nhóm 17.
- **Bàn giao:** báo cáo tích hợp và danh sách số liệu đã kiểm toán.

#### Buổi 18 — Review chéo báo cáo

**Lan Anh:** [ ] Kiểm tra công thức toán, kiến trúc, Attention Metrics, lý thuyết; sửa diễn giải thiếu căn cứ.

**Minh:** [ ] Kiểm tra đối chứng, hyperparameter, FLOPs, tham số, thiết lập thực nghiệm; sửa kết luận quá mức.

**Hiền:** [ ] Kiểm tra logic, số liệu, trích dẫn, định dạng LaTeX; hoàn thiện abstract, conclusion.

**Câu hỏi phản biện bắt buộc:**

- Nhóm đã bổ sung đóng góp gì so với phiên bản cũ?
- Vì sao chọn CIFAR-100? Có thể khái quát hóa kết luận đến mức nào?
- Cân bằng tham số có đủ công bằng không?
- Kết quả có chứng minh nguyên nhân là inductive bias hay chỉ cung cấp bằng chứng hỗ trợ?
- Conv Stem cải thiện/không cải thiện vì những nguyên nhân khả dĩ nào?
- Optimizer, số bước cập nhật, độ phân giải và số seed giới hạn kết luận thế nào?

**Nghiệm thu:** báo cáo biên dịch được, không mất hình/bảng, không còn tham chiếu thiếu, không có kết quả chưa kiểm chứng.

### NGÀY 10 — Slide, demo và bảo vệ

#### Buổi 19 — Hoàn thiện slide và demo

**Lan Anh:** [ ] Slide ViT, Conv Stem, Attention Analysis, Ablation; demo attention map; kiểm tra sơ đồ kiến trúc.

**Minh:** [ ] Slide ResNet, Swin, huấn luyện, Fixed Updates, FLOPs/latency; demo inference, kiểm tra tốc độ.

**Hiền:** [ ] Slide bối cảnh, mục tiêu, dữ liệu, scaling, error, robustness, discussion; demo robustness và tổng hợp slide.

| Slide | Nội dung | Phụ trách |
|---:|---|---|
| 1 | Tiêu đề | Hiền |
| 2 | Bối cảnh nghiên cứu | Hiền |
| 3 | Research Question | Hiền |
| 4 | Tổng quan hệ thống | Hiền |
| 5 | CNN và Inductive Bias | Minh |
| 6 | ResNet | Minh |
| 7 | Vision Transformer | Lan Anh |
| 8 | ViT-Conv | Lan Anh |
| 9 | So sánh kiến trúc | Lan Anh |
| 10 | CIFAR-10 và CIFAR-100 | Hiền |
| 11 | Thiết kế thực nghiệm | Hiền |
| 12 | Kết quả CIFAR-10 | Hiền |
| 13 | Kết quả CIFAR-100 | Hiền |
| 14 | Hiệu quả ViT-Conv | Lan Anh |
| 15 | Attention Analysis | Lan Anh |
| 16 | Ablation | Lan Anh |
| 17 | Fixed Updates và hiệu quả tính toán | Minh |
| 18 | Error Analysis và Robustness | Hiền |
| 19 | Hạn chế | Cả nhóm |
| 20 | Kết luận và đóng góp | Cả nhóm |

#### Buổi 20 — Tập bảo vệ và nghiệm thu cuối

- [ ] Lan Anh: giải thích kiến trúc, attention, locality, positional embedding và cải tiến ViT.
- [ ] Minh: giải thích ResNet, Swin, optimizer, scheduler, convergence, FLOPs.
- [ ] Hiền: giải thích dữ liệu, protocol, thống kê, robustness và kết luận khoa học.
- [ ] Cả nhóm: tập trình bày theo thời gian quy định ít nhất một lượt; tập hỏi đáp, phản biện chéo ít nhất một lượt.
- [ ] Kiểm tra repo, README, demo, báo cáo, slide, đóng góp và khai báo AI; chuẩn bị phương án demo offline nếu cần.

## VI. Checklist tổng hợp theo thành viên

### Lan Anh

- [ ] B01 — Khảo sát ViT và Conv Stem.
- [ ] B02 — Cài đặt ViT-Conv.
- [ ] B03 — Unit test, smoke test, khóa cấu hình.
- [ ] B04 — 4 run mức 10%.
- [ ] B05–06 — 4 run mức 50%.
- [ ] B07–08 — 4 run mức 100%.
- [ ] B05–08 — Cài 3 Attention Metrics.
- [ ] B09 — Tổng hợp Attention.
- [ ] B10–11 — 2 run Fixed Updates.
- [ ] B11–13 — Ablation và Feature (Feature tùy chọn).
- [ ] B14 — Phản biện kiến trúc.
- [ ] B15–16 — Final Test và kiểm toán.
- [ ] B17–18 — Viết, review báo cáo.
- [ ] B19–20 — Slide, demo, bảo vệ.

### Minh

- [ ] B01 — Kiểm toán ResNet, Swin, training.
- [ ] B02 — Model factory và config CIFAR-100.
- [ ] B03 — Smoke test, profiling.
- [ ] B04 — 4 run mức 10%.
- [ ] B05–06 — 4 run mức 50%.
- [ ] B07–08 — 4 run mức 100%.
- [ ] B05–06 — Learning Curve và Fixed Updates.
- [ ] B07–09 — Hoàn thiện benchmark.
- [ ] B10–11 — 2 run Fixed Updates.
- [ ] B12–13 — Convergence, efficiency, optimizer nếu có.
- [ ] B14 — Phản biện thiết lập huấn luyện.
- [ ] B15–16 — Final Test và kiểm toán.
- [ ] B17–18 — Viết, review báo cáo.
- [ ] B19–20 — Slide, demo, bảo vệ.

### Hiền

- [ ] B01 — Protocol, experiment registry.
- [ ] B02 — CIFAR-100, manifest, superclass.
- [ ] B03 — Kiểm thử dữ liệu, evaluation.
- [ ] B04 — 4 run mức 10%.
- [ ] B05–06 — 4 run mức 50%.
- [ ] B07–08 — 4 run mức 100%.
- [ ] B05–06 — Paired Error và Hierarchical Error.
- [ ] B07–09 — Robustness và Scaling Analysis.
- [ ] B10–11 — 2 run Fixed Updates.
- [ ] B12–14 — Phân tích lỗi, thống kê.
- [ ] B14 — Khóa protocol test và tiêu chí diễn giải.
- [ ] B15–16 — Final Test, kiểm toán bằng chứng.
- [ ] B17–18 — Viết và tổng hợp báo cáo.
- [ ] B19–20 — Slide, demo, bảo vệ.

## VII. Quy định bàn giao sau mỗi buổi

Mỗi thành viên cập nhật tiến độ bằng mẫu sau (có thể lưu tại `progress/dayXX_member.md`):

```markdown
# BÁO CÁO TIẾN ĐỘ BUỔI [X]

**Thành viên:**

## 1. Công việc đã hoàn thành
- [ ] ...

## 2. Kết quả thực nghiệm
- Run ID:
- Dataset / Model / Data ratio:
- Split seed / Train seed:
- Best validation accuracy:
- Best epoch / Optimizer steps:
- Checkpoint:
- Training time:
- Trạng thái: running / completed / failed

## 3. Sản phẩm bàn giao
- Mã nguồn:
- File kết quả:
- Hình ảnh, bảng biểu:
- Commit GitHub:

## 4. Công việc chưa hoàn thành và nguyên nhân
- ...

## 5. Vấn đề cần hỗ trợ
- ...

## 6. Mục tiêu buổi tiếp theo
- ...
```

Một công việc chỉ hoàn thành khi có sản phẩm cụ thể, kiểm tra được và bàn giao được. Không chỉ báo cáo accuracy bằng ảnh chụp màn hình.

### Cấu trúc gói mỗi run

```text
run/
├── config.yaml
├── manifest.json
├── best.pt
├── last.pt
├── history.csv
├── metrics.json
├── predictions.npz
├── environment.json
└── checksums.sha256
```

Predictions cần chứa image ID, ground truth, prediction, logits hoặc probabilities; ghi rõ split validation/test. Không lưu toàn bộ attention tensor nếu quá lớn: tổng hợp metric theo batch và chỉ lưu attention đầy đủ của tập ảnh minh họa định trước.

### Cấu trúc kết quả chung

```text
results/
├── all_results.csv
├── scaling/
├── attention/
├── paired_errors/
├── hierarchical_errors/
├── robustness/
├── optimization/
├── ablation/
├── efficiency/
├── statistics/
├── figures/
└── latex_tables/
```

## VIII. Tiêu chí nghiệm thu theo thành viên

### Lan Anh

- [ ] ViT-Conv tự cài đặt, tích hợp thành công; có unit test.
- [ ] Số token, kích thước embedding, tham số được kiểm chứng.
- [ ] Hoàn thành 14 run theo seed (phạm vi tiêu chuẩn).
- [ ] Attention Distance có công thức, code, kết quả định lượng.
- [ ] Attention Entropy có công thức, code, kết quả định lượng.
- [ ] Local Attention Ratio có công thức, code, kết quả định lượng.
- [ ] So sánh ViT và ViT-Conv trên hai dataset.
- [ ] Hoàn thiện ablation đã có và diễn giải kết quả.
- [ ] Sơ đồ kiến trúc, biểu đồ attention hoàn chỉnh.
- [ ] Phần báo cáo và slide hoàn chỉnh.

### Minh

- [ ] ResNet hỗ trợ CIFAR-100.
- [ ] Training pipeline hỗ trợ toàn bộ cấu hình.
- [ ] Hoàn thành 14 run theo seed (phạm vi tiêu chuẩn).
- [ ] Fixed Updates đúng số bước, scheduler, quy tắc validation.
- [ ] Learning curve theo epoch và step.
- [ ] Phân tích Generalization Gap.
- [ ] Đo parameters, MACs/FLOPs.
- [ ] Đo latency, throughput, GPU memory cùng môi trường.
- [ ] Hoàn thiện phân tích ResNet và Swin.
- [ ] Phần báo cáo và slide hoàn chỉnh.

### Hiền

- [ ] Pipeline CIFAR-100 hoàn chỉnh, không rò rỉ dữ liệu.
- [ ] Manifest phân tầng, lồng nhau, checksum.
- [ ] Hoàn thành 14 run theo seed (phạm vi tiêu chuẩn).
- [ ] Bảng Data Scaling hai dataset.
- [ ] Phân tích Sample Efficiency.
- [ ] Phân tích lỗi ghép cặp, theo lớp.
- [ ] Phân tích lỗi phân cấp CIFAR-100.
- [ ] Robustness Analysis hoàn chỉnh.
- [ ] Thống kê và kiểm toán bằng chứng.
- [ ] Báo cáo tổng hợp và slide hoàn chỉnh.

## IX. Đánh giá khối lượng công việc

| Hạng mục | Lan Anh | Minh | Hiền |
|---|---|---|---|
| Phát triển mã nguồn | Cao | Cao | Cao |
| Huấn luyện | 14 run | 14 run | 14 run |
| Nghiên cứu lý thuyết | Rất cao | Cao | Cao |
| Phân tích thực nghiệm | Cao | Cao | Rất cao |
| Trực quan hóa | Cao | Trung bình–cao | Rất cao |
| Viết báo cáo | Cao | Cao | Rất cao |
| Tích hợp hệ thống | Trung bình | Cao | Cao |
| Kiểm toán | Trung bình | Cao | Rất cao |

Hiền có khối lượng phân tích và tích hợp lớn hơn. Lan Anh và Minh phải tự hoàn thiện văn bản, hình/bảng, giải thích kết quả thuộc phần mình. Số run bằng nhau không bảo đảm GPU time thực tế bằng nhau; phân phối lại run khi một thành viên hết quota, giữ nguyên seed và config.

## X. Phương án rút gọn khi không đủ thời gian/GPU

| Hạng mục | Tối thiểu | Tiêu chuẩn (đề xuất) | Nâng cao |
|---|---|---|---|
| CIFAR-10 ViT-Conv | 10%, 50%, 100% | Đầy đủ | Đầy đủ |
| CIFAR-100 (3 model) | 10%, 100% | 10%, 50%, 100% | Đầy đủ |
| Seed | 3 | 3 | 3 |
| Attention, Error, Robustness | Có | Có | Có |
| Fixed Updates | Không | Có | Có |
| Learning Curve và Efficiency | Theo tài nguyên | Có | Có |
| Optimizer Control | Không | Không | Có |
| ViT-Conv-NoPos | Không | Không | Có |
| Feature Analysis | Tùy chọn | Tùy chọn | Có nếu đủ tài nguyên |
| **Run mới** | **27** | **42** | **51** |
| **Run/người** | **9** | **14** | **17** |

Chưa tính tuning, smoke test và baseline ablation cũ còn thiếu seed.

**Thứ tự cắt giảm:**

1. ViT-Conv-NoPos.
2. Feature Visualization.
3. Optimizer Control.
4. Gaussian Noise và Patch Shuffle (nếu có dự định bổ sung).
5. Fixed Updates (cố gắng giữ nếu đủ GPU vì liên quan trực tiếp đến data scaling).
6. Mức 50% CIFAR-100; giữ 10% và 100% với đủ ba seed.

Không bỏ hoàn toàn CIFAR-100 hoặc ViT-Conv nếu mục tiêu vẫn là tái kiểm chứng và cải tiến kiến trúc. Không giảm tất cả thực nghiệm xuống một seed chỉ để có nhiều cấu hình.

## XI. Sản phẩm cuối cùng

- [ ] Hai dataset, manifest phân tầng, checksum, ba cặp seed.
- [ ] ResNet, ViT, ViT-Conv, ViT-NoPos, Swin.
- [ ] 18 run baseline đã có và 42 run mới theo phương án tiêu chuẩn; ghi rõ run nào thuộc thăm dò/đối chứng.
- [ ] Phân tích Scaling, Attention, Error, Robustness, Ablation, Optimization, Efficiency.
- [ ] Repository có mã nguồn, cấu hình, unit test, checkpoint hoặc liên kết checkpoint, script tái lập.
- [ ] Báo cáo LaTeX hai cột theo form arXiv nhóm 17, tài liệu tham khảo và phụ lục.
- [ ] Bộ slide khoảng 20 trang (điều chỉnh theo thời lượng bảo vệ).
- [ ] Demo so sánh prediction, attention map, robustness; phương án trình diễn dự phòng.

## XII. Quy tắc phân tích khoa học

- **Scaling:** báo cáo accuracy theo tỷ lệ, chênh lệch ResNet−ViT và ViT-Conv−ViT. Không ngoại suy điểm giao nhau từ ba mốc dữ liệu.
- **Attention:** loại CLS khi phân tích patch-to-patch, chuẩn hóa lại; đo Distance, Entropy, Local Ratio theo layer/head/seed; đối chiếu attention đều và ảnh hưởng đường chéo. Attention không tự chứng minh quan hệ nhân quả.
- **Paired Error:** ghép đúng ảnh và nhãn; chênh lệch accuracy = (n10 − n01)/N. Báo cáo theo lớp và seed.
- **Superclass:** tách intra/inter error, kiểm tra tổng hai loại lỗi = 1 − fine accuracy; phân biệt coarse accuracy từ fine prediction và từ tổng xác suất fine class.
- **Robustness:** cùng phép biến đổi cho các mô hình; tính clean/perturbed accuracy, accuracy drop, prediction consistency, correct retention. CNN không bất biến hoàn toàn với tịnh tiến.
- **Fixed Updates:** xác nhận 17.600 step từ log baseline 50%; căn chỉnh scheduler và validation interval; phân biệt số mẫu độc lập với số lần lặp dữ liệu.
- **Optimizer:** cùng ngân sách tuning trên validation; nếu LR/weight decay cũng thay đổi thì gọi là đối chứng cấu hình tối ưu, không quy tác động riêng cho optimizer.
- **Statistics:** mean ± sample SD, paired differences theo seed; bootstrap ghép cặp theo ảnh phản ánh bất định lấy mẫu ảnh với checkpoint cố định, không thay thế biến động giữa seed. Không xem prediction của ba seed trên cùng ảnh là độc lập. Với n=3, tránh kết luận quá mạnh từ p-value.
- **Efficiency:** cùng phần cứng, precision, batch size, warm-up và quy tắc đồng bộ CUDA; ghi rõ quy ước MACs/FLOPs.
- **Kết luận:** không chọn lọc run theo kết quả thuận lợi; báo cáo cả kết quả âm; Conv Stem thay đổi nhiều đặc tính nên không quy toàn bộ cải thiện cho locality. Hai dataset không đủ để khẳng định tính phổ quát.

## XIII. Tài liệu tham khảo khởi đầu

- [CIFAR-10 và CIFAR-100 – University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [Early Convolutions Help Transformers See Better](https://arxiv.org/abs/2106.14881)
- [Vision Transformer for Small-Size Datasets](https://arxiv.org/abs/2112.13492)

---

**Chốt phạm vi:** ưu tiên phương án 42 run, giữ P0 trước, cố gắng hoàn thành Fixed Updates rồi mới bổ sung optimizer và ablation nâng cao. Ba trục nghiên cứu bổ trợ nhau: Lan Anh giải thích kiến trúc và attention; Minh giải thích tối ưu và ngân sách tính toán; Hiền kiểm chứng sự nhất quán và độ tin cậy của kết quả trên hai dataset.
