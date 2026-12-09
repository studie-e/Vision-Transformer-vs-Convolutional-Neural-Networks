# Kế hoạch nghiên cứu và phân công chi tiết — Nhóm 20

**Đề tài:** Ảnh hưởng của convolutional stem đến hiệu quả sử dụng dữ liệu của Vision Transformer trên CIFAR-10 và CIFAR-100, với ResNet làm mốc so sánh.

**Thời gian dự kiến:** 10 ngày, 20 buổi, mỗi buổi 2–3 giờ làm việc chủ động. GPU có thể chạy ngoài buổi. Deadline, loại GPU và quota Colab/Kaggle cần xác nhận ở buổi 1, cập nhật dự toán sau profiling ở buổi 3.

## 1. Đóng góp mới so với phiên bản đã hoàn thành

Nhóm đã có 18 baseline CIFAR-10 của ViT và ResNet ở ba mức dữ liệu và ba cặp seed. Khoảng cách test ResNet − ViT giảm từ 23,12 xuống 16,74 điểm phần trăm khi tăng từ 10% lên 100% dữ liệu. Quan sát này đặt ra câu hỏi liệu thay đổi riêng phần đầu vào của ViT có giúp mô hình học tốt hơn ở chế độ ít dữ liệu.

1. **Đóng góp về thiết kế.** Dựa trên ý tưởng đã công bố trong *Early Convolutions Help Transformers See Better*, Lan Anh thiết kế một convolutional stem cho ảnh 32×32 để thay lớp patch embedding của ViT hiện có. Bàn giao bảng kernel, stride, padding, số kênh, activation/normalization, kích thước tensor và tham số thực đo. Giữ lưới token, encoder, positional embedding và head như ViT trong cùng dataset. Điểm mới của đồ án nằm ở biến thể cụ thể và cách kiểm chứng nó trên baseline của nhóm.
2. **Đóng góp thực nghiệm.** Đo lợi ích của việc thay stem ở các mức dữ liệu, ghép đúng seed và lặp lại phép so sánh trên CIFAR-100. Kết quả chính là mức thay đổi accuracy và độ nhất quán của nó. ResNet cung cấp mốc tham chiếu. So sánh ViT-Conv với ViT gốc là phép thử trực tiếp của đề xuất.
3. **Đóng góp phân tích.** Đối chiếu ảnh nào đổi từ sai sang đúng hoặc ngược lại, kiểu nhầm lớp nào thay đổi và mô hình phản ứng thế nào với dịch chuyển ảnh. Dùng attention định lượng để mô tả hành vi. Khi đủ GPU, bổ sung đối chứng ngân sách cập nhật để giải thích kết quả data scaling.

## 2. Câu hỏi, phép thử và tiêu chí diễn giải

| Câu hỏi | Phép thử đã định trước | Bằng chứng cần bàn giao |
|---|---|---|
| RQ1. ViT-Conv có giúp nhiều hơn khi ít dữ liệu? Hiệu ứng có lặp lại giữa hai dataset? | Với từng dataset, tỷ lệ r và seed s, tính Δ(r,s) = accuracy(ViT-Conv) − accuracy(ViT), theo điểm phần trăm. Tính tiếp I(s) = Δ(10%,s) − Δ(100%,s). | Bảng từng seed và mean ± SD mẫu cho Δ và I. Δ dương là cải thiện ở mức tương ứng. I dương là lợi ích lớn hơn ở mức 10%. Nếu dấu thay đổi theo seed/dataset, nêu rõ điều kiện. |
| RQ2. Hiệu ứng xuất hiện ở loại ảnh nào và đi kèm thay đổi gì trong attention? | Ghép cùng image ID giữa hai mô hình. Đếm cả hai chiều đổi đúng/sai, phân rã theo lớp và fine/coarse trên CIFAR-100. Đo attention distance, entropy và tỷ lệ attention cục bộ. | Bảng số ảnh đổi dự đoán và mẫu số từng lớp. Biểu đồ attention theo layer, tóm tắt qua seed. Chọn ảnh minh họa theo quy tắc cố định trước khi xem kết quả. |
| RQ3. ViT-Conv có giữ accuracy tốt hơn khi dịch ảnh, với chi phí nào? | So sánh clean/perturbed accuracy trên cùng ảnh validation và cùng phép biến đổi. Đo tham số và benchmark trên cùng phần cứng. | Mức giảm accuracy, consistency, tỷ lệ giữ đúng trên tập ảnh vốn dự đoán đúng, kèm latency và bộ nhớ. Đối chiếu cả clean accuracy để tránh ưu ái mô hình có xuất phát điểm thấp. |
| RQ4. Lợi thế của nhiều dữ liệu còn bao nhiêu khi có cùng số bước cập nhật? | Đối chứng bổ sung trên CIFAR-10 cho ViT và ResNet. So 10% kéo dài với baseline 50% cùng seed ở 17.600 bước. | Bảng chênh lệch accuracy, đường học theo step và số lượt lặp dữ liệu. Phạm vi diễn giải giới hạn ở hai baseline này. |

RQ1 là kết quả chính. RQ2–3 hỗ trợ giải thích. RQ4 phụ thuộc quota. Thay stem có thể đồng thời thay receptive field, độ sâu và phi tuyến. Attention và robustness chỉ cung cấp bằng chứng về hành vi. Báo cáo kết quả âm, khác biệt giữa seed và chi phí tăng nếu có.

## 3. Phân công và quyền quyết định

| Thành viên | Cặp seed (split, train) | Sản phẩm chịu trách nhiệm từ mã đến diễn giải |
|---|---|---|
| Nguyễn Thị Lan Anh · 24022256 | (2026, 42) | Thiết kế và kiểm thử ViT-Conv, lập bảng đối chứng kiến trúc, phân tích attention, viết phần phương pháp ViT và kết quả thay stem. Bàn giao sơ đồ, hình Δ theo mức dữ liệu từ bảng Hiền đã xác minh, hình attention và giải thích cả trường hợp giả thuyết không được ủng hộ. |
| Nguyễn Nhật Minh · 24022406 | (2027, 43) | ResNet, training factory, profiling, Fixed Updates và chi phí tính toán. Giữ registry chung, kiểm tra checksum và tính đủ của từng gói run. Viết kết quả chi phí, tối ưu hóa và giới hạn so sánh; phụ trách demo inference. |
| Nguyễn Thị Hiền · 24022321 | (2028, 44) | Khóa protocol, CIFAR-100, đánh giá ghép cặp, Δ và I, phân tích fine/coarse và robustness. Giữ danh sách checkpoint trước test, duyệt bảng kết quả, viết thảo luận và ghép bài. |

Mỗi người chạy các cấu hình ở seed được giao, gửi kèm phần viết, hình và dữ liệu nguồn. Có thể chuyển máy khi hết quota, giữ nguyên config/seed và ghi môi trường thật. Minh kiểm tra đầu vào bàn giao, Hiền duyệt kết quả thống kê, Lan Anh kiểm tra tính tương đương kiến trúc. Cả ba đọc chéo phần kết luận.

## 4. Ngân sách và thứ tự chạy

| Mốc | Lượt mới trong mốc, tính trên cả ba seed | Lũy kế mới | Quyết định |
|---|---|---:|---|
| A — cam kết | CIFAR-10 ViT-Conv ở 10/50/100% (9). CIFAR-100 ResNet, ViT và ViT-Conv ở 10/100% (18). | 27 | Hoàn thành được RQ1 ở hai đầu tỷ lệ trên cả hai dataset. |
| B — phủ đủ ba tỷ lệ | CIFAR-100 ở 50% cho cả ba kiến trúc (9). | 36 | Bổ sung điểm giữa cho đường scaling. |
| C — tiêu chuẩn | CIFAR-10 Fixed Updates ở 10% cho ResNet và ViT (6). | 42 | Trả lời RQ4. |
| D — tùy chọn | CIFAR-10 ở 50%: ResNet + AdamW và ViT + SGD (6), ViT-Conv-NoPos (3). | 51 | Chỉ mở sau A–C, có ngân sách tuning cân bằng và còn thời gian viết. |

Tương ứng 9/12/14/17 run mỗi người. Tận dụng 18 baseline cũ, ba run ViT-NoPos ở 50% và Swin đã có cho đúng phạm vi validation. Smoke test, tuning và chạy lại do lỗi kỹ thuật ghi riêng. Cuối buổi 3, Minh dự toán GPU-giờ theo từng model × tỷ lệ từ profiling và log cũ, cộng chi phí đánh giá, lưu checkpoint và dự phòng. Mở mốc kế khi đã xác minh mốc trước và quota còn đủ. Nếu mốc A bị đe dọa, báo sớm tổ hợp còn thiếu, ưu tiên hoàn tất cặp ViT/ViT-Conv và ghi rõ phạm vi thực đạt.

## 5. Giao thức khóa trước train và test

- **Dữ liệu.** Mỗi dataset dùng 45.000 train, 5.000 validation và 10.000 test chính thức. Tập train 10/50/100% gồm 4.500/22.500/45.000 ảnh, phân tầng và lồng nhau. Dùng chung manifest giữa các kiến trúc trong từng dataset/seed. Khóa normalization theo dataset từ dữ liệu train. Kiểm tra rò rỉ bằng danh tính ảnh có dataset và split gốc.
- **Đối chứng stem.** Với cùng dataset và seed, ViT và ViT-Conv dùng chung optimizer, LR, weight decay, augmentation, batch, lịch học và quy tắc chọn checkpoint. Ngân sách chính 100 epoch, batch 128. Mục tiêu chênh số tham số trong khoảng 3% so với ViT cùng số lớp; tính trước train. Nếu vượt, điều chỉnh ở pilot hoặc ghi độ lệch và lý do trước khi khóa. ResNet giữ recipe riêng đã chốt.
- **Fixed Updates.** Baseline 50% có 176 bước/epoch và 100 lần validation. Đối chứng 10% chạy đúng 17.600 bước, validation sau mỗi 176 bước, cùng dãy LR theo step như baseline 50% trong từng kiến trúc. Kiểm thử các mốc 175/176/177, lịch LR, số lần chọn checkpoint và resume giữa epoch hoặc tại ranh giới được hỗ trợ. Budget dùng số bước thực tế trong log; ghi cả số mẫu đã xử lý do batch cuối có thể ngắn.
- **Attention, lỗi và robustness.** Trên validation, khóa phạm vi chính ở 10% và 100% cho ViT/ViT-Conv, ba seed. Attention patch-to-patch bỏ CLS rồi chuẩn hóa lại; khóa bán kính cục bộ, cách xử lý đường chéo, đơn vị khoảng cách và đối chiếu attention đều. Ghép prediction theo dataset/split/seed/image ID. Trên CIFAR-100 tách lỗi cùng superclass và khác superclass, kiểm tra tổng bằng số lỗi fine. Phân biệt coarse từ fine argmax với coarse từ tổng xác suất. Robustness chính dùng dịch 1/2/4 pixel, cố định hướng, padding và bộ ảnh. Rotation 5/10/15 độ và occlusion 4/8/12 pixel mở rộng sau khi có kết quả chính.
- **Thống kê và test.** Báo cáo từng cặp seed và mean ± sample SD. Bootstrap ghép cặp theo ảnh, nếu dùng, mô tả bất định trên các checkpoint cố định. Không gộp dự đoán từ ba seed thành mẫu độc lập. Chọn best theo validation, hòa chọn epoch sớm nhất. Khóa registry, hash và metric trước mở test. CIFAR-10 đã quan sát test nên kết quả mở rộng là hậu nghiệm; giữ riêng CIFAR-100 test đến buổi 15. Không điều chỉnh thiết kế sau khi xem test.

## 6. Lịch triển khai và nghiệm thu

| Buổi | Đầu việc và điều kiện hoàn thành |
|---|---|
| 1 | Hiền khóa RQ, Δ/I và split. Lan Anh lập bảng ViT/ViT-Conv. Minh kiểm kê 18 baseline, ba seed NoPos, log và quota. Ghi các khác biệt môi trường trước khi huấn luyện. |
| 2 | Hiền tổng quát hóa loader, manifest, nhãn 10/100 và mapping 100→20. Lan Anh cài stem và test shape, gradient, số token. Minh tích hợp factory, checkpoint, resume và registry có dataset. |
| 3 | Chạy smoke CIFAR-100 từ ảnh tới bảng: output 100 logits, đủ nhãn, confusion 100×100, export prediction, nạp lại checkpoint cho cùng dự đoán. Kiểm tra hồi quy CIFAR-10. Profile trước khi khóa recipe và lịch GPU. |
| 4 | Mỗi seed chạy bốn tổ hợp mức 10% ở mốc A. Lan Anh kiểm tra trích attention; Minh theo dõi step/time; Hiền kiểm tra ID và ghép prediction. Lũy kế mục tiêu 12 run. |
| 5–6 | Chạy bốn tổ hợp mức 100% của A trước. Lan Anh cài ba metric attention; Minh chuẩn bị scheduler/benchmark; Hiền xây bảng lỗi ghép cặp, fine/coarse và kiểm tra mẫu số. Lũy kế 24. |
| 7–8 | Hoàn tất CIFAR-10 ViT-Conv 50% để đủ 27. Nếu đủ quota, thêm ba kiến trúc CIFAR-100 50% để đủ 36. Hiền kiểm thử phép dịch ảnh; Lan Anh xuất một hình so sánh stem; Minh xác minh checksum. |
| 9 | Minh chốt registry validation theo phạm vi thực đạt. Hiền xuất Δ và I từng seed. Lan Anh đối chiếu bảng với cấu hình stem. Chạy bù lỗi kỹ thuật trước khi mở C. |
| 10–11 | Nếu đã mở C, mỗi seed chạy ResNet rồi ViT Fixed Updates. Minh kiểm tra LR và mốc validation với baseline 50%. Hiền chạy robustness; Lan Anh hoàn thiện attention và đối chiếu NoPos cũ. |
| 12–13 | Minh đo latency, throughput, peak memory và MACs/FLOPs trên cùng máy, precision, batch, warm-up và đồng bộ CUDA; ghi toán tử chưa đếm. Lan Anh đối chiếu attention với Δ. Hiền xác định lớp đóng góp nhiều vào chênh lệch. Nếu mở D, khóa ngân sách tuning trước, thực hiện optimizer/NoPos; feature visualization là phụ lục tùy chọn. |
| 14 | Review chéo giả thuyết, số lượt hoàn tất, bất thường, giới hạn diễn giải. Khóa danh sách run chính và script test; tách các run thăm dò. |
| 15–16 | Mỗi người đánh giá các checkpoint thuộc seed mình theo danh sách khóa. Minh rà hash, Lan Anh rà kiến trúc, Hiền rà mẫu số, ghép bảng và khóa kết quả. Mỗi ô số liệu truy ngược được tới run và split. |
| 17–18 | Mỗi người giao nội dung, hình/bảng và trích dẫn cho phần ở mục 3. Hiền ghép abstract, discussion, limitations, conclusion; cả ba đối chiếu từng phát biểu với kết quả và duyệt chéo. |
| 19–20 | Trình bày trong 10–12 phút: động cơ → thay đổi stem → thiết kế ghép cặp → kết quả và chi phí → giới hạn. Mỗi người giải thích phát hiện phần mình. Đưa hình chi tiết vào slide dự phòng; tập bảo vệ và thử demo offline. |

## 7. Tiêu chí bàn giao cuối

- **Mỗi run:** giữ quy ước repo cho config.yaml, metadata.json, metrics.csv, best.pt, last.pt và tensorboard/. Registry lưu run ID, dataset, model, tỷ lệ, split/train seed, manifest hash, commit, checkpoint hash, step, thời gian, thiết bị và trạng thái. Trỏ tới manifest dùng chung. Với lượt đánh giá, lưu split, image ID, nhãn, prediction và logits hoặc xác suất để đối chiếu.
- **Lan Anh:** mã và unit test stem, bảng đối chứng cấu hình/tham số, hình attention, kết quả so sánh ViT-Conv có điểm số từng seed. Nêu rõ chi tiết kế thừa và điều chỉnh của nhóm. Nguồn thiết kế: [Early Convolutions Help Transformers See Better](https://arxiv.org/abs/2106.14881).
- **Minh:** registry và audit có thể chạy lại, bảng chi phí kèm điều kiện đo, kết quả Fixed Updates nếu thực hiện. Báo giá trị thực đo và giới hạn phần cứng. Nếu đổi cả LR/weight decay trong nhánh optimizer, kết luận ở mức recipe.
- **Hiền:** manifest và mapping có kiểm thử, bảng Δ/I và paired error khớp accuracy, bảng lỗi phân cấp, robustness và kết luận theo từng RQ. Thể hiện kết quả cả ba seed, kể cả khi cải tiến không có lợi.
- **Cả nhóm:** bàn giao mã, config, checkpoint/log hoặc liên kết có checksum, script sinh bảng/hình, báo cáo, slide và demo. Ghi rõ mốc A/B/C/D thực đạt, chi phí phát sinh, đóng góp cá nhân và khai báo AI. Chỉ điền kết quả sau khi đối chiếu bằng chứng.
