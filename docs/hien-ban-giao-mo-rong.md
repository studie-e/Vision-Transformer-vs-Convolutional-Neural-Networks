# Nhóm 20 · Bàn giao dữ liệu và đánh giá trên nhánh hien

## Dữ liệu và đường chạy đã kiểm tra

Cấu hình cũ mặc định dùng CIFAR-10. Để dùng CIFAR-100, đặt `data.dataset: cifar100`, `model.kwargs.num_classes: 100`, và bỏ `data.splits_dir` hoặc đặt đúng `results/splits/cifar100`. Khi sao chép YAML cũ, cần sửa cả đường dẫn splits_dir. Cặp của Hiền dùng split seed 2028, train seed 44. Quy tắc Δ, I, chọn checkpoint và giữ kín test nằm trong [giao thức](hien-buoi-01.md).

Từ gốc repo, các lệnh sau tạo lại ba manifest và bảng ánh xạ bằng dữ liệu gốc. Bộ tải torchvision đối chiếu checksum của CIFAR. Các thí nghiệm trong lượt bàn giao chỉ suy luận trên validation.

```powershell
python -m src.data --dataset cifar100 --generate --verify --verify-labels --download
python -m scripts.cifar100_mapping
python -m pytest tests -q
```

Để tái lập smoke trong thư mục mới, chạy:

```powershell
python -m src.train --config configs/extension/hien_cifar100_smoke.yaml --device cpu --run-dir runs/extension/repeat_smoke
python -m src.evaluate --config configs/extension/hien_cifar100_smoke.yaml --checkpoint runs/extension/repeat_smoke/best.pt --split val --device cpu --out-csv tmp/repeat_smoke.csv --predictions tmp/repeat_predictions.json
```

Smoke dùng ViT 100 lớp, 4.500 ảnh train và 1 epoch. Lần chạy CPU ghi nhận 36 bước, 215/5.000 ảnh validation đúng sau nạp lại. Trong 4.785 ảnh sai, 381 ảnh nhầm sang fine class cùng superclass và 4.404 ảnh sang superclass khác. Đây là kiểm tra đầu ra, ánh xạ lớp và cách đếm cho pipeline. Bằng chứng lưu trong `results/extension/smoke_validation.csv` và `smoke_hierarchy.json`.

## Kết quả baseline có thể dùng ngay

- Ở 50% train CIFAR-10, đã đối chiếu 15.000 dự đoán với ID và nhãn validation. Ba lớp có khoảng cách accuracy ResNet − ViT lớn nhất, trung bình ba seed, là cat (37,33 điểm phần trăm), bird (29,00) và deer (23,27). Mẫu số là 500 ảnh/lớp/seed.
- Ở 10% và 100%, đã đánh giá lại 12 checkpoint ViT/ResNet trên CPU và ghép dự đoán từng ảnh. Mỗi file trong `results/extension/paired/` giữ hash checkpoint, seed, mẫu số và bảng đúng/sai theo lớp. JSON dự đoán chi tiết được sinh ở `tmp/extension_baseline_predictions/`.
- Trên ViT gốc, dịch 1/2/4 pixel làm accuracy validation giảm trung bình 0,87/1,23/1,99 điểm ở mức 10%, và 0,35/0,87/2,69 điểm ở mức 100%. Mỗi độ dịch lấy trung bình bốn hướng trên cùng 5.000 ảnh/seed. Accuracy clean dùng trong phép trừ được đo lại trên cùng CPU. Tệp `results/extension/baseline_summary.json` có từng seed và SD, biểu đồ đi kèm là `cifar10_baseline_analysis.png`. Hiệu ứng thay stem cần checkpoint ViT-Conv ghép cặp.

```powershell
python -m scripts.baseline_class_errors
python -m scripts.export_extension_baselines
python -m scripts.validation_translations runs/week3/vit_10_seed44/best.pt tmp/vit10_seed44_shifts.json --device cpu
python -m scripts.summarize_hien_baselines
```

Khi có checkpoint mới, xuất JSON cho hai mô hình bằng `src.evaluate --split val --predictions ...`. Ghép theo ID bằng `python -m scripts.paired_extension vit.json vit_conv.json --hierarchy results/splits/cifar100/hierarchy.json --out paired.json` (bỏ --hierarchy cho CIFAR-10). Với registry đủ ba seed, chạy `python -m scripts.rq1_effects inputs.csv effects.csv`. Chạy cùng backend cho hai mô hình; để so RQ3 với số CPU đã xuất thì đánh giá checkpoint mới bằng CPU hoặc chạy lại cả cặp trên cùng GPU.

## Trạng thái bàn giao trước mốc A

Đã tích hợp commit `36c81a0` của Lan Anh và chạy YAML smoke ViT-Conv trên CIFAR-100 bằng CPU (split 2028, train seed 44). Sau 1 epoch và 36 bước, checkpoint nạp lại đạt 203/5.000 ảnh validation đúng. Ghép với smoke ViT gốc trên cùng ảnh cho 56 ảnh cả hai đúng, 159 chỉ ViT đúng, 147 chỉ ViT-Conv đúng và 4.638 cả hai sai. Các số này kiểm tra đường chạy và phép ghép ID. Đánh giá hiệu quả của stem sẽ dùng recipe 100 epoch và ba cặp seed. [Bảng ghép](../results/extension/paired_smoke_vit_conv_seed44.json) · [Attention map từ checkpoint](../results/extension/smoke_vit_conv_seed44_figures/1_vit_conv_0.10_attention.png).

Nhóm đã nhận kiến trúc và API attention của Lan Anh, các gói kết quả seed 42 và 43, registry và bảng chi phí do Minh bàn giao. Nhóm cần duyệt danh sách checkpoint và giao thức trước buổi đánh giá test. Phạm vi dưới đây là validation ở mốc A+B.

## Kết quả validation của ba seed 42, 43 và 44

Registry có 54 lượt, gồm 18 baseline CIFAR-10 và 36 lượt mở rộng ở mốc A+B. Đã đối chiếu 54 checkpoint tốt nhất và 216 mã SHA-256 của 36 lượt mở rộng. Mỗi lượt mở rộng có 100 epoch và 5.000 dự đoán validation. Hiền chạy seed 44 trên Tesla T4. Hai seed 42 và 43 chạy trên cùng một GPU CUDA (16.275,75 MiB VRAM). Các kết quả dưới đây dùng ba cặp split/train seed 2026/42, 2027/43 và 2028/44. Mỗi cặp thay đổi cả tập ảnh lẫn khởi tạo mô hình.

### RQ1 · Hiệu ứng của stem theo tỷ lệ dữ liệu

| Dataset | Seed | Δ 10% | Δ 50% | Δ 100% | I |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 42 | +0,56 | +0,82 | −0,52 | +1,08 |
| CIFAR-10 | 43 | +0,60 | −0,76 | −0,18 | +0,78 |
| CIFAR-10 | 44 | −2,54 | −0,42 | +0,74 | −3,28 |
| CIFAR-10 | Trung bình ± SD | −0,46 ± 1,80 | −0,12 ± 0,83 | +0,01 ± 0,65 | −0,47 ± 2,44 |
| CIFAR-100 | 42 | +2,52 | +0,20 | −1,02 | +3,54 |
| CIFAR-100 | 43 | +2,06 | +0,02 | −0,42 | +2,48 |
| CIFAR-100 | 44 | +0,90 | +1,00 | −0,54 | +1,44 |
| CIFAR-100 | Trung bình ± SD | +1,83 ± 0,83 | +0,41 ± 0,52 | −0,66 ± 0,32 | +2,49 ± 1,05 |

Δ là accuracy ViT-Conv trừ ViT gốc, tính bằng điểm phần trăm trên cùng 5.000 ảnh. I bằng Δ ở 10% trừ Δ ở 100% trong từng seed. SD mẫu được tính trên ba hiệu số ghép cặp. Trên CIFAR-100, cả ba seed đều cho Δ dương ở 10% và âm ở 100%. Trên CIFAR-10, dấu của I đổi ở seed 44. Với ba cặp seed, bằng chứng về lợi ích khi ít dữ liệu chỉ nhất quán trên CIFAR-100. [Registry đầu vào](../results/extension/registry/rq1_val_input.csv) · [Kết quả chưa làm tròn](../results/extension/seed_validation/rq1_effects.csv)

### RQ2 · Những ảnh nào đổi kết quả khi thay stem?

Ở mức 10% của CIFAR-100, ViT-Conv giảm lần lượt 207, 103 và 65 lỗi nhầm sang superclass khác ở seed 42, 43 và 44. Số lỗi nhầm trong cùng superclass tăng 81, 0 và 20. Tổng hợp hai loại lỗi cho mức tăng ròng 126, 103 và 45 ảnh đúng. Ở mức 100%, số lỗi khác superclass tăng 120, 37 và 56, lớn hơn số lỗi cùng superclass giảm 69, 16 và 29. Cách phân rã này dùng superclass của nhãn fine có xác suất cao nhất. Cột `coarse_from_probs` đánh giá riêng cách cộng xác suất của năm lớp con. [Bảng lỗi phân cấp](../results/extension/seed_validation/hierarchy.csv) · [Số ảnh đúng riêng từng mô hình](../results/extension/seed_validation/paired_counts.csv)

**Đóng góp theo lớp.** Trên CIFAR-100 ở 10% dữ liệu, lớp `skunk` tăng ròng 16, 14 và 12 ảnh đúng trên 50 ảnh mỗi seed. Lớp `rocket` giảm 7, 4 và 7 ảnh. Ở 100%, lớp `pine_tree` tăng 5, 9 và 11 ảnh dù accuracy chung giảm. Trên CIFAR-10 ở 10%, lớp `deer` giảm 31, 13 và 75 ảnh trên 500 ảnh mỗi seed. Bảng liệt kê đủ các lớp, sắp theo tên. Mỗi số là số ảnh chỉ ViT-Conv đúng trừ số ảnh chỉ ViT đúng. Các ví dụ này được chọn sau khi quan sát dữ liệu. [Số ảnh đúng tăng ròng theo lớp](../results/extension/seed_validation/class_net_correct.csv)

**Đối chiếu thiết bị.** Với ViT gốc CIFAR-10 seed 42, CPU đúng 2.607 và 3.796 ảnh ở 10% và 100%, trong khi registry GPU ghi 2.608 và 3.795. ViT-Conv khớp cả hai mức. Vì thế Δ ghép ảnh trên CPU là +0,58 và −0,54 điểm, còn Δ theo registry là +0,56 và −0,52 điểm. Các cột `paired_delta_pp` và `registry_delta_pp` giữ riêng hai kết quả.

Các cặp CIFAR-100 dùng dự đoán GPU gốc. Các cặp CIFAR-10 dùng CPU cho cả hai mô hình vì baseline ViT cũ thiếu bản dự đoán GPU. Với ViT CIFAR-100 ở 100% dữ liệu, seed 43, đối chiếu cùng checkpoint trên 5.000 ID xác nhận GPU đúng 2.334 ảnh và CPU đúng 2.332 ảnh. Hai ảnh `43506` (kangaroo) và `18536` (skyscraper) chỉ đúng trên GPU. Ảnh `4502` (can) đổi nhãn dự đoán và cả hai đều sai. Bảng Δ/I và bảng ghép CIFAR-100 dùng số GPU gốc. [Đối chiếu từng ID](../results/extension/registry/seed43_gpu_cpu_diff.json)

**Attention.** Đã đối chiếu 30 checkpoint gồm 24 lượt chính và 6 lượt đối chứng positional embedding. Trên CIFAR-100 ở layer 0, tỷ trọng attention cục bộ của ViT-Conv thấp hơn ViT trung bình 2,13 điểm phần trăm ở 10% dữ liệu và 6,81 điểm ở 100% khi giữ đường chéo. Ở mức 100%, bỏ đường chéo vẫn cho chênh lệch −5,34 điểm. Tỷ trọng cục bộ giảm ở cả hai mức trong khi Δ accuracy đổi dấu. Riêng chỉ số này chưa giải thích được lợi ích của stem khi ít dữ liệu. [Hiệu số từng layer](../results/extension/attention/paired_stem_deltas_by_layer.csv)

### RQ3 · Độ bền khi dịch ảnh và chi phí

**Độ bền khi dịch ảnh.** Phép đo dùng CPU, padding reflect và cùng 5.000 ảnh cho từng cặp; mỗi độ dịch lấy trung bình bốn hướng. Ví dụ, trên CIFAR-100 seed 44 ở 100%, dịch 4 pixel làm accuracy giảm 2,785 điểm với ViT gốc và 3,530 điểm với ViT-Conv. Các bảng theo seed ghi cả clean accuracy (tử số và mẫu số), mức giảm accuracy, consistency và tỷ lệ giữ đúng trong số ảnh vốn được dự đoán đúng. [Số đếm theo từng checkpoint](../results/extension/robustness/)

Ở mức dịch 4 pixel, cả 12 cặp đều cho mức giảm accuracy của ViT-Conv lớn hơn ViT. Chênh lệch mức giảm, trung bình ± SD mẫu qua ba seed, là +0,88 ± 0,47 điểm ở CIFAR-10 10%, +0,80 ± 0,12 ở CIFAR-10 100%, +0,79 ± 0,25 ở CIFAR-100 10% và +0,69 ± 0,20 ở CIFAR-100 100%. Bằng chứng này chưa ủng hộ giả thuyết stem cải thiện độ bền với phép dịch đã chọn. Ở mức dịch 1 và 2 pixel, dấu chênh lệch có thể thay đổi, nhất là trên CIFAR-10. [Bảng bảy chỉ số qua ba seed](../results/extension/seed_validation/translation_summary.csv)

**Chi phí RQ3.** Trên CIFAR-100, stem thêm 5.936 tham số (+2,10%) và tăng 4,41% lượng MAC được đếm. Với FP32, batch 128, ảnh đầu vào đã nằm trên GPU, thời gian suy luận trung bình tăng từ 2,059 lên 2,253 ms/batch (+9,4%). Thời gian một bước huấn luyện tăng từ 7,867 lên 9,768 ms (+24,2%) và bộ nhớ cấp phát đỉnh tăng từ 305,96 lên 322,26 MiB. Mỗi cấu hình dùng 50 vòng làm nóng và 300 vòng đo. Chi phí đọc dữ liệu và chuyển ảnh lên GPU nằm ngoài phép đo này. [Số liệu của 18 cấu hình đo](../results/extension/registry/cost_benchmark.csv) · [Giao thức và các toán tử chưa được đếm](../results/extension/registry/cost_benchmark.json)

### Tái lập bảng validation

Từ gốc repo, tải checkpoint và dự đoán bằng Git LFS rồi chuẩn bị dữ liệu train CIFAR. Mỗi seed có 12 tệp dự đoán tại `results/extension/predictions/{run_id}.json`. Script tự tìm bản bàn giao khi thư mục run chưa có tệp gốc. Các phép đo dịch ảnh đã lưu trong `results/extension/robustness/` được dùng lại sau khi đối chiếu checkpoint và manifest. Các bảng tổng hợp nằm trong `results/extension/seed_validation/`.

```powershell
python -m scripts.hien_seed_validation --seed 42 --translations
python -m scripts.hien_seed_validation --seed 43 --translations
python -m scripts.hien_seed_validation --seed 44 --translations
python -m scripts.summarize_seed_validation
```

### Công việc tiếp theo của nhóm

Mốc A+B và phần phân tích validation RQ1–3 đã có đủ ba seed. Nhóm đã duyệt checkpoint và hoàn tất test bên dưới. Mốc C cũng đã hoàn thành và được đối chiếu bên dưới. Lan Anh rà hình minh họa và viết phần phương pháp ViT-Conv. Hiền ghép kết quả và thảo luận. Các thành viên review chéo báo cáo và slide trước khi nghiệm thu.

## Đánh giá test sau khi duyệt checkpoint

Danh sách 27 checkpoint CIFAR-100 và 9 ViT-Conv CIFAR-10 ở mốc A+B được nhóm duyệt trước khi đánh giá. Tại phiên bản nguồn `2725668`, script đã kiểm tra toàn bộ checkpoint, cấu hình, manifest, lịch sử 100 epoch và quy tắc chọn best trên validation trước lượt test đầu tiên. Đánh giá dùng CPU, FP32, batch theo cấu hình gốc. Từng lượt giữ đủ 10.000 ID ảnh, nhãn, xác suất và hash checkpoint. [Danh sách khóa](../results/extension/test/selected_registry.csv) · [Từng lượt test và checksum dự đoán](../results/extension/test/runs.csv)

| CIFAR-100 | Δ 10% | Δ 50% | Δ 100% | I |
|---|---:|---:|---:|---:|
| Seed 42 | +2,40 | +0,71 | −0,51 | +2,91 |
| Seed 43 | +1,73 | +0,42 | −0,52 | +2,25 |
| Seed 44 | +1,02 | +1,25 | +0,76 | +0,26 |
| Trung bình ± SD mẫu | +1,72 ± 0,69 | +0,79 ± 0,42 | −0,09 ± 0,74 | +1,81 ± 1,38 |

Các giá trị là điểm phần trăm. ViT-Conv tăng accuracy test ở 10% và 50% qua cả ba seed. I dương ở cả ba seed, hỗ trợ lợi ích lớn hơn ở 10% so với 100% trong thiết kế này. Ở 100%, dấu Δ đổi theo seed, nên kết quả test chưa cho thấy lợi ích nhất quán khi dùng toàn bộ dữ liệu. ResNet đạt trung bình 31,06%, 57,75% và 66,25% tại 10%, 50% và 100%, vẫn cao hơn cả hai ViT. [Δ/I chưa làm tròn](../results/extension/test/rq1_effects_cifar100.csv) · [Accuracy và SD từng mô hình](../results/extension/test/summary.csv)

ViT-Conv CIFAR-10 đạt accuracy test trung bình 51,44%, 67,16% và 74,74%. CIFAR-10 test đã được xem ở nghiên cứu trước, nên phần mở rộng trên dataset này có tính hậu nghiệm. Bảng Δ/I test ba seed ở đây áp dụng cho CIFAR-100. Các phép robustness và attention đã báo cáo ở trên dùng validation.

Tái lập bằng `python -m scripts.evaluate_extension_test --execute --device cpu`. Script dùng lại tệp test đã lưu khi checkpoint, manifest, thiết bị và số đếm khớp bản khóa. Git LFS lưu các tệp dự đoán tại `results/extension/test/predictions/`. Mốc C được đánh giá bằng validation theo phạm vi đã chốt, kết quả test đã xem cần được ghi rõ trong giới hạn của nghiên cứu tiếp theo.

## Mốc C · Fixed Updates trên validation CIFAR-10

Đã nhận commit `bf2cfd0` của Minh và đối chiếu đủ sáu lượt ResNet/ViT ở 10% dữ liệu qua seed 42/43/44. Cả 36 mã SHA-256 đều khớp. Sáu lịch LR khớp tuyệt đối 100 mốc của baseline 50%. Mỗi lượt chạy 17.600 bước, validation sau mỗi 176 bước, hoàn tất 488 vòng quét và 32 batch của vòng tiếp theo. Tổng 2.200.096 mẫu đã xử lý, so với 2.250.000 của baseline 50%. Dữ liệu train 10% có 4.500 ảnh, batch cuối mỗi vòng có 20 mẫu.

| Mô hình | 10%, 3.600 bước | 10%, 17.600 bước | 50%, 17.600 bước | Gain Fixed Updates | Khoảng cách còn lại |
|---|---:|---:|---:|---:|---:|
| ResNet | 74,34 ± 0,26% | 78,69 ± 0,16% | 88,32 ± 0,07% | +4,35 ± 0,16 điểm | 9,63 ± 0,22 điểm |
| ViT | 52,37 ± 0,22% | 55,23 ± 0,21% | 68,19 ± 0,50% | +2,86 ± 0,32 điểm | 12,96 ± 0,52 điểm |

Các độ lệch chuẩn là SD mẫu qua ba seed. Các gain và khoảng cách được tính ghép cặp trong từng seed trước khi tổng hợp. Gain thu hẹp 31,09% khoảng cách ban đầu ở ResNet và 18,08% ở ViT, tính bằng tỷ số hai giá trị trung bình. ResNet chọn checkpoint tại bước 14.432–15.664, ViT tại bước 5.104–6.688. [Bảng từng seed](../results/extension/fixed_updates/rq4_comparison.csv) · [Lịch học](../results/extension/fixed_updates/rq4_learning_curves.csv)

Đối chứng này cho thấy tăng ngân sách cập nhật trên tập 10% cải thiện accuracy nhưng vẫn còn khoảng cách lớn với tập 50%. Phần khoảng cách còn lại quan sát được ở cùng số bước chưa định lượng riêng tác động nhân quả của lượng dữ liệu. Hai nhánh vẫn khác số mẫu đã xử lý, số vòng quét và thứ tự batch. So với baseline 10% ban đầu, Fixed Updates đồng thời kéo dài lịch cosine theo bước cập nhật. Vì vậy, các tỷ lệ 31,09% và 18,08% mô tả mức thu hẹp khoảng cách theo recipe đã chạy.

Mốc C được triển khai sau khi nhóm đã xem kết quả test tại `e60fe9a`. Phạm vi RQ4 là validation CIFAR-10 của ResNet và ViT gốc. Các kết quả này có tính hậu nghiệm. [Giao thức, trạng thái và số đếm](../results/extension/fixed_updates/rq4_summary.json) · [Bàn giao Minh](minh-ban-giao-mo-rong.md)
