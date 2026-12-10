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

| Người | Cần gửi cho Hiền | Dùng để làm gì |
|---|---|---|
| Lan Anh | Đã nhận kiến trúc, cấu hình và API attention. Sau huấn luyện cần registry cùng best/last, config, metadata, log và hash của seed 42. | Ghép kết quả chính thức qua ba seed. |
| Minh | Recipe 100 epoch đã khóa và quy ước registry/run ID chung, GPU hoặc lịch chạy seed 44, phiên bản môi trường và nơi lưu run | Profiling, chạy các baseline và ViT-Conv trên cùng protocol. Gửi thêm gói seed 43 sau train; ở mốc C cần trainer Fixed Updates đã kiểm tra LR, resume và lịch validation. |

Nhóm chốt danh sách checkpoint trước buổi đánh giá test. Sau đó Hiền mới tổng hợp Δ/I chính thức, bảng hierarchical/robustness cho ViT-Conv và kết luận trên CIFAR-100.
