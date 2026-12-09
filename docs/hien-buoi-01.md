# Buổi 1 · Giao thức đánh giá của Hiền

Áp dụng trước khi huấn luyện ViT-Conv. Hiền phụ trách cặp seed 2028/44 và tổng hợp qua cả ba cặp 2026/42, 2027/43, 2028/44. Quy tắc dưới đây dùng chung cho các kiến trúc.

## Dữ liệu và khóa phép so sánh

| Dataset | Manifest | Train/val mỗi lớp | Train mỗi lớp ở 10%, 50%, 100% |
|---|---|---|---|
| CIFAR-10 | Giữ manifest hiện hành trong `results/splits/` và đúng preprocessing của baseline | 4.500 / 500 | 450, 2.250, 4.500 |
| CIFAR-100 | `results/splits/cifar100/split_seed{seed}_manifest.json` | 450 / 50 | 45, 225, 450 |

Trong mỗi seed, chọn tập con phân tầng lồng nhau từ 45.000 ảnh, giữ 5.000 ảnh validation. ID ảnh gồm dataset, split gốc và chỉ số ảnh. Tính hash manifest theo quy ước `src.data.manifest_digest`. Chốt normalization CIFAR-100 dùng cùng hằng số RGB cho ba seed: mean (0.5071, 0.4867, 0.4408), std (0.2675, 0.2565, 0.2761), theo phương án hằng số chuẩn trong ghi chú kỹ thuật của nhóm. Checkpoint chọn theo accuracy validation, hòa chọn epoch sớm nhất. Giữ CIFAR-100 test đến buổi 15. CIFAR-10 test đã được xem trong nghiên cứu ban đầu.

## Chỉ số đăng ký trước

1. **RQ1.** Tính Δ bằng accuracy ViT-Conv trừ ViT trên cùng dataset, split, tỷ lệ, manifest và cặp seed. Dùng điểm phần trăm. I bằng Δ ở 10% trừ Δ ở 100% trong cùng seed. Báo cáo đủ ba giá trị, trung bình và SD mẫu. Δ dương ở 10% và I dương hỗ trợ nhận định stem cải thiện ở 10% và lợi ích ở 10% lớn hơn lợi ích ở 100% theo phép so sánh **Δ(10%) > Δ(100%)**. Kiểm tra dấu riêng từng seed và từng dataset. GapClosed là chỉ số phụ, chỉ diễn giải khi ResNet dẫn ViT và luôn công bố mẫu số bằng điểm phần trăm.
2. **RQ2.** Trên validation, ghép prediction theo ID, kiểm tra nhãn trùng trước khi tính hai chiều đổi đúng/sai. Với CIFAR-100, tách số lỗi fine cùng/khác superclass và kiểm tra tổng bằng số lỗi fine. Attention patch-to-patch dùng bán kính Chebyshev 1 ô, báo riêng ảnh hưởng đường chéo.
3. **RQ3.** Dịch trước Normalize, padding reflect, bốn hướng trái/phải/lên/xuống ở từng độ dịch 1, 2, 4 px. Trung bình bốn hướng theo ảnh rồi tổng hợp theo seed. Correct retention dùng mẫu số là số ảnh clean đúng của từng mô hình, ghi cả tử và mẫu.
4. **RQ4.** Đối chứng validation CIFAR-10 ở mốc C. Ghép cùng kiến trúc và seed, so 10% với 50% ở 17.600 bước, dùng cùng lịch LR và 100 cơ hội chọn checkpoint.

## Bàn giao cho nhóm

Minh xuất CSV từ registry đã kiểm tra, một dòng cho mỗi mô hình chính, gồm `dataset,split,ratio,split_seed,train_seed,architecture,manifest_sha256,correct,total`. Dùng `vit` và `vit_conv` cho cặp chính. Chạy `python -m scripts.rq1_effects input.csv effects.csv` từ gốc repo. Công cụ chỉ tổng hợp khi đủ cặp ở mọi tỷ lệ cung cấp, đủ hai đầu 10%/100% và đủ ba seed. Mỗi kết quả validation/test được xuất riêng theo dataset và split.

Buổi 2 của Hiền bắt đầu bằng loader CIFAR-100, ba manifest, bảng ánh xạ fine/coarse lấy từ tập train chính thức và kiểm tra hồi quy loader CIFAR-10. Buổi 3 kiểm tra đường đi từ loader đến logits và CSV với mô hình đã tích hợp.
