# Bàn giao tuần 4 của Hiền

**Người phụ trách:** Hiền (dữ liệu, mã đánh giá, thống kê, bảng báo cáo, trực quan hóa và kết quả test cuối).

## Trạng thái sau đối chiếu main ngày 02/12/2026

Đã pull main tới efc1b81 và kiểm tra bằng chứng đã lưu. Chín CSV ViT/ablation mô phỏng cũ đã được thu hồi tại results/week3/retracted_afe90b0 và thay bằng các lượt thực nghiệm do Lan Anh/Minh bàn giao. Audit hiện có 28 lượt validation, gồm 18 baseline, ba ablation, sáu Swin mở rộng và một Swin smoke, với 0 lỗi log.

Đã đối chiếu 18 bản ghi test với danh sách checkpoint khóa trước đánh giá, số ảnh đúng trên 10.000 ảnh và phép tính mean/SD qua ba cặp seed. Các bảng LaTeX sinh lại khớp nội dung báo cáo. Đã kiểm tra 15.000 dòng dự đoán ghép cặp ở 50% dữ liệu qua ba seed, khớp thứ tự chỉ số manifest, nhãn/nhóm lỗi, confusion matrix, số ảnh đúng và hash trong provenance.

Đã xác minh toàn bộ 28 checkpoint validation, đánh giá 18 checkpoint đã khóa trên tập test, kiểm tra demo và khả năng tái lập từ môi trường sạch (`docs/minh-week4.md`, `results/minh_week4/handoff.json`). Toàn bộ 36 thư mục run dưới runs/ hiện đã được công bố trực tiếp qua Git LFS (best.pt, last.pt) kèm config.yaml, metadata.json, metrics.csv và log TensorBoard trong Git; cả results/hien_week4/audit.json (verified_configs=28, verified_metadata=28, verified_checkpoint_hashes=28) và results/hien_week4/saved_delivery_review.json đều ghi nhận local_main_checkpoints=18 sau khi git lfs pull.

## Kết quả test cuối

| Train | ResNet mean ± SD | ViT mean ± SD |
|---|---:|---:|
| 10% | 74,56 ± 0,46% | 51,44 ± 0,25% |
| 50% | 87,68 ± 0,04% | 67,07 ± 0,10% |
| 100% | 91,72 ± 0,05% | 74,97 ± 0,58% |

SD mẫu dùng ddof=1 trên ba cặp seed. Tập test có 10.000 ảnh cho mỗi lượt. Các thí nghiệm ablation và Swin được đánh giá trên validation. Kết quả ablation mới ghi hiệu bỏ PE trừ baseline là -4,66; -6,28; -5,76 điểm %, trung bình -5,57 (SD 0,83). Cần diễn giải cùng việc giảm 6.240 tham số và phạm vi CIFAR-10.

## Sản phẩm đã có

- reports/final.pdf gồm 5 trang A4, ACL final, hai cột. Abstract sau chèn số liệu gồm 207 từ. Source tại reports/final.tex và reports/sections.
- slides/week4.pdf gồm 10 slide. Kịch bản tổng 11 phút, Lan Anh 220 giây, Minh 210 giây, Hiền 230 giây. Việc bấm giờ diễn tập chờ cả nhóm thực hiện.
- results/final_test giữ runs.csv, summary.csv và selected_registry.csv. results/hien_week4 giữ audit, bảng từng seed, thống kê và registry. results/minh_week4/paired giữ attention đa lớp, ghép lỗi, confusion matrix và provenance.
- scripts/check_saved_delivery.py kiểm tra bằng chứng đã commit mà không yêu cầu PyTorch hoặc checkpoint. scripts/week4_tables.py kiểm tra khóa test và sinh bảng báo cáo.
- src/predict.py xuất nhãn và xác suất ảnh đơn. Kết quả demo lưu tại results/week4_lanh và results/minh_week4.
- Gói nội bộ results/hien_week4/hien_week4_internal.zip có source, bảng/hình, PDF và checksum. Gói trọng số do Minh đóng tại runs/handoff/week4/minh_week4.zip, SHA-256 e698e6e066214f5456c9b35d49cf2bac03f58a0b7a311135b238291a37fc68bc.

## Các lệnh kiểm tra và tái lập

Chạy từ gốc repo trong môi trường đã cài requirements-dev.txt.

~~~powershell
git lfs pull
python -X utf8 -m scripts.reproduce_week4 --strict
python -X utf8 -m scripts.evaluate_final
python -X utf8 -m scripts.check_saved_delivery
python -X utf8 -m scripts.week4_tables --check-test
python -X utf8 -m scripts.week4_tables
python -X utf8 -m scripts.package_hien_week4
~~~

Sau khi chạy git lfs pull, toàn bộ trọng số, config.yaml, metadata.json và log từng lượt nằm đúng dưới runs/; lệnh reproduce_week4 --strict kiểm tra chặt cả mã băm best.pt lẫn sự tồn tại và tính khớp của config.yaml, metadata.json, last.pt và metrics.csv ở tất cả 28 lượt. Test cuối đã khóa kết quả một lần duy nhất, scripts.week4_tables --check-test và scripts.evaluate_final đối chiếu đầy đủ 18 lượt chính với registry (errors = []).

Toàn bộ bộ kiểm thử tự động của dự án (gồm kiểm tra accuracy/time/SD, khóa danh tính test, kiểm tra --strict khi thiếu config, đối chiếu thư mục Git LFS và kiểm thử PyTorch/CUDA trong runs/week4_env) đã chạy lại và đạt đủ 100%.

## Nội dung trình bày của Hiền

Slide 2 (70 giây) giải thích mẫu số 45.000 ảnh, tập con lồng nhau, split seed và train seed. Slide 6 (60 giây) trình bày data scaling validation, ba seed và SD. Slide 7 (60 giây) trình bày test sau khóa checkpoint, khoảng cách hai mô hình và giới hạn recipe. Slide 8 (40 giây) giải thích CLS → patch block cuối, trung bình head và bốn nhóm lỗi trên cùng ảnh.

Tài liệu vấn đáp chung ở docs/defense_questions.md, phần giải thích kiến trúc và các tình huống code của Lan Anh ở docs/lanh-defense-qa-week4.md.

## Việc cần nhóm hoàn tất trước khi nộp

1. Điền họ tên đầy đủ, MSSV và mã nhóm. Tên/MSSV đang để trống theo yêu cầu trước đó.
2. Xác nhận tỷ lệ đóng góp thực tế, nội dung khai báo AI và bản báo cáo cuối sau đọc chéo.
3. Đảm bảo quyền truy cập repo và hướng dẫn `git lfs pull` cho người chấm tải đầy đủ checkpoint/log theo checksum đã đối chiếu.
4. Diễn tập 10–12 phút và vấn đáp trực tiếp, ghi câu cần sửa sau buổi tập.
5. Đổi tên báo cáo theo NhomXX_DeTai03.pdf khi đã có mã nhóm, lưu bản nộp và xác nhận nộp theo hạn môn.
