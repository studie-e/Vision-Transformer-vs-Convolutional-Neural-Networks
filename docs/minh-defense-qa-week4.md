# Tài liệu Diễn tập Thuyết trình & Vấn đáp Chéo Tuần 4 — Minh

**Người phụ trách:** Minh (ResNet, thí nghiệm mở rộng Swin, `src/train.py`, `src/checkpoint.py`, kiểm tra tái lập và demo; đọc chéo ViT của Lan Anh và dữ liệu/đánh giá của Hiền).  
**Tham chiếu:** [`slides/week4.tex`](../slides/week4.tex), [`docs/defense_questions.md`](defense_questions.md), [`docs/minh-week4.md`](minh-week4.md).

---

## Phần 1. Kịch bản Thuyết trình Cá nhân của Minh (Tổng 210 giây = 3 phút 30 giây)

Theo phân công 11 phút của nhóm trên 10 slide, **Minh trình bày Slide 4 (90s), Slide 5 (60s) và Slide 9 kèm điểm nhấn Swin ở Slide 10 (60s)**:

### 1. Slide 4 — ResNet tương đương tham số: 272.474 tham số (90 giây)
- Em cài đặt mô hình `CifarResNet` trong `src/models/resnet.py` theo thiết kế cho ảnh nhỏ $32\times32$ của He et al. (2015), khởi tạo trọng số hoàn toàn từ đầu bằng Kaiming normal.
- Thay vì tầng tích chập $7\times7$ stride 2 và max-pooling của ImageNet làm giảm độ phân giải quá sớm, tầng **stem** dùng `Conv2d(3, 16, kernel_size=3, stride=1, padding=1)` giữ nguyên kích thước không gian `[B, 16, 32, 32]`.
- Dữ liệu đi qua **3 stage residual** với số kênh `16 -> 32 -> 64`, mỗi stage gồm **3 `BasicBlock`** (tổng cộng 9 khối residual, 19 tầng tích chập + 1 tầng `Linear`). Ở block đầu của stage 2 và stage 3 (`stride=2`), kích thước không gian giảm từ $32\times32 \rightarrow 16\times16 \rightarrow 8\times8$; nhánh tắt dùng **projection shortcut $1\times1$ kèm BatchNorm** (Option B) để khớp cả chiều kênh lẫn chiều không gian trước phép cộng `self.relu(self.residual(x) + self.shortcut(x))`.
- Sau stage cuối, `AdaptiveAvgPool2d(1)` gom mỗi kênh về trung bình toàn cục `[B, 64]`, qua `Linear(64, 10)` xuất logits thô. Tổng tham số học được là **272.474**, chỉ chênh **0,66%** so với ViT của Lan Anh (274.282 tham số), nằm rất sâu trong ngưỡng $\le 10\%$.

### 2. Slide 5 — Ngân sách 100 epoch và quy tắc chọn checkpoint (60 giây)
- Cả hai mô hình dùng chung `src/train.py`, batch size `128`, 100 epoch và lịch giảm tốc độ học `CosineAnnealingLR(T_max=100)` theo từng epoch, tối ưu trực tiếp hàm mất mát `cross_entropy` trên logits thô.
- Sau bước tuning ngang ngân sách trên validation ở tuần 2, cấu hình được khóa cố định: ResNet dùng **SGD (`lr=0.05`, `momentum=0.9`, `weight_decay=5e-4`)**, còn ViT dùng **AdamW (`lr=3e-4`, `weight_decay=0.05`)**. Với 4.500 / 22.500 / 45.000 ảnh train, tổng số bước cập nhật qua 100 epoch lần lượt là **3.600 / 17.600 / 35.200 bước**.
- Cuối mỗi epoch, trainer tách rõ hai loại checkpoint trong `src/checkpoint.py`: `best.pt` chỉ ghi khi `val_accuracy > best` (dấu `>` nghiêm ngặt, hòa điểm giữ epoch sớm hơn để phục vụ đánh giá/suy luận), còn `last.pt` lưu đầy đủ `model`, `optimizer`, `scheduler`, `history`, `manifest_sha256` và trạng thái RNG để nối lại (`--resume`) chính xác ở ranh giới epoch.

### 3. Slide 9 (kèm nhánh Swin ở Slide 10) — Tái lập, Demo & Mở rộng Swin (60 giây)
- Trên ảnh validation cố định chỉ số `23171` của manifest `2026`, công cụ CLI `src.predict` nạp `runs/week2/resnet_d100_s42/best.pt`, kiểm tra `checked_config` và SHA-256 (`f0a24168f6d2...`), dự đoán đúng lớp **airplane** với xác suất **99,99%** trên CPU và xuất đủ phân phối 10 lớp.
- Khi huấn luyện lặp lại lượt `resnet_10_seed42` đủ 100 epoch từ môi trường sạch `runs/week4_env`, công cụ `scripts.handoff_week4` xác nhận trùng khớp tuyệt đối từng tensor trọng số (`model_tensors_equal = true`) và toàn bộ 100 dòng lịch sử học (`epoch_metrics_equal = true`). Toàn bộ 36 thư mục run đã được công bố qua Git LFS kèm `config.yaml`, `metadata.json`, `metrics.csv` và TensorBoard để người chấm tải về và kiểm tra checksum trực tiếp.
- Với nhánh mở rộng **Swin** (`src/models/swin.py`, 261.824 tham số, patch $2\times2$, cửa sổ dịch chuyển $4\times4$, độ rộng `26/52/104`), kết quả validation qua 3 seed đạt **51,53 ± 1,04%** ở 10% và **78,18 ± 0,54%** ở 100% dữ liệu — minh họa lợi ích của cửa sổ cục bộ phân cấp khi đủ dữ liệu, nhưng chỉ giữ trong phạm vi thăm dò trên validation và không đưa vào bảng test chính.

---

## Phần 2. Đáp án Chi tiết 13 Câu hỏi Vấn đáp Chung (`docs/defense_questions.md`)

1. **10% là 4.500 ảnh vì mẫu số là train sau tách validation. Vì sao dùng tập con lồng nhau? Cách hai mô hình chia sẻ cùng ảnh trong từng cặp seed?**
   - Từ 50.000 ảnh train gốc của CIFAR-10, `src/data.py` (phần Hiền) tách phân tầng 5.000 ảnh validation (500 ảnh/lớp) và 45.000 ảnh train (4.500 ảnh/lớp). Tập con lồng nhau ($D_{10\%} \subset D_{50\%} \subset D_{100\%}$) bảo đảm khi tăng tỷ lệ dữ liệu, tập lớn chứa trọn tập nhỏ cộng thêm dữ liệu mới thay vì lấy lại mẫu ngẫu nhiên rời rạc. Danh sách chỉ số được lưu trong `results/splits/split_seed{2026,2027,2028}_manifest.json`; cả ResNet và ViT đều kiểm tra khớp `manifest_sha256` khi huấn luyện và đánh giá.

2. **Split seed thay cả train và validation; train seed thay khởi tạo/shuffle. SD giữa các cặp bao gồm những nguồn biến thiên nào?**
   - Ba cặp hạt giống `(2026, 42)`, `(2027, 43)`, `(2028, 44)` thay đổi đồng thời `split_seed` và `train_seed`. Vì vậy độ lệch chuẩn mẫu (`ddof=1`) qua 3 lượt phản ánh biến thiên gộp của: (a) chọn mẫu phân tầng 45k/5k và tập con 10%/50%, (b) khởi tạo trọng số ngẫu nhiên của mạng, và (c) thứ tự trộn batch cùng phép tăng cường dữ liệu ngẫu nhiên (`RandomCrop`, `RandomHorizontalFlip`) và `Dropout`.

3. **Top-1 accuracy của 5.000 ảnh thay đổi theo bước $1/5.000 = 0{,}0002$. Vì sao `0,2647` cho biết log cần kiểm tra lại?**
   - Trong `src/train.py`, `val_accuracy = correct / samples` với `samples = 5000` và `correct` nguyên. Với `0,2647`, tích `0.2647 * 5000 = 1323.5` không nguyên nên không thể sinh ra từ phép đếm mẫu thật trên 5.000 ảnh validation. Hàm `check_history` trong `scripts/reproduce_week4.py` bắt chặt điều kiện `abs(accuracy * count - round(accuracy * count)) <= 1e-6` cho cả train và validation ở mọi epoch.

4. **Vì sao checkpoint tốt nhất dùng validation và hòa lấy epoch sớm hơn? Checkpoint cuối có mục đích gì?**
   - Chọn mô hình trên validation giữ tập test 10.000 ảnh hoàn toàn độc lập tới lần đánh giá cuối cùng. Trong `src/train.py` (dòng 286), điều kiện `improved = val['accuracy'] > best` dùng dấu `>` nghiêm ngặt nên khi hai epoch có cùng validation accuracy, hệ thống giữ bản đạt đỉnh sớm hơn. `last.pt` luôn lưu trạng thái của epoch vừa xong (gồm optimizer, scheduler, RNG, history) để phục vụ `--resume` khi gián đoạn và đối chiếu lịch sử 100 epoch.

5. **So sánh 100 epoch ở ba mức dữ liệu có cùng số bước không? Tính $\lceil N/128 \rceil \times 100$.**
   - Không cùng số bước cập nhật gradient. Với `batch_size = 128` và `drop_last = False`:
     - Mức 10% ($N=4.500$): $\lceil 4500 / 128 \rceil \times 100 = 36 \times 100 = 3.600$ bước.
     - Mức 50% ($N=22.500$): $\lceil 22500 / 128 \rceil \times 100 = 176 \times 100 = 17.600$ bước.
     - Mức 100% ($N=45.000$): $\lceil 45000 / 128 \rceil \times 100 = 352 \times 100 = 35.200$ bước (gấp $9{,}78$ lần mức 10%).

6. **ViT dùng patch 4×4 nên có 64 patch và CLS thành 65 token. Vì sao attention có shape `[B, 4, 65, 65]`?**
   - Ảnh $32\times32$ chia thành $(32/4)\times(32/4) = 64$ patch, ghép thêm 1 token `CLS` ở vị trí 0 thành chuỗi $T = 65$ token, chiều nhúng $D = 96$ chia đều cho $H = 4$ head ($d_k = 24$). Trong mỗi head, ma trận truy vấn $Q \in \mathbb{R}^{B\times 4\times 65\times 24}$ nhân với $K^\top \in \mathbb{R}^{B\times 4\times 24\times 65}$ tạo ra ma trận trọng số chú ý giữa mọi cặp token có shape `[B, 4, 65, 65]`.

7. **Trích CLS → patch block cuối trung bình head khác attention rollout thế nào? Heatmap 8×8 ánh xạ lên ảnh gốc ra sao?**
   - Trong `src/visualize.py`, nhóm lấy `weights[0, :, 0, 1:].mean(0)` tại block cuối cùng (`[-1]`): hàng 0 (`CLS`) chú ý tới 64 token patch (`1..64`), lấy trung bình trên 4 head thành lưới $8\times8$, rồi phóng từng ô lên $4\times4$ điểm ảnh bằng `np.repeat` để phủ khít ảnh $32\times32$. Khác với *attention rollout* (nhân tích lũy ma trận chú ý có cộng nhánh tắt qua tất cả các tầng), cách trích block cuối phản ánh trực tiếp trọng số chú ý ngay trước lớp phân loại nhưng chưa cộng gộp đường truyền qua 3 tầng trước đó.

8. **Nếu bỏ positional embedding, số tham số giảm $65\times96$. Vì sao cần cặp seed/recipe giống baseline khi phân tích ablation?**
   - Khi đặt `use_pos_embed=False` trong `src/models/vit.py`, tham số học được `pos_embed` shape `[1, 65, 96]` được thay bằng zero buffer cố định, giảm đúng $65 \times 96 = 6.240$ tham số ($274.282 \rightarrow 268.042$). Giữ nguyên 3 cặp `(split_seed, train_seed)` và toàn bộ siêu tham số AdamW ở mức 50% dữ liệu giúp cô lập biến khảo sát: độ giảm trung bình **$-5{,}57 \pm 0{,}83$ điểm %** trên validation phản ánh trực tiếp việc mất thông tin vị trí patch (cộng với chênh lệch nhỏ 2,28% số tham số).

9. **Residual shortcut và projection trong ResNet làm gì? Vì sao logits đi trực tiếp vào CrossEntropy?**
   - Trong `BasicBlock` (`src/models/resnet.py` dòng 41–57), phép cộng $y = \operatorname{ReLU}(F(x) + \text{shortcut}(x))$ tạo đường truyền đạo hàm bậc một trực tiếp ($\partial y / \partial x$ chứa thành phần đơn vị), giúp huấn luyện mạng sâu ổn định với SGD. Khi đổi stage (`stride=2`, số kênh tăng gấp đôi), hai nhánh khác kích thước nên `shortcut` dùng `Conv2d(in, out, kernel_size=1, stride=2, bias=False)` + `BatchNorm2d` để chiếu `x` về đúng shape của `F(x)`. Mô hình xuất **logits thô** vì `F.cross_entropy` kết hợp `LogSoftmax` và `NLLLoss` bằng phép tính `logsumexp` ổn định số học, tránh tràn số dưới nếu gọi `softmax` rồi mới lấy `log`.

10. **Bảng test hiện có đủ ba cặp seed cho cả ResNet và ViT. Giải thích cách tính SD mẫu, hiệu ghép cặp và giới hạn của ba lần lặp. Vì sao không trộn kết quả mô phỏng đã thu hồi vào bảng hiện hành?**
    - Với ba giá trị accuracy $x_1, x_2, x_3$ trên ba cặp seed, trung bình là $\bar{x} = \frac{1}{3}\sum_{i=1}^{3} x_i$ và SD mẫu dùng `statistics.stdev` ($ddof=1$): $s = \sqrt{\frac{1}{3-1}\sum_{i=1}^{3}(x_i - \bar{x})^2}$.
    - Hiệu ghép cặp tính trên từng cặp seed $d_i = \text{Acc}_{\text{ResNet}, i} - \text{Acc}_{\text{ViT}, i}$ rồi lấy trung bình và SD của $\{d_1, d_2, d_3\}$: trên test ở 10%, 50%, 100% hiệu trung bình giảm dần từ **$+23{,}12 \pm 0{,}67$** xuống **$+20{,}61 \pm 0{,}14$** và **$+16{,}74 \pm 0{,}63$ điểm %**. Ba cặp seed đủ cho thấy xu hướng nhất quán nhưng bậc tự do nhỏ ($df=2$), nên khoảng tin cậy thống kê còn rộng.
    - Chín tệp CSV mô phỏng cũ ở tuần 3 không xuất phát từ vòng huấn luyện thật (lệch bước đếm nguyên $1/5.000$ và không có checkpoint tương ứng), nên bắt buộc phải tách riêng tại `results/week3/retracted_afe90b0/` để bảo toàn tính xác thực và khả năng tái lập từ trọng số thật.

11. **Resume cần optimizer, scheduler và RNG nào? Vì sao chỉ đặt lại seed chưa đủ?**
    - `seed_everything(seed)` chỉ đặt trạng thái ngẫu nhiên về thời điểm đầu epoch 1. Nếu resume ở epoch $k$ mà chỉ đặt lại seed, thứ tự trộn mẫu và mặt nạ dropout sẽ lặp lại như epoch 1; đồng thời nếu không khôi phục bộ đệm vận tốc `momentum_buffer` của SGD hay moment bậc 1/2 (`exp_avg`, `exp_avg_sq`) của AdamW và vị trí `last_epoch` của `CosineAnnealingLR`, quỹ đạo cập nhật trọng số sẽ bị lệch. Do đó `src/checkpoint.py` lưu và khôi phục trọn bộ `model`, `optimizer`, `scheduler`, `random` (Python), `numpy`, `torch` CPU, `torch.cuda.get_rng_state_all()` và `loader.generator` của DataLoader.

12. **Có thể suy nguyên nhân từ một attention map hay từ chênh lệch accuracy của hai recipe không? Thiết kế thí nghiệm bổ sung thế nào?**
    - Không thể suy diễn nhân quả đơn nhất. Bản đồ attention chỉ cho biết trọng số trộn token ở block cuối chứ không đo độ nhạy đạo hàm toàn mạng; còn khoảng cách giữa ResNet (SGD) và ViT (AdamW) ở ngân sách 100 epoch chịu ảnh hưởng đồng thời của inductive bias, bộ tối ưu và số bước cập nhật tăng theo kích thước tập train. Để bóc tách sâu hơn, cần thiết kế thêm: (a) thí nghiệm cân bằng tổng số bước cập nhật (*step-matched*, ví dụ cố định 35.200 bước cho mọi tỷ lệ), và (b) khảo sát chéo cùng một optimizer hoặc bổ sung đánh giá Swin trên cùng tập chỉ số ghép cặp.

13. **Test cuối có được dùng để đổi LR/chọn seed không? Cách lưu registry và checkpoint hash giúp truy vết kết quả thế nào?**
    - Không. Mọi quyết định chọn siêu tham số và chọn `best.pt` đều khóa trên validation trước khi mở tập test. Tệp `results/hien_week4/checkpoint_registry.csv` ghi cứng 18 `run_id` chính kèm `manifest_sha256` và `checkpoint_sha256`; `scripts/evaluate_final.py` kiểm tra toàn bộ 18 tệp `best.pt`, `last.pt`, `config.yaml`, `metadata.json` khớp công thức khóa và mã băm rồi mới chạy test một lần duy nhất và lưu bản chụp `results/final_test/selected_registry.csv`. Công cụ `scripts/week4_tables.py --check-test` tiếp tục đối chiếu chéo danh tính `(architecture, ratio, train_seed, split_seed)` và SHA-256 trước khi xuất bảng báo cáo.

---

## Phần 3. Tình huống Đọc & Sửa Code Trực tiếp Khi Vấn đáp

- **Tình huống 1 (`src/models/resnet.py`): Đổi từ projection shortcut $1\times1$ (Option B) sang identity padding không tham số (Option A của bài báo He et al. trên CIFAR-10) thì sửa ở đâu và số tham số đổi bao nhiêu?**
  - Tại `BasicBlock.__init__` (dòng 41–47): nhánh `self.shortcut` hiện có ở đầu stage 2 (`16 -> 32`, stride 2) và đầu stage 3 (`32 -> 64`, stride 2). Số tham số của hai nhánh này là:
    - Stage 2: `Conv2d(16, 32, 1, stride=2, bias=False)` ($16\times32 = 512$) + `BatchNorm2d(32)` ($64$) = **576** tham số.
    - Stage 3: `Conv2d(32, 64, 1, stride=2, bias=False)` ($32\times64 = 2.048$) + `BatchNorm2d(64)` ($128$) = **2.176** tham số.
  - Nếu thay bằng lấy mẫu thưa `x[:, :, ::2, ::2]` và đệm không (`F.pad`) ở chiều kênh (Option A), mô hình giảm đúng $576 + 2.176 = 2.752$ tham số, còn **269.722** tham số (vẫn lệch chỉ 1,66% so với ViT).

- **Tình huống 2 (`src/models/resnet.py` & `src/inspect_model.py`): Nếu tăng `width` từ `16` lên `32` hoặc đổi `blocks_per_stage` từ `3` sang `2`, kích thước tensor và số tham số thay đổi thế nào?**
  - Đổi `blocks_per_stage` từ `3` xuống `2` (tương ứng ResNet-14 thay vì ResNet-20): mỗi stage bớt 1 `BasicBlock` giữ nguyên kênh (`16->16`, `32->32`, `64->64`), tổng tham số giảm còn **175.258** tham số (kiểm tra nhanh bằng `python -m src.inspect_model`).
  - Tăng `width` gấp đôi từ `16` lên `32` (các stage `32/64/128`): số tham số tích chập tăng xấp xỉ bình phương độ rộng ($\approx 4$ lần, lên hơn 1,08 triệu tham số), vượt xa ngân sách tương đương tham số với ViT (274.282).

- **Tình huống 3 (`src/models/swin.py`): Vì sao Swin trên ảnh $32\times32$ phải đổi `patch_size=[2, 2]` và `window_size=[4, 4]` thay vì `[4, 4]` và `[7, 7]` như Swin-T trên ImageNet?**
  - Với ảnh $224\times224$ của ImageNet, patch $4\times4$ cho lưới $56\times56$, sau 3 lần `PatchMerging` còn $7\times7$ chia hết cho cửa sổ $7\times7$. Trên CIFAR-10 ($32\times32$), nếu giữ patch $4\times4$ thì stage đầu chỉ còn $8\times8$, qua hai lần gộp patch giảm xuống $2\times2$ nhỏ hơn cửa sổ $7\times7$. Do đó `src/models/swin.py` (dòng 20–25) chọn `patch_size=[2, 2]` tạo lưới $16\times16 \rightarrow 8\times8 \rightarrow 4\times4$ qua 3 stage (`depths=[2, 2, 2]`), khớp hoàn toàn với cửa sổ dịch chuyển `window_size=[4, 4]`, và chọn `embed_dim=26` (`26/52/104` chia hết cho `num_heads=[2, 4, 8]`) để giữ tổng tham số ở **261.824**.

- **Tình huống 4 (`src/train.py`, `src/checkpoint.py` & `src/predict.py`): Nếu trong `src/predict.py` bỏ dòng `model.to(args.device).eval()` thì điều gì xảy ra với ResNet và ViT khi suy luận 1 ảnh?**
  - Nếu thiếu `.eval()`, mô hình ở chế độ mặc định `training=True`:
    - Với **ResNet**: `BatchNorm2d` sẽ tính mean/variance trực tiếp trên batch 1 ảnh thay vì dùng `running_mean`/`running_var` đã học (làm chuẩn hóa kênh sai lệch mạnh trên ảnh đơn), đồng thời cập nhật làm hỏng thống kê `running_*` trong bộ nhớ.
    - Với **ViT**: các lớp `Dropout(0.1)` vẫn ngẫu nhiên triệt tiêu 10% kích hoạt, khiến gọi `src.predict` nhiều lần trên cùng một ảnh cho ra xác suất khác nhau.
