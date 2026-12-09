# Rà soát & Lưu ý Kỹ thuật Triển khai Kế hoạch Nghiên cứu — Nhóm 20

**Tài liệu đối chiếu:** [`Ke_hoach_phan_cong_nhom_20.md`](../Ke_hoach_phan_cong_nhom_20.md)  
**Cơ sở kiểm tra:** Đối chiếu trực tiếp với mã nguồn hiện hành (`src/models/vit.py`, `src/models/resnet.py`, `src/train.py`, `src/data.py`, `src/evaluate.py`) và log thời gian GPU thực đo trong `results/hien_week4/per_seed.csv`.

---

## 1. Đánh giá tổng thể & Dự toán ngân sách GPU thực đo

### 1.1. Điểm mạnh của kế hoạch
- **Mạch nghiên cứu chặt chẽ:** Xuất phát trực tiếp từ kết quả 18 baseline đã khóa trên CIFAR-10 (hiệu test ResNet − ViT giảm từ `+23,12` xuống `+16,74` điểm %), đặt câu hỏi nhân quả rõ ràng về vai trò của **Convolutional Stem (`ViT-Conv`)** theo *Xiao et al. (2021)* ở chế độ ít dữ liệu và kiểm chứng lặp lại trên **CIFAR-100**.
- **Hệ thống câu hỏi và chỉ số định trước rõ ràng:** Chỉ số lợi ích $\Delta(r, s)$ và chỉ số tương tác quy mô dữ liệu $I(s) = \Delta(10\%, s) - \Delta(100\%, s)$ rất sắc gọn; tách bạch rõ kết quả hậu nghiệm trên CIFAR-10 với tập test giữ kín đến Buổi 15 của CIFAR-100.
- **Chia mốc A → D an toàn:** Bảo đảm luôn có sản phẩm hoàn chỉnh ngay từ Mốc A, đồng thời việc mỗi thành viên phụ trách trọn một cặp seed (`Lan Anh: 2026/42`, `Minh: 2027/43`, `Hiền: 2028/44`) giúp cả 3 làm chủ toàn bộ pipeline khi vấn đáp cá nhân.

### 1.2. Dự toán thời gian GPU từ log thực tế đã chạy
Thời gian huấn luyện trung bình 100 epoch trên GPU thực nghiệm hiện có của nhóm (`results/hien_week4/per_seed.csv`):
- **ResNet:** 10% $\approx 2{,}0$ phút/run · 50% $\approx 9{,}2$ phút/run · 100% $\approx 19{,}2$ phút/run.
- **ViT:** 10% $\approx 1{,}6$ phút/run · 50% $\approx 9{,}1$ phút/run · 100% $\approx 16{,}0$ phút/run.
- **Ước tính `ViT-Conv`** (cộng thêm thời gian validation mỗi epoch và stem tích chập): 10% $\approx 2{,}2$ phút · 50% $\approx 11{,}0$ phút · 100% $\approx 20{,}5$ phút.

| Mốc | Số run mới | Ước tính tổng GPU-giờ (cả nhóm) | Trung bình mỗi người (chia 3 seed) | Khuyến nghị |
|---|---:|---:|---:|---|
| **Mốc A** (Cam kết) | 27 | ~5,0 – 5,5 giờ | ~1,8 giờ | Hoàn toàn khả thi trong Buổi 4–8. |
| **Mốc B** (+CIFAR-100 50%) | +9 (lũy kế 36) | +1,6 giờ (~7,0 giờ) | +0,55 giờ (~2,35 giờ) | **Rất nên thực hiện** để đường scaling CIFAR-100 có đủ 3 điểm `10%–50%–100%` (thấy được độ cong bão hòa thay vì chỉ nối 2 đầu mút). |
| **Mốc C** (+Fixed Updates 10%) | +6 (lũy kế 42) | +1,1 giờ (~8,1 giờ) | +0,37 giờ (~2,7 giờ) | Khả thi cao, giải quyết trọn vẹn RQ4. |
| **Mốc D** (Tùy chọn) | +9 (lũy kế 51) | +1,6 giờ (~9,7 giờ) | +0,55 giờ (~3,3 giờ) | Chỉ mở khi A–C đã khóa xong bảng và còn dư thời gian viết. |

*(Lưu ý: Nếu chạy trên Google Colab T4 miễn phí, nhân hệ số khoảng $1{,}8\times - 2{,}2\times$ so với GPU máy bàn của Minh — vẫn nằm gọn trong hạn mức quota 10 ngày.)*

---

## 2. Năm lưu ý kỹ thuật ("bẫy ngầm") cần chốt ngay ở Buổi 1–2

### Lưu ý 1 — Bẫy vượt ngưỡng tham số `≤ 3%` khi thiết kế `ViT-Conv` (Phần Lan Anh)
- **Ràng buộc trong kế hoạch (Mục 5):** Giữ nguyên lưới $8\times8$ token, `CLS`, `pos_embed`, 4 khối Encoder và `head` như `ViT` gốc; tổng số tham số của `ViT-Conv` chênh **không quá 3%** so với `ViT` cùng số lớp.
- **Con số toán học cụ thể:**
  - Trên CIFAR-10 (`num_classes=10`): `ViT` có **274.282** tham số (`3%` tương ứng tối đa **`±8.228` tham số**).
  - Trên CIFAR-100 (`num_classes=100`): tầng `Linear(96, 100)` tăng thêm $90 \times 96 + 90 = 8.730$ tham số $\rightarrow$ `ViT` có **283.012** tham số (`3%` tương ứng **`±8.490` tham số**; trong khi `ResNet` trên CIFAR-100 có `272.474 + 90×64 + 90 =` **278.324** tham số, lệch $1{,}66\%$ so với `ViT`).
  - Lớp `PatchEmbedding` hiện tại (`Conv2d(3, 96, kernel_size=4, stride=4, bias=True)`) chỉ có **4.704 tham số**. Do toàn bộ phần thân sau stem giữ nguyên (`269.578` tham số ở CIFAR-10), **toàn bộ `ConvStem` không được vượt quá `4.704 + 8.228 = 12.932` tham số!**
- **Cảnh báo:** Nếu chọn số kênh stem theo tỷ lệ phổ biến $3 \rightarrow 24 \rightarrow 48 \rightarrow 96$ với tích chập $3\times3$, riêng stem sẽ tốn **52.824 – 62.136 tham số** (làm tổng tham số vọt lên **+17,5% đến +20,9%**, vi phạm ngưỡng 3%).
- ** Cấu hình `ConvStem` đề xuất (đúng chuẩn *Xiao et al., 2021* — chuỗi `Conv3×3-BN-GELU` kết thúc bằng phép chiếu tuyến tính `Conv1×1`, chênh đúng `+2,16%`):**

| Tầng trong `ConvStem` | Cấu hình chi tiết | Kích thước Tensor ra | Số tham số |
|---|---|---:|---:|
| Tầng 1 (hạ mẫu $\div 2$) | `Conv2d(3, 16, k=3, s=2, p=1, bias=False)` + `BatchNorm2d(16)` + `GELU` | `[B, 16, 16, 16]` | $432 + 32 = 464$ |
| Tầng 2 (trích đặc trưng cục bộ) | `Conv2d(16, 16, k=3, s=1, p=1, bias=False)` + `BatchNorm2d(16)` + `GELU` | `[B, 16, 16, 16]` | $2.304 + 32 = 2.336$ |
| Tầng 3 (hạ mẫu $\div 2$) | `Conv2d(16, 32, k=3, s=2, p=1, bias=False)` + `BatchNorm2d(32)` + `GELU` | `[B, 32, 8, 8]` | $4.608 + 64 = 4.672$ |
| Tầng 4 (chiếu kênh sang $D=96$) | `Conv2d(32, 96, k=1, s=1, p=0, bias=True)` *(không BN/activation sau chiếu)* | `[B, 96, 8, 8]` | $3.072 + 96 = 3.168$ |
| **Tổng `ConvStem`** | Trải phẳng `[B, 96, 8, 8]` $\rightarrow$ `[B, 64, 96]` (giữ đúng 64 patch token) | `[B, 64, 96]` | **10.640** (`+5.936` so với PatchEmbed) |

  $\Rightarrow$ Tổng tham số toàn mạng `ViT-Conv`:
  - **CIFAR-10:** `280.218` so với `274.282` của `ViT` (**`+2,16%` < 3%**).
  - **CIFAR-100:** `288.948` so với `283.012` của `ViT` (**`+2,10%` < 3%**).
  - Vùng tiếp nhận (*receptive field*) của mỗi token lưới $8\times8$ mở rộng lên cửa sổ chồng lấp **$7\times7$ pixel** trên ảnh $32\times32$ (thay vì ô rời rạc $4\times4$ không chồng lấp của `ViT` gốc).

---

### Lưu ý 2 — Khớp lịch LR, ranh giới đánh giá và resume cho `Fixed Updates` ở RQ4 (Phần Minh)
- **Vấn đề trong `src/train.py` hiện tại:** Vòng huấn luyện đang buộc chặt theo đơn vị `epoch`:
  - Ở baseline 50% (`22.500` ảnh, `batch_size=128`): mỗi epoch có $\lceil 22500 / 128 \rceil = \mathbf{176}$ bước, 100 epoch = **17.600 bước**, và `CosineAnnealingLR(T_max=100)` cập nhật LR **1 lần sau mỗi 176 bước** (cùng 100 lần chạy validation chọn `best.pt`).
  - Ở tập 10% (`4.500` ảnh, `batch_size=128`): mỗi epoch chỉ có $\lceil 4500 / 128 \rceil = \mathbf{36}$ bước (batch cuối của mỗi lượt quét có $4500 \bmod 128 = 20$ ảnh).
  - **Chú ý phép chia không chẵn:** $17.600$ **không chia hết** cho $36$ ($17.600 = 488 \times 36 + 32$ bước), và mốc kiểm tra $176$ bước cũng rơi vào giữa một lượt quét dữ liệu ($176 = 4 \times 36 + 32$).
- **Cách cài đặt chuẩn ở Buổi 2 & Buổi 10:**
  1. Bổ sung chế độ chạy theo bước (`max_steps: 17600`, `eval_every_steps: 176`) trong `src/train.py`.
  2. Dùng vòng lặp lấy batch liên tục qua `train_loader` (khi hết 36 batch của một lượt quét dữ liệu thì khởi tạo vòng quét mới với RNG tiếp nối; ghi nhận cả `passes_completed` và `samples_seen` vào log vì batch thứ 36 chỉ có 20 mẫu thay vì 128 mẫu).
  3. Tại mỗi mốc `global_step % 176 == 0` (`176, 352, ..., 17600` — đúng **100 mốc**): chạy `evaluate` trên validation, cập nhật `best.pt` (hòa giữ mốc sớm hơn), gọi `scheduler.step()` đúng 1 lần trên `CosineAnnealingLR(T_max=100)` và lưu `last.pt` để đảm bảo **dãy 100 giá trị LR và 100 cơ hội chọn checkpoint giống hệt 100% với baseline 50%**.

---

### Lưu ý 3 — Tránh phá vỡ hồi quy CIFAR-10 khi mở rộng `src/data.py` & `src/evaluate.py` sang CIFAR-100 (Phần Hiền)
- **Các chỗ đang hardcode CIFAR-10 trong mã nguồn:**
  - `src/data.py`: hằng `CLASSES` (10 lớp), `NUM_CLASSES = 10`, `CIFAR10_MEAN / CIFAR10_STD`, hàm tạo/đọc manifest `results/splits/split_seed{seed}_manifest.json`.
  - `src/evaluate.py`: hàm `checked_config()` kiểm tra chuỗi thông báo CIFAR-10 và dòng 122 gọi trực tiếp `datasets.CIFAR10(...)`.
- **Quy tắc an toàn khi sửa ở Buổi 2:**
  1. **Không ghi đè thư mục manifest cũ:** Giữ nguyên `results/splits/split_seed{2026,2027,2028}_manifest.json` cho CIFAR-10 để không làm đổi `manifest_sha256` của 18 baseline đã khóa và 66 unit test hiện tại. Đặt manifest CIFAR-100 sang thư mục tách biệt `results/splits/cifar100/split_seed{2026,2027,2028}_manifest.json` và lưu rõ trường `"dataset": "cifar100"`, `"num_classes": 100` bên trong JSON.
  2. **Thống kê chuẩn hóa (Normalization):**
     - Với **CIFAR-10**: bắt buộc giữ nguyên `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)` để tái sử dụng hợp lệ 18 checkpoint baseline cũ.
     - Với **CIFAR-100**: chốt **một bộ hằng số cố định duy nhất** trước khi train (ví dụ hằng số chuẩn CIFAR-100 `mean=(0.5071, 0.4867, 0.4408)`, `std=(0.2675, 0.2565, 0.2761)`, hoặc tính trên 45k ảnh train của seed tham chiếu và khóa cứng vào code/config) để cả 3 seed dùng chung đúng một phép biến đổi đầu vào.
  3. **Kiểm tra chia chẵn phân tầng 100 lớp & ánh xạ 100 → 20 superclass:**
     - CIFAR-100 có 500 ảnh train/lớp $\rightarrow$ tách 45k/5k cho đúng **450 ảnh train/lớp** và **50 ảnh val/lớp**; ba mức tỷ lệ `10% / 50% / 100%` đều chia chẵn nguyên (**`45 / 225 / 450` ảnh/lớp**).
     - Lưu bảng ánh xạ `fine_to_coarse` (100 lớp con $\rightarrow$ 20 superclass chính thức của Krizhevsky, mỗi superclass gồm đúng 5 lớp fine) thành hằng số có kiểm thử tổng xác suất và kiểm thử bảo toàn số lỗi: $\text{Lỗi}_{\text{fine}} = \text{Lỗi}_{\text{cùng superclass}} + \text{Lỗi}_{\text{khác superclass}}$.

---

### Lưu ý 4 — Khóa công thức định lượng Attention (RQ2) và chế độ biên khi Dịch ảnh (RQ3)

1. **Ba chỉ số định lượng Attention (Phần Lan Anh — Buổi 5–6):**
   - Ma trận attention ở mỗi block $\ell \in \{1..4\}$ và head $h \in \{1..4\}$ có kích thước `[B, 4, 65, 65]`.
   - Khi tính **attention patch-to-patch** theo Mục 5 (`A_patch = A[:, :, 1:, 1:]` kích thước `[B, 4, 64, 64]`):
     - Vì đã cắt bỏ cột `0` (token `CLS`), tổng mỗi hàng của `64` patch còn lại nhỏ hơn 1 $\rightarrow$ cần chuẩn hóa lại từng hàng: $\tilde{A}_{ij} = \frac{A_{ij}}{\sum_{k=1}^{64} A_{ik} + \varepsilon}$ (hoặc ghi rõ trường hợp xử lý đường chéo tự chú ý $i=j$: nên báo cáo song song bản *có đường chéo* và *loại đường chéo* vì ở tầng nông token hay tự chú ý chính nó).
     - **Đơn vị khoảng cách (`Mean Attention Distance`):** Nên tính theo khoảng cách Euclid trên tọa độ tâm patch trong lưới $8\times8$ (đơn vị **ô lưới patch** hoặc nhân $4$ sang **pixel**, với đường chuẩn đối chiếu là kỳ vọng của phân bố đều $\tilde{A}_{ij} = 1/64$).
     - **Entropy chuẩn hóa:** $H_i = -\sum_{j=1}^{64} \tilde{A}_{ij} \ln \tilde{A}_{ij}$ (có thể chia $\ln 64$ để quy về thang $[0, 1]$, trong đó $1$ là chú ý trải đều tối đa).
     - **Tỷ lệ chú ý cục bộ (`Local Attention Ratio`):** Khóa bán kính cửa sổ lân cận $8$-connected (Chebyshev distance $\max(|r_i - r_j|, |c_i - c_j|) \le 1$, tức vùng $3\times3$ patch quanh patch $i$) để đo trực tiếp lượng trọng số tập trung quanh lân cận không gian.

2. **Chế độ Padding khi Dịch ảnh 1 / 2 / 4 pixel ở RQ3 (Phần Hiền — Buổi 7–11):**
   - Trên ảnh nhỏ $32\times32$, nếu dịch 4 pixel bằng `zero-padding` (điền viền đen), vùng viền nhân tạo chiếm tới $12{,}5\% - 23{,}4\%$ diện tích ảnh và sinh cạnh sắc giả tạo.
   - **Khuyến nghị:** Khóa phép dịch chính dùng **`reflect` hoặc `edge/replicate` padding** trên ảnh trước `Normalize` (cố định 4 hướng chính: phải, trái, xuống, lên rồi lấy trung bình trên từng ảnh).
   - **Điểm lý thuyết cực đắt để phân tích:** Dịch **1 hoặc 2 pixel** làm cắt ngang ranh giới lưới chia patch $4\times4$ của `ViT` gốc, trong khi dịch đúng **4 pixel** chỉ dịch chuyển nguyên vẹn chỉ số ô lưới đi 1 bước! So sánh độ sụt tại `1–2 px` với `4 px` giữa `ViT` và `ViT-Conv` sẽ kiểm chứng trực tiếp tác dụng làm mượt biên patch của convolutional stem.

---

### Lưu ý 5 — Quy tắc hợp nhất kết quả khi chạy phân tán 3 máy & Bổ sung tham chiếu ResNet

1. **Tách biệt chỉ số chất lượng và chỉ số tốc độ phần cứng:**
   - Ba thành viên chạy 3 cặp seed trên các thiết bị GPU có thể khác nhau (máy cá nhân, Colab, Kaggle). Accuracy và dự đoán ghép cặp hoàn toàn hợp lệ qua các máy (khi ghi rõ tên GPU/PyTorch trong `metadata.json`), nhưng **tuyệt đối không lấy trung bình cột `train_seconds_total` hay `peak_cuda_mb` giữa 3 máy khác nhau** để đưa vào bảng so sánh tốc độ. Toàn bộ bảng Latency / Throughput / Peak VRAM / MACs phải lấy từ phép đo tập trung trên **cùng một máy, cùng batch size và warm-up** của Minh ở Buổi 12–13.
2. **Bổ sung tỷ lệ thu hẹp khoảng cách so với ResNet ở RQ1:**
   - Bên cạnh $\Delta(r, s) = \text{Acc}(\text{ViT-Conv}) - \text{Acc}(\text{ViT})$ và $I(s) = \Delta(10\%, s) - \Delta(100\%, s)$, khi viết bảng tổng hợp nên ghi kèm **phần trăm thu hẹp khoảng cách với ResNet**:
     \[
     \text{GapClosed}(r, s) = \frac{\text{Acc}(\text{ViT-Conv}, r, s) - \text{Acc}(\text{ViT}, r, s)}{\text{Acc}(\text{ResNet}, r, s) - \text{Acc}(\text{ViT}, r, s)} \times 100\%
     \]
     Chỉ số này kết nối trực tiếp `ViT-Conv` với mốc chuẩn `ResNet` ngay trong tiêu đề đề tài.

---

## 3. Checklist chốt nhanh cho cuộc họp Buổi 1

- [ ] **Lan Anh:** Chốt kiến trúc `ConvStem` 4 tầng (`3→16→16→32→96`, `10.640` tham số, lệch `+2,16%` trên CIFAR-10 và `+2,10%` trên CIFAR-100) để khóa bảng đối chứng tham số trước khi cài đặt ở Buổi 2.
- [ ] **Hiền:** Chốt đường dẫn manifest tách riêng `results/splits/cifar100/`, hằng số `CIFAR100_MEAN/STD` cố định cho cả 3 seed, chế độ `reflect/replicate padding` cho phép dịch 1/2/4 pixel và bán kính cục bộ $3\times3$ patch cho metric attention.
- [ ] **Minh:** Kiểm kê quota GPU thực tế của 3 thành viên, xác nhận kế hoạch nhắm trọn **Mốc A + B + C (42 run $\approx$ 8,1 giờ GPU)** và thống nhất thiết kế vòng lặp `max_steps=17600, eval_every_steps=176` cho RQ4.
