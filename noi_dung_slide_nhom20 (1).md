# Nội dung Slide Bảo vệ Bài tập lớn Học sâu — Nhóm 20 (Đề tài 03)

- **Cơ sở đối chiếu:** Toàn bộ số liệu và kết luận bám sát báo cáo cuối kỳ (`baocao.pdf`).
- **Quy mô trình bày:** 15 slide, mỗi slide tập trung tối đa một hình hoặc một bảng chính để đảm bảo bố cục thoáng và dễ theo dõi.
- **Thời lượng dự kiến:** 10–12 phút (khoảng 11 phút) — Hiền (3 phút 50 giây) · Lan Anh (3 phút 40 giây) · Minh (3 phút 30 giây).

---

## Bảng phân bổ hình ảnh cho từng slide (tham khảo khi dàn trang)

| Slide | Nội dung hình minh họa | Đường dẫn tệp trong kho mã nguồn | Đối chiếu báo cáo |
|---:|---|---|---|
| **Slide 4** | Sơ đồ kiến trúc ViT gốc và nhánh Ablation | `reports/figures/vit_architecture_lanh.png` | Hình 1 |
| **Slide 6** | Đường cong mở rộng dữ liệu ResNet và ViT | `results/hien_week4/validation_scaling.png` | Hình 2 |
| **Slide 7** | Bản đồ attention đúng/sai và lỗi ghép cặp | `results/week4_lanh/visualizations/1_vit_0.10_attention.png` *(tùy chọn kèm `results/minh_week4/paired/d50_s42_errors.png`)* | Hình 3 |
| **Slide 9** | So sánh khối đầu vào ViT và ViT-Conv | `results/extension/attention/vit_vs_vit_conv_stem_diagram.png` | Mục 3.1 & Bảng 1 |
| **Slide 10** | Hiệu số $\Delta$ theo quy mô dữ liệu và từng seed | `results/extension/attention/stem_delta_vs_ratio.png` | Mục 5.2 & Bảng 5 |
| **Slide 11** | Ba chỉ số attention định lượng qua 4 tầng encoder | `results/extension/attention/attention_by_layer_3seed.png` | Mục 5.3 |
| **Slide 12** | Độ nhạy dịch ảnh theo từng mức dịch chuyển | `results/extension/cifar10_baseline_analysis.png` *(tùy chọn dùng nửa phải)* | Mục 5.4 |
| **Slide 13** | Đường học theo 17.600 bước cập nhật (Fixed Updates) | `results/extension/fixed_updates/rq4_learning_curves.png` | Mục 5.5 & Bảng 6 |
| **Slide 14** | Ảnh mẫu kiểm chứng suy luận | `results/minh_week4/demo_input.png` | Mục 4 (ảnh `airplane`) |

---

## Slide 1 · Trang bìa (15 giây — Người mở đầu)

> **Ghi chú dàn trang:** Giữ bố cục tối giản, không chèn biểu đồ.

- **Tên đề tài:** So sánh Vision Transformer và ResNet khi thay đổi lượng dữ liệu trên CIFAR-10 và mở rộng khảo sát Convolutional Stem
- **Học phần:** Bài tập lớn môn Học sâu · Đề tài 03 · Nhóm 20
- **Thành viên thực hiện:**
  - Nguyễn Thị Lan Anh — 24022256
  - Nguyễn Thị Hiền — 24022321
  - Nguyễn Nhật Minh — 24022406

---

## Slide 2 · Bài toán, Động lực và Phạm vi thực nghiệm (45 giây — Hiền)

> **Ghi chú dàn trang:** Trình bày bằng sơ đồ quy trình 3 khối ngang: `Ảnh RGB 32×32` $\rightarrow$ `Mô hình tự cài (~274 nghìn tham số)` $\rightarrow$ `Nhãn dự đoán, xác suất & bản đồ attention`.

- **Mục tiêu và dữ liệu bài toán:** Phân loại ảnh RGB kích thước $32\times32$ trên **CIFAR-10** (10 lớp, 60.000 ảnh) và mở rộng kiểm chứng trên **CIFAR-100** (100 lớp, 60.000 ảnh); đầu ra gồm nhãn dự đoán, phân phối xác suất theo lớp và bản đồ chú ý (*attention map*) đối với ViT.
- **Câu hỏi nghiên cứu trọng tâm:** Khi giữ số tham số tương đương và tăng tập huấn luyện qua ba mức **10%, 50%, 100%**, khoảng cách độ chính xác giữa ResNet và ViT tự cài biến đổi như thế nào, và những yếu tố nhiễu nào cần tách bạch khi diễn giải vai trò của *inductive bias*?
- **Hai hướng kiểm chứng mở rộng:**
  1. Thay tầng chia patch của ViT bằng khối tích chập đầu vào (**ViT-Conv**) trên cả CIFAR-10 và CIFAR-100.
  2. Giữ cố định ngân sách **17.600 bước cập nhật** để tách riêng ảnh hưởng của số bước tối ưu khỏi lượng ảnh.
- **Quy mô thực nghiệm:** 70 lượt huấn luyện thực tế đã kiểm toán toàn vẹn dữ liệu bằng mã băm SHA-256 (28 lượt giai đoạn CIFAR-10, 36 lượt mở rộng và 6 lượt đối chứng số bước), đi kèm 94 kiểm thử đơn vị đạt yêu cầu.

---

## Slide 3 · Giao thức dữ liệu và Kiểm soát rò rỉ (45 giây — Hiền)

> **Ghi chú dàn trang:** Vẽ sơ đồ phân chia thanh ngang thể hiện rõ tỷ lệ 45.000 train (ba tập con lồng nhau 4.500 $\subset$ 22.500 $\subset$ 45.000), 5.000 validation và 10.000 test khóa kín.

- **Bộ dữ liệu ảnh nhỏ $32\times32$:** CIFAR-10 (10 lớp) và CIFAR-100 (100 lớp chi tiết thuộc 20 *superclass*).
- **Phân tách cố định và chống rò rỉ:** 45.000 ảnh huấn luyện, 5.000 ảnh validation và 10.000 ảnh test chính thức chỉ mở một lần ở bước đánh giá cuối sau khi đã khóa checkpoint.
- **Tập con lồng nhau ($D_{10\%} \subset D_{50\%} \subset D_{100\%}$):** Lần lượt gồm 4.500, 22.500 và 45.000 ảnh phân tầng cân bằng lớp.
- **Đánh giá ghép cặp:** Tất cả kiến trúc sử dụng chung chỉ số ảnh qua ba cặp hạt giống (chia tập, khởi tạo) là (2026, 42), (2027, 43) và (2028, 44), cố định bằng manifest có kiểm tra SHA-256.

---

## Slide 4 · Kiến trúc gốc tự cài: ViT và ResNet tương đương tham số (55 giây — Lan Anh)

> **Ghi chú dàn trang:** Chèn `reports/figures/vit_architecture_lanh.png` chiếm khoảng 60% bên trái; đặt hai khối tóm tắt bên phải. Khi trình bày, chỉ theo luồng từ ảnh $32\times32$ qua lưới patch $8\times8$, token CLS và nhúng vị trí tới 4 khối Pre-LN Encoder.

- **Vision Transformer (ViT) — 274.282 tham số trên CIFAR-10:**
  - Tự cài đặt hoàn toàn từ các tầng cơ sở của PyTorch, không sử dụng lớp ViT dựng sẵn.
  - Chia ảnh thành lưới $8\times8$ gồm 64 patch $4\times4$, ghép token phân lớp và nhúng vị trí $E_{\text{pos}}$ thành chuỗi 65 token (chiều nhúng $D=96$).
  - Đi qua 4 khối Pre-LN Encoder (4 head, chiều mỗi head 24, MLP mở rộng hệ số 1,5), tách trọng số chú ý sau softmax để phục vụ phân tích attention.
- **ResNet đối chứng — 272.474 tham số (chênh 0,66% so với ViT):**
  - Thiết kế theo họ ResNet-20 cho ảnh nhỏ (loại bỏ tích chập $7\times7$ và max-pooling đầu vào nhằm bảo toàn độ phân giải $32\times32$).
  - Gồm tầng tích chập $3\times3$ mở đầu, tiếp nối bởi 3 giai đoạn (16, 32, 64 kênh; mỗi giai đoạn 3 khối dư với nhánh tắt chiếu $1\times1$), global average pooling và tầng phân loại tuyến tính.

---

## Slide 5 · Thiết lập huấn luyện và Đảm bảo tái lập (40 giây — Minh)

> **Ghi chú dàn trang:** Trình bày bảng siêu tham số gọn, không chèn thêm hình.

| Mô hình | Bộ tối ưu | Tốc độ học | Điều chuẩn |
|---|---|---|---|
| **ViT / ViT-Conv** | AdamW | $3\times10^{-4}$ | Weight decay 0,05; dropout 0,1 |
| **ResNet** | SGD (momentum 0,9) | 0,05 | Weight decay $5\times10^{-4}$ |
| **Swin** *(thăm dò)* | AdamW | $3\times10^{-4}$ | Weight decay 0,05; stochastic depth 0,1 |

- **Lịch huấn luyện chung:** 100 epoch, kích thước lô 128, lịch suy giảm cosine theo epoch; tổng số bước cập nhật tương ứng ở ba mức dữ liệu là **3.600**, **17.600** và **35.200 bước**.
- **Quy chuẩn kỹ thuật và tái lập:** Cố định thuật toán tất định trên GPU; chọn checkpoint tốt nhất theo top-1 validation (ưu tiên epoch sớm hơn khi hòa điểm); lưu đầy đủ trạng thái bộ tối ưu, lịch học và bộ sinh số ngẫu nhiên để tiếp tục huấn luyện; kiểm toán mã băm toàn bộ lượt chạy trước khi đánh giá test.

---

## Slide 6 · Kết quả đề bài gốc (CIFAR-10): ResNet dẫn đầu, ViT thu hẹp khoảng cách (50 giây — Hiền)

> **Ghi chú dàn trang:** Bên trái (48%) đặt biểu đồ `results/hien_week4/validation_scaling.png`; bên phải (50%) đặt bảng kết quả test. Khi trình bày, chỉ vào độ dốc lớn hơn của đường ViT và độ lệch chuẩn rất nhỏ qua 3 seed.

| Mức dữ liệu | ResNet Val (%) | **ResNet Test (%)** | ViT Val (%) | **ViT Test (%)** | Chênh lệch Test (ResNet − ViT) |
|---|---:|---:|---:|---:|---:|
| **10%** (4.500 ảnh) | 74,34 ± 0,26 | **74,56 ± 0,46** | 52,37 ± 0,22 | **51,44 ± 0,25** | **+23,12 ± 0,67** |
| **50%** (22.500 ảnh) | 88,32 ± 0,07 | **87,68 ± 0,04** | 68,19 ± 0,50 | **67,07 ± 0,10** | **+20,61 ± 0,14** |
| **100%** (45.000 ảnh) | 91,81 ± 0,01 | **91,72 ± 0,05** | 75,39 ± 0,74 | **74,97 ± 0,58** | **+16,74 ± 0,63** |

- **Nhận xét chính:** ResNet vượt trội ở cả ba mức dữ liệu nhờ giả định cục bộ và bất biến tịnh tiến của phép tích chập. Tuy nhiên, ViT hưởng lợi rõ hơn khi tăng số ảnh, giúp khoảng cách trên tập test thu hẹp **6,38 điểm phần trăm** từ mức 10% lên 100%.

---

## Slide 7 · Phân tích Attention và Phân rã lỗi ghép cặp trên CIFAR-10 (45 giây — Hiền)

> **Ghi chú dàn trang:** Đặt `results/week4_lanh/visualizations/1_vit_0.10_attention.png` bên trái; tùy chọn đặt thêm `results/minh_week4/paired/d50_s42_errors.png` bên phải. Khi trình bày, đối chiếu ảnh dự đoán đúng (attention bám thân và đuôi máy bay) với ảnh dự đoán sai sang lớp *dog* (attention phân tán trên nền đồng nhất ở mức 10% dữ liệu).

- **Phân rã lỗi trên cùng 5.000 ảnh validation (mức 50%, trung bình 3 seed):**
  - Cả hai cùng đúng: **3.207,7 ảnh** · Cả hai cùng sai: **382,0 ảnh**.
  - Chỉ ResNet đúng: **1.208,3 ảnh** · Chỉ ViT đúng: **202,0 ảnh**.
- **Phân bố lỗi theo lớp:** Khoảng cách nghiêng về ResNet lớn nhất ở các lớp có biến dạng hình thái và nền phức tạp như *cat* (+37,33 điểm), *bird* (+29,00 điểm) và *deer* (+23,27 điểm).

---

## Slide 8 · Thí nghiệm loại bỏ Positional Embedding và Nhánh thăm dò Swin (45 giây — Lan Anh & Minh)

> **Ghi chú dàn trang:** Sử dụng bảng đối chiếu gọn, không chèn thêm hình.

| Mô hình | Dữ liệu train | Số tham số | Validation Accuracy (%) | Chênh lệch so với ViT cùng mức |
|---|---:|---:|---:|---:|
| **ViT chuẩn** | 50% | 274.282 | **68,19 ± 0,50** | Mốc đối chiếu |
| **ViT bỏ $E_{\text{pos}}$** | 50% | 268.042 | **62,63 ± 0,33** | **−5,57 ± 0,83 điểm** |
| **Swin** *(khởi tạo từ đầu)* | 10% | 261.824 | **51,53 ± 1,04** | −0,85 điểm |
| **Swin** *(khởi tạo từ đầu)* | 100% | 261.824 | **78,18 ± 0,54** | **+2,79 điểm** |

- **Vai trò của nhúng vị trí:** Loại bỏ $E_{\text{pos}}$ khiến ViT trở thành mô hình bất biến hoán vị dạng "túi patch", làm độ chính xác giảm đồng loạt trên cả ba seed (trung bình −5,57 điểm phần trăm).
- **Nhánh thăm dò Swin:** Nhờ cơ chế chú ý cửa sổ cục bộ phân cấp, Swin vượt ViT +2,79 điểm ở mức 100% dữ liệu dù kém nhẹ ở mức 10%, song vẫn thấp hơn ResNet.

---

## Slide 9 · Thiết kế mở rộng ViT-Conv: Thay tầng chia patch bằng khối tích chập (45 giây — Lan Anh)

> **Ghi chú dàn trang:** Chèn `results/extension/attention/vit_vs_vit_conv_stem_diagram.png` chiếm khoảng 70% diện tích slide, đặt phần tóm tắt bên dưới.  
> **Lưu ý kiểm duyệt hình:** Ghi chú nhỏ trong ảnh gốc đang hiển thị `RF 7×7`, trong khi tính toán chính xác cho chuỗi ba lớp $3\times3$ stride $(2, 1, 2)$ là vùng tiếp nhận **$11\times11$ pixel** như trong báo cáo. Nên cập nhật lại nhãn trên hình hoặc nêu thống nhất là "vùng tiếp nhận chồng lấp $11\times11$ pixel" khi trình bày.

- **Cô lập thay đổi tại khối đầu vào:** Thay tầng chia patch $4\times4$ độc lập của ViT gốc bằng chuỗi ba lớp tích chập $3\times3$ (16, 16, 32 kênh; bước nhảy 2, 1, 2) kèm BatchNorm và GELU, kết thúc bằng tầng chiếu tuyến tính $1\times1$ sang 96 chiều.
- **Lý do giữ nguyên 65 token:** Tổng hệ số giảm mẫu bằng 4 giữ đúng lưới $8\times8$ và tái sử dụng toàn bộ 4 khối encoder, nhúng vị trí cùng thiết lập AdamW. Cách thiết kế này bảo toàn độ phức tạp self-attention theo độ dài chuỗi, cho phép đối chiếu trực tiếp bản đồ attention trên cùng tọa độ lưới và chỉ tăng khoảng **2,1%** tổng số tham số (280.218 trên CIFAR-10; 288.948 trên CIFAR-100).

---

## Slide 10 · Kết quả mở rộng RQ1: Hiệu quả của khối tích chập theo quy mô dữ liệu (55 giây — Lan Anh)

> **Ghi chú dàn trang:** Nửa trên chèn biểu đồ `results/extension/attention/stem_delta_vs_ratio.png`; nửa dưới đặt bảng tổng hợp $\Delta$ và $I$. Khi trình bày, chỉ rõ khung phải (CIFAR-100) có cả 3 seed nằm trên đường 0 ở mức 10% rồi dốc dần xuống 0 ở mức 100%, trái ngược với độ phân tán theo seed trên CIFAR-10.

| Tập đánh giá | $\Delta_{10\%}$ | $\Delta_{50\%}$ | $\Delta_{100\%}$ | $I = \Delta_{10\%} - \Delta_{100\%}$ |
|---|---:|---:|---:|---:|
| **CIFAR-10 val** | −0,46 ± 1,80 | −0,12 ± 0,83 | +0,01 ± 0,65 | −0,47 ± 2,44 |
| **CIFAR-100 val** | **+1,83 ± 0,83** | +0,41 ± 0,52 | −0,66 ± 0,32 | **+2,49 ± 1,05** |
| **CIFAR-100 test** | **+1,72 ± 0,69** | **+0,79 ± 0,42** | −0,09 ± 0,74 | **+1,81 ± 1,38** |

- **Kết luận RQ1:** Khối tích chập đầu vào phát huy hiệu quả nhất quán khi số mẫu trên mỗi lớp khan hiếm (**CIFAR-100 mức 10% — 45 ảnh/lớp**: tăng trung bình +1,72 điểm test, thu hẹp khoảng 13% khoảng cách tới ResNet), sau đó thu hẹp dần ở 50% và triệt tiêu ở 100%. Trên CIFAR-10 (450 ảnh/lớp ở mức 10%), hiệu quả không ổn định theo seed và gần như bằng không ở mức 50%–100%.

---

## Slide 11 · Kết quả mở rộng RQ2: Phân rã lỗi phân cấp và Dịch chuyển Attention (50 giây — Hiền & Lan Anh)

> **Ghi chú dàn trang:** Đặt biểu đồ `results/extension/attention/attention_by_layer_3seed.png` bên phải (58% chiều rộng); đặt hai khối phân tích bên trái. Khi trình bày, chỉ vào biểu đồ tỷ trọng chú ý cục bộ tại tầng đầu (L0), nơi đường ViT-Conv nằm thấp hơn ViT trên cả hai bộ dữ liệu.

- **Phân rã lỗi phân cấp trên CIFAR-100 validation (10% dữ liệu):**
  - ViT-Conv giảm rõ rệt lỗi nhầm sang *superclass* khác trên cả ba seed, kéo theo số ảnh dự đoán đúng tăng ròng ở mọi lần lặp (ví dụ lớp *skunk* tăng ổn định trên cả ba seed).
- **Hành vi attention qua các tầng encoder (đối chiếu cả hai quy ước giữ và bỏ đường chéo):**
  - Trên CIFAR-100, tầng đầu của ViT-Conv giảm tính cục bộ so với ViT gốc (−2,13 điểm ở 10% và −6,81 điểm ở 100%) và mở rộng khoảng cách chú ý sớm hơn.
  - **Nhận định:** Dịch chuyển attention mạnh nhất lại xuất hiện ở mức 100% — nơi $\Delta$ accuracy âm trên validation và gần bằng không trên test. Do đó, các chỉ số attention chỉ mô tả sự phân bổ lại tầm chú ý sau khi đặc trưng đã qua tích chập, chưa đủ để kết luận quan hệ nhân quả với độ chính xác.

---

## Slide 12 · Kết quả mở rộng RQ3: Đánh đổi Độ bền dịch ảnh và Chi phí tính toán (45 giây — Minh & Hiền)

> **Ghi chú dàn trang:** Trình bày dạng 2 cột đối xứng (Độ bền dịch ảnh bên trái, Chi phí GPU bên phải); tùy chọn chèn nửa phải của `results/extension/cifar10_baseline_analysis.png`.

- **Độ bền khi dịch ảnh 1, 2 và 4 pixel (4 hướng, reflect padding, 5.000 ảnh validation):**
  - Ở độ dịch nhỏ (1–2 pixel), ViT-Conv giữ nhãn dự đoán ổn định hơn ViT.
  - Tuy nhiên, tại mức dịch **4 pixel** (bằng đúng kích thước một patch), ViT-Conv suy giảm độ chính xác mạnh hơn ViT trong **cả 12/12 cặp thử** (chênh lệch mức giảm +0,69 đến +0,88 điểm).
  - Cải thiện độ chính xác trên ảnh gốc khi ít dữ liệu chưa chuyển hóa thành độ bền cao hơn trước phép dịch lớn.
- **Chi phí thực đo trên GPU CUDA (FP32, lô 128, 300 vòng đồng bộ):**
  - So với ViT trên CIFAR-100, khối tích chập chỉ thêm **2,10% tham số** và **4,41% MAC**, nhưng làm tăng độ trễ suy luận **+9,4%** (2,059 lên 2,253 ms/lô), thời gian mỗi bước huấn luyện **+24,2%** (7,867 lên 9,768 ms; tăng 31,8% trên CIFAR-10) và bộ nhớ đỉnh **+16,30 MiB** (305,96 lên 322,26 MiB).

---

## Slide 13 · Kết quả mở rộng RQ4: Đối chứng giữ cố định 17.600 bước cập nhật (50 giây — Minh)

> **Ghi chú dàn trang:** Đặt `results/extension/fixed_updates/rq4_learning_curves.png` ở nửa trên; đặt bảng tóm tắt ở nửa dưới. Khi trình bày, so sánh khung phải (ViT đạt đỉnh sớm quanh bước 5.100–6.700 rồi đi ngang do bão hòa dữ liệu) với khung trái (ResNet tiếp tục tăng tới bước 14.400–15.600).

| Mô hình (CIFAR-10 val) | 10% (3.600 bước) | 10% (17.600 bước) | 50% (17.600 bước) | Khoảng cách còn lại | Tỷ lệ thu hẹp |
|---|---:|---:|---:|---:|---:|
| **ResNet** | 74,34 ± 0,26% | **78,69 ± 0,16%** | 88,32 ± 0,07% | 9,63 ± 0,22 điểm | **31,09%** |
| **ViT** | 52,37 ± 0,22% | **55,23 ± 0,21%** | 68,19 ± 0,50% | 12,96 ± 0,52 điểm | **18,08%** |

- **Kết luận RQ4:** Tăng ngân sách tối ưu trên tập 10% lên ngang tập 50% giúp cải thiện độ chính xác nhưng chỉ giải thích được một phần chênh lệch (31,09% ở ResNet và 18,08% ở ViT). Phần khoảng cách chủ yếu còn lại vẫn gắn với sự giới hạn về số lượng ảnh huấn luyện.

---

## Slide 14 · Kiểm chứng suy luận, Giới hạn và Kết luận tổng hợp (45 giây — Minh & Hiền)

> **Ghi chú dàn trang:** Đặt ảnh mẫu `results/minh_week4/demo_input.png` kèm khung kết quả dự đoán (`airplane`, xác suất 99,99%) ở góc phải; đặt hai khối Giới hạn và Kết luận bên trái.

- **Kiểm chứng suy luận thực tế:** Chương trình suy luận nạp trực tiếp checkpoint đã khóa trên CPU, xác thực mã băm và trả về phân phối xác suất đầy đủ các lớp.
- **Giới hạn nghiên cứu:** Hai kiến trúc nền dùng bộ tối ưu riêng (SGD và AdamW); ba cặp hạt giống thay đổi đồng thời phép chia tập và khởi tạo; khối tích chập thay đổi đồng thời độ sâu tích chập, BatchNorm và GELU; đối chứng số bước được tiến hành hậu nghiệm trên tập validation.
- **Ba kết luận chính:**
  1. Ở quy mô 274–289 nghìn tham số trên ảnh $32\times32$, ResNet dẫn đầu tại mọi tỷ lệ dữ liệu; ViT thu hẹp khoảng cách khi tập huấn luyện mở rộng.
  2. Chèn khối tích chập đầu vào giúp ViT rõ nhất khi số ảnh trên mỗi lớp rất ít (CIFAR-100 10%: +1,72 điểm test), song đánh đổi bằng chi phí huấn luyện cao hơn và giảm độ bền ở phép dịch 4 pixel.
  3. So sánh công bằng giữa các họ kiến trúc cần đặt đồng thời trong quy mô dữ liệu, ngân sách bước cập nhật và các đánh đổi về chi phí lẫn độ bền.

---

## Slide 15 · Phân công đóng góp và Khai báo liêm chính học thuật (20 giây — Người kết thúc)

> **Ghi chú dàn trang:** Bố cục chữ sạch, không chèn hình.

- **Phân công đóng góp (đồng đều 33,3% mỗi thành viên):**
  - **Nguyễn Thị Lan Anh (33,3%):** Cài đặt ViT, thí nghiệm loại bỏ nhúng vị trí, thiết kế kiến trúc ViT-Conv, xây dựng sơ đồ kiến trúc và phân tích định lượng attention.
  - **Nguyễn Nhật Minh (33,3%):** Cài đặt ResNet, nhánh thăm dò Swin, hệ thống huấn luyện và lưu trữ checkpoint, kiểm toán tái lập, đo chi phí GPU, đối chứng số bước cập nhật và chương trình suy luận.
  - **Nguyễn Thị Hiền (33,3%):** Quy trình phân tầng dữ liệu CIFAR-10/100, giao thức khóa tập test, phân tích lỗi ghép cặp và lỗi phân cấp, đánh giá độ bền dịch ảnh, kiểm thử và tổng hợp báo cáo cùng slide.
- **Khai báo nguồn mã và công cụ AI:** ViT, ViT-Conv và ResNet được cài đặt từ các lớp cơ sở của PyTorch; nhánh Swin sử dụng thư viện `torchvision`. Công cụ AI được sử dụng ở vai trò hỗ trợ viết kiểm thử, vẽ sơ đồ và biên tập văn bản; nhóm trực tiếp thực thi toàn bộ thí nghiệm, kiểm toán dữ liệu và loại bỏ hoàn toàn các bản ghi mô phỏng cũ.
