# Bàn giao Phân tích Attention theo Layer (RQ2) — Lan Anh → Hiền

**Người phụ trách:** Nguyễn Thị Lan Anh (`24022256`).  
**Script tái lập:** `scripts/attention_rq2.py` · **Script vẽ hình:** `scripts/plot_lanh_extension.py` · **Kiểm thử đơn vị:** `tests/test_attention_rq2.py`.  
**Dữ liệu nguồn (đủ 30/30 lượt, `missing_runs: []`):** `results/extension/attention/` (`per_run_layer_metrics.csv`, `per_run_head_metrics.csv`, `summary_by_layer.csv`, `paired_stem_deltas_by_layer.csv`, `attention_rq2_summary.json`).

---

## 1. Giao thức tính toán (khớp `docs/hien-buoi-01.md`)

- **Tập đánh giá:** Toàn bộ **5.000 ảnh validation** cho mỗi checkpoint (`device=cuda`, thống nhất đủ **30/30 lượt** sau khi gộp `seed 42` tại commit `6bd3414`: 24 lượt chính 10%/100% cho `ViT` và `ViT-Conv` trên CIFAR-10 và CIFAR-100 qua đủ 3 cặp seed `(2026,42)`, `(2027,43)`, `(2028,44)`, cộng 6 lượt tham chiếu `50% ViT vs ViT-NoPos` trên CIFAR-10).
- **Xử lý ma trận attention:** Từ ma trận `[B, 4, 65, 65]` tại từng `layer ∈ {0, 1, 2, 3}`, bỏ token `CLS` (chỉ số `0`) còn ma trận patch-to-patch `[B, 4, 64, 64]` trên lưới $8\times8$ (`patch_size=4`), sau đó chuẩn hóa lại từng hàng theo hai chế độ đường chéo độc lập:
  - **`include_diag`:** Giữ trọng số tự chú ý $A_{ii}$, chuẩn hóa trên $K = 64$ patch.
  - **`exclude_diag`:** Đặt $A_{ii} = 0$ trước khi chuẩn hóa trên $K = 63$ patch khác.
- **Ba chỉ số chính:**
  1. **Mean Attention Distance:** Khoảng cách Euclid trung bình trên lưới $8\times8$ (đơn vị: *ô lưới patch*; đổi sang pixel nhân $4$).
  2. **Attention Entropy chuẩn hóa (`H_norm`):** $H / \ln K \in [0, 1]$ ($1$ là phân bố trải đều tối đa).
  3. **Local Attention Ratio (`Local`):** Tổng trọng số nằm trong vùng lân cận bán kính Chebyshev $\le 1$ ô (cửa sổ $3\times3$ patch).
- **Đường chuẩn Attention đều (Uniform baseline giải tích):**
  - `include_diag`: Distance = **`4,1365`** patch (`16,546` px) · `H_norm` = **`1,0000`** (`4,1589` nats) · `Local` = **`0,1182`** (`484 / 4096`).
  - `exclude_diag`: Distance = **`4,2021`** patch (`16,809` px) · `H_norm` = **`1,0000`** (`4,1431` nats) · `Local` = **`0,1042`** (`420 / 4032`).

---

## 2. Kết quả qua đủ ba cặp seed (`42, 43, 44`)

Các giá trị dưới đây là trung bình ba cặp seed (`n=3`), đã đối chiếu khớp tuyệt đối với `summary_by_layer.csv` và `paired_stem_deltas_by_layer.csv`. Cột $\Delta$ bằng `ViT-Conv` trừ `ViT` gốc trên cùng cặp seed và manifest; CSV nguồn lưu đầy đủ SD mẫu (`ddof=1`) và từng seed/head riêng lẻ.

### 2.1. CIFAR-10 · `include_diag` (có đường chéo)

| Train | Layer | ViT Dist (patch) | ViT-Conv Dist | $\Delta$ Dist | ViT `H_norm` | ViT-Conv `H_norm` | $\Delta$ `H_norm` | ViT Local | ViT-Conv Local | $\Delta$ Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10%** | `0` | `3,9434` | `4,0216` | `+0,0782` | `0,8635` | `0,9005` | `+0,0370` | `0,1459` | `0,1312` | `-0,0147` |
| **10%** | `1` | `4,0885` | `4,1165` | `+0,0280` | `0,8990` | `0,9060` | `+0,0070` | `0,1179` | `0,1165` | `-0,0014` |
| **10%** | `2` | `4,0971` | `4,1251` | `+0,0280` | `0,9215` | `0,9381` | `+0,0165` | `0,1214` | `0,1174` | `-0,0040` |
| **10%** | `3` | `4,1445` | `4,0985` | `-0,0460` | `0,9270` | `0,9481` | `+0,0211` | `0,1149` | `0,1194` | `+0,0045` |
| **100%** | `0` | `3,5620` | `3,6117` | `+0,0497` | `0,8565` | `0,8565` | `+0,0000` | `0,2034` | `0,1825` | `-0,0209` |
| **100%** | `1` | `3,8359` | `4,0185` | `+0,1826` | `0,8614` | `0,8757` | `+0,0143` | `0,1444` | `0,1164` | `-0,0281` |
| **100%** | `2` | `3,9485` | `4,0900` | `+0,1415` | `0,8706` | `0,9177` | `+0,0471` | `0,1258` | `0,1132` | `-0,0125` |
| **100%** | `3` | `4,1009` | `4,0909` | `-0,0100` | `0,9438` | `0,9517` | `+0,0079` | `0,1168` | `0,1179` | `+0,0011` |

### 2.2. CIFAR-10 · `exclude_diag` (loại đường chéo)

| Train | Layer | ViT Dist (patch) | ViT-Conv Dist | $\Delta$ Dist | ViT `H_norm` | ViT-Conv `H_norm` | $\Delta$ `H_norm` | ViT Local | ViT-Conv Local | $\Delta$ Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10%** | `0` | `4,0252` | `4,0942` | `+0,0689` | `0,8627` | `0,9002` | `+0,0375` | `0,1280` | `0,1153` | `-0,0127` |
| **10%** | `1` | `4,1470` | `4,1744` | `+0,0274` | `0,8987` | `0,9057` | `+0,0070` | `0,1050` | `0,1039` | `-0,0011` |
| **10%** | `2` | `4,1623` | `4,1863` | `+0,0240` | `0,9212` | `0,9379` | `+0,0166` | `0,1072` | `0,1041` | `-0,0030` |
| **10%** | `3` | `4,2036` | `4,1607` | `-0,0429` | `0,9268` | `0,9479` | `+0,0211` | `0,1021` | `0,1059` | `+0,0038` |
| **100%** | `0` | `3,6929` | `3,7181` | `+0,0251` | `0,8559` | `0,8567` | `+0,0008` | `0,1740` | `0,1580` | `-0,0160` |
| **100%** | `1` | `3,9067` | `4,0684` | `+0,1617` | `0,8607` | `0,8754` | `+0,0147` | `0,1279` | `0,1051` | `-0,0228` |
| **100%** | `2` | `4,0047` | `4,1434` | `+0,1387` | `0,8701` | `0,9175` | `+0,0474` | `0,1127` | `0,1014` | `-0,0113` |
| **100%** | `3` | `4,1599` | `4,1510` | `-0,0089` | `0,9436` | `0,9515` | `+0,0079` | `0,1038` | `0,1047` | `+0,0009` |

### 2.3. CIFAR-100 · `include_diag` (có đường chéo)

| Train | Layer | ViT Dist (patch) | ViT-Conv Dist | $\Delta$ Dist | ViT `H_norm` | ViT-Conv `H_norm` | $\Delta$ `H_norm` | ViT Local | ViT-Conv Local | $\Delta$ Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10%** | `0` | `4,0071` | `4,0145` | `+0,0073` | `0,8693` | `0,8680` | `-0,0013` | `0,1366` | `0,1153` | `-0,0213` |
| **10%** | `1` | `4,1100` | `4,0897` | `-0,0204` | `0,8683` | `0,9262` | `+0,0580` | `0,1162` | `0,1212` | `+0,0049` |
| **10%** | `2` | `4,1237` | `4,1425` | `+0,0188` | `0,9223` | `0,9251` | `+0,0028` | `0,1168` | `0,1137` | `-0,0030` |
| **10%** | `3` | `4,1768` | `4,1602` | `-0,0165` | `0,9405` | `0,9430` | `+0,0025` | `0,1111` | `0,1106` | `-0,0006` |
| **100%** | `0` | `3,5464` | `3,8155` | **`+0,2691`** | `0,8708` | `0,8584` | `-0,0125` | `0,2046` | `0,1365` | **`-0,0681`** |
| **100%** | `1` | `3,7650` | `4,1629` | **`+0,3979`** | `0,8595` | `0,9160` | **`+0,0565`** | `0,1509` | `0,1107` | **`-0,0401`** |
| **100%** | `2` | `4,0496` | `4,1666` | `+0,1170` | `0,9020` | `0,9296` | `+0,0276` | `0,1190` | `0,1087` | `-0,0103` |
| **100%** | `3` | `4,1553` | `4,2073` | `+0,0520` | `0,9511` | `0,9552` | `+0,0041` | `0,1130` | `0,1077` | `-0,0053` |

### 2.4. CIFAR-100 · `exclude_diag` (loại đường chéo)

| Train | Layer | ViT Dist (patch) | ViT-Conv Dist | $\Delta$ Dist | ViT `H_norm` | ViT-Conv `H_norm` | $\Delta$ `H_norm` | ViT Local | ViT-Conv Local | $\Delta$ Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10%** | `0` | `4,0823` | `4,0650` | `-0,0173` | `0,8686` | `0,8678` | `-0,0007` | `0,1200` | `0,1038` | `-0,0163` |
| **10%** | `1` | `4,1665` | `4,1529` | `-0,0136` | `0,8679` | `0,9260` | `+0,0581` | `0,1038` | `0,1074` | `+0,0036` |
| **10%** | `2` | `4,1840` | `4,2000` | `+0,0161` | `0,9220` | `0,9250` | `+0,0029` | `0,1037` | `0,1013` | `-0,0024` |
| **10%** | `3` | `4,2332` | `4,2159` | `-0,0172` | `0,9404` | `0,9429` | `+0,0025` | `0,0990` | `0,0986` | `-0,0005` |
| **100%** | `0` | `3,6775` | `3,8813` | **`+0,2038`** | `0,8704` | `0,8583` | `-0,0121` | `0,1749` | `0,1215` | **`-0,0534`** |
| **100%** | `1` | `3,8340` | `4,2191` | **`+0,3851`** | `0,8586` | `0,9159` | **`+0,0573`** | `0,1348` | `0,0987` | **`-0,0361`** |
| **100%** | `2` | `4,1081` | `4,2203` | `+0,1122` | `0,9017` | `0,9295` | `+0,0278` | `0,1061` | `0,0972` | `-0,0088` |
| **100%** | `3` | `4,2127` | `4,2620` | `+0,0493` | `0,9509` | `0,9551` | `+0,0042` | `0,1006` | `0,0961` | `-0,0045` |

---

## 3. Diễn giải hành vi & Đối chiếu với bảng $\Delta$ / $I$ đủ ba seed của Hiền

1. **Dịch chuyển tầm chú ý do `ConvStem`:** Trên CIFAR-100 ở 100% dữ liệu, `ViT-Conv` có khoảng cách chú ý tăng mạnh ở `layer 0` (`+0,2691` patch khi giữ đường chéo; `+0,2038` khi loại đường chéo) và `layer 1` (`+0,3979` / `+0,3851` patch), đi kèm tỷ lệ chú ý cục bộ giảm tương ứng (`-0,0681` và `-0,0401` khi giữ đường chéo; `-0,0534` và `-0,0361` khi loại đường chéo). Hiện tượng cùng chiều cũng xuất hiện trên CIFAR-10 ở 100% dữ liệu (`layer 0–2`). Điều này nhất quán với thiết kế: do `ConvStem` đã trộn vùng lân cận $7\times7$ trước khi vào Encoder nên các tầng self-attention sớm không cần dồn trọng số học lại tính cục bộ mạnh như `ViT` gốc mà mở rộng tương tác toàn cục sớm hơn.
2. **Đối chiếu trực tiếp với hiệu accuracy $\Delta$ và tương tác $I$ (`results/extension/seed_validation/rq1_effects.csv`):**
   - Trên **CIFAR-100**, cả ba seed đều có $\Delta(10\%) > 0$ (`+2,52; +2,06; +0,90`, trung bình **`+1,83 ± 0,83`** điểm %), $\Delta(100\%) < 0$ (`-1,02; -0,42; -0,54`, trung bình **`-0,66 ± 0,32`** điểm %), cho chỉ số tương tác dương nhất quán cả ba seed **`I = +2,49 ± 1,05`** điểm %.
   - Trên **CIFAR-10**, hiệu số đổi dấu giữa các seed: $\Delta(10\%) = +0{,}56; +0{,}60; -2{,}54$ (trung bình **`-0,46 ± 1,80`** điểm %) và $I = +1{,}08; +0{,}78; -3{,}28$ (trung bình **`-0,47 ± 2,44`** điểm %). Do đó giả thuyết *"ConvStem luôn cải thiện mạnh ở mức 10%"* **chỉ được ủng hộ nhất quán trên CIFAR-100**, còn trên CIFAR-10 độ biến thiên giữa các seed lớn hơn hiệu trung bình.
   - Các chỉ số attention ở đây cung cấp **mô tả hành vi biểu diễn**, không suy diễn thành bằng chứng nhân quả duy nhất cho chênh lệch accuracy.
3. **Đối chiếu `ViT` chuẩn vs `ViT-NoPos` (CIFAR-10 50%, 3 seed, `include_diag`):** Ở `layer 0`, `ViT` có positional embedding đạt Distance `3,6871` patch và `Local = 0,1857`, còn `ViT-NoPos` tăng Distance lên `3,9010` patch và giảm `Local` xuống `0,1645`, xác nhận vai trò kéo attention tầng nông về lân cận không gian của `pos_embed`.

---

## 4. Hình minh họa đã sinh tự động từ CSV & Sơ đồ kiến trúc

Chạy `python -X utf8 -m scripts.plot_lanh_extension` để tái tạo toàn bộ 3 hình (`.png` và `.pdf`):
- **Sơ đồ đối chiếu `ViT` gốc vs `ViT-Conv`:** [`vit_vs_vit_conv_stem_diagram.png`](../results/extension/attention/vit_vs_vit_conv_stem_diagram.png)
- **Biểu đồ $\Delta(r, s)$ theo tỷ lệ dữ liệu & tương tác $I$ (từ `rq1_effects.csv` của Hiền):** [`stem_delta_vs_ratio.png`](../results/extension/attention/stem_delta_vs_ratio.png)
- **Biểu đồ 3 chỉ số Attention theo `layer 0..3` đủ 3 seed (`include_diag`):** [`attention_by_layer_3seed.png`](../results/extension/attention/attention_by_layer_3seed.png)

[Bảng từng layer và SD](../results/extension/attention/summary_by_layer.csv) · [Hiệu số ghép cặp](../results/extension/attention/paired_stem_deltas_by_layer.csv) · [Checkpoint và giao thức](../results/extension/attention/attention_rq2_summary.json).
