# Bàn giao Phân tích Attention theo Layer (RQ2) — Lan Anh → Hiền

**Người phụ trách:** Nguyễn Thị Lan Anh (`24022256`).  
**Script tái lập:** `scripts/attention_rq2.py` · **Kiểm thử đơn vị:** `tests/test_attention_rq2.py`.  
**Dữ liệu xuất:** `results/extension/attention/` (`per_run_layer_metrics.csv`, `per_run_head_metrics.csv`, `summary_by_layer.csv`, `paired_stem_deltas_by_layer.csv`, `attention_rq2_summary.json`).

---

## 1. Giao thức tính toán (khớp `docs/hien-buoi-01.md`)

- **Tập đánh giá:** Toàn bộ **5.000 ảnh validation** cho mỗi checkpoint (`device=cuda`, `NVIDIA GeForce RTX 3050 Laptop GPU`).
- **Xử lý ma trận attention:** Từ ma trận `[B, 4, 65, 65]` tại từng `layer ∈ {0, 1, 2, 3}`, bỏ token `CLS` (chỉ số `0`) còn ma trận patch-to-patch `[B, 4, 64, 64]` trên lưới $8\times8$ (`patch_size=4`), sau đó chuẩn hóa lại từng hàng theo hai chế độ đường chéo độc lập:
  - **`include_diag`:** Giữ trọng số tự chú ý $A_{ii}$, chuẩn hóa trên $K = 64$ patch.
  - **`exclude_diag`:** Đặt $A_{ii} = 0$ trước khi chuẩn hóa trên $K = 63$ patch khác.
- **Ba chỉ số chính:**
  1. **Mean Attention Distance:** Khoảng cách Euclid trung bình trên lưới $8\times8$ (đơn vị: *ô lưới patch*; đổi sang pixel nhân $4$).
  2. **Attention Entropy chuẩn hóa (`H_norm`):** $H / \ln K \in [0, 1]$ ($1$ là phân bố trải đều tối đa).
  3. **Local Attention Ratio (`Local`):** Tổng trọng số nằm trong vùng lân cận bán kính Chebyshev $\le 1$ ô (cửa sổ $3\times3$ patch).
- **Đường chuẩn Attention đều (Uniform baseline giải tích):**
  - `include_diag`: Distance = **`4,1712`** patch (`16,685` px) · `H_norm` = **`1,0000`** (`4,1589` nats) · `Local` = **`0,1182`** (`484 / 4096`).
  - `exclude_diag`: Distance = **`4,2374`** patch (`16,950` px) · `H_norm` = **`1,0000`** (`4,1431` nats) · `Local` = **`0,1042`** (`420 / 4032`).
- **Phạm vi seed đã chạy hiện tại:** Đủ cặp ghép **`seed 43` và `seed 44`** cho cả `ViT` và `ViT-Conv` ở 10% & 100% trên cả CIFAR-10 và CIFAR-100 (cộng thêm `ViT` CIFAR-10 `seed 42` và 6 lượt tham chiếu `50% ViT vs ViT-NoPos` đủ 3 seed). **Còn thiếu 6 lượt `seed 42`** (`cifar10_vit_conv_{10,100}_seed42` và `cifar100_{vit,vit_conv}_{10,100}_seed42`) — sẽ chạy lại `scripts.attention_rq2` ngay khi hoàn tất huấn luyện 12 lượt seed 42 để cập nhật đủ 3 seed.

---

## 2. Bảng theo Layer (`0..3`) — Chế độ `include_diag` (có đường chéo)

### 2.1. CIFAR-10 (10% và 100%, ghép cặp trên seed `43, 44` cho cột $\Delta$)

| Tỷ lệ | Layer | ViT Dist (patch) | ViT-Conv Dist | $\Delta$ Dist | ViT `H_norm` | ViT-Conv `H_norm` | $\Delta$ `H_norm` | ViT Local | ViT-Conv Local | $\Delta$ Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10%** | `0` | `3,943` | `4,034` | `+0,096` | `0,864` | `0,902` | `+0,046` | `0,146` | `0,130` | `-0,015` |
| **10%** | `1` | `4,088` | `4,128` | `+0,026` | `0,899` | `0,909` | `+0,002` | `0,118` | `0,115` | `-0,003` |
| **10%** | `2` | `4,097` | `4,135` | `+0,036` | `0,922` | `0,936` | `+0,016` | `0,121` | `0,116` | `-0,005` |
| **10%** | `3` | `4,144` | `4,072` | `-0,067` | `0,927` | `0,941` | `+0,017` | `0,115` | `0,121` | `+0,007` |
| **100%** | `0` | `3,562` | `3,597` | `+0,074` | `0,857` | `0,856` | `+0,001` | `0,203` | `0,191` | `-0,018` |
| **100%** | `1` | `3,836` | `3,969` | `+0,112` | `0,861` | `0,864` | `+0,008` | `0,144` | `0,119` | `-0,028` |
| **100%** | `2` | `3,949` | `4,087` | `+0,178` | `0,871` | `0,924` | `+0,044` | `0,126` | `0,117` | `-0,013` |
| **100%** | `3` | `4,101` | `4,025` | `-0,052` | `0,944` | `0,951` | `+0,014` | `0,117` | `0,122` | `+0,006` |

### 2.2. CIFAR-100 (10% và 100%, đủ cặp ghép seed `43, 44`)

| Tỷ lệ | Layer | ViT Dist (patch) | ViT-Conv Dist | $\Delta$ Dist | ViT `H_norm` | ViT-Conv `H_norm` | $\Delta$ `H_norm` | ViT Local | ViT-Conv Local | $\Delta$ Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10%** | `0` | `3,978` | `3,996` | `+0,018` | `0,877` | `0,869` | `-0,008` | `0,140` | `0,117` | `-0,022` |
| **10%** | `1` | `4,081` | `4,084` | `+0,003` | `0,863` | `0,921` | `+0,058` | `0,121` | `0,120` | `-0,001` |
| **10%** | `2` | `4,107` | `4,147` | `+0,040` | `0,920` | `0,925` | `+0,005` | `0,120` | `0,115` | `-0,005` |
| **10%** | `3` | `4,189` | `4,162` | `-0,027` | `0,941` | `0,944` | `+0,003` | `0,111` | `0,111` | `+0,000` |
| **100%** | `0` | `3,551` | `3,836` | **`+0,285`** | `0,867` | `0,864` | `-0,003` | `0,207` | `0,133` | **`-0,074`** |
| **100%** | `1` | `3,804` | `4,184` | **`+0,380`** | `0,854` | `0,912` | **`+0,058`** | `0,145` | `0,107` | **`-0,039`** |
| **100%** | `2` | `4,086` | `4,197` | `+0,111` | `0,906` | `0,938` | `+0,033` | `0,118` | `0,108` | `-0,010` |
| **100%** | `3` | `4,151` | `4,217` | `+0,065` | `0,954` | `0,953` | `-0,000` | `0,113` | `0,107` | `-0,005` |

---

## 3. Ảnh hưởng khi loại đường chéo (`exclude_diag`) & Đối chiếu `ViT-NoPos` (50%)

- **Tác động của đường chéo tự chú ý ($A_{ii}$):** Khi chuyển sang `exclude_diag`, khoảng cách chú ý tăng thêm khoảng `0,06–0,13` patch ở `layer 0` và `Local` giảm `1,5–3,0` điểm %, nhưng **xu hướng so sánh giữa `ViT-Conv` và `ViT` giữ nguyên hoàn toàn** (ví dụ CIFAR-100 100% `exclude_diag`: $\Delta$ Dist = `+0,214 / +0,366` patch và $\Delta$ Local = `-0,058 / -0,035` tại `layer 0` và `layer 1`; xem đủ số liệu tại `results/extension/attention/paired_stem_deltas_by_layer.csv`).
- **Đối chiếu `ViT` chuẩn vs `ViT-NoPos` (CIFAR-10, 50%, 3 seed `42/43/44`, `include_diag`):**
  - Tại `layer 0`: `ViT` có Distance = `3,687` patch (`Local = 0,186`), trong khi bỏ PE (`ViT-NoPos`) tăng Distance lên `3,901` patch và giảm `Local` xuống `0,164` — khẳng định `pos_embed` là yếu tố trực tiếp kéo attention tầng nông về lân cận không gian.
- **Nhận xét hành vi sơ bộ cho RQ2:** Khi tăng dữ liệu từ 10% lên 100%, `ViT` gốc phải tự học tính cục bộ rất mạnh ở `layer 0–1` (`Local` tăng từ `~0,14` lên `~0,205`). Ngược lại, ở `ViT-Conv`, do `ConvStem` đã trộn thông tin lân cận $7\times7$ trước khi tạo token nên các tầng Encoder sớm (`layer 0–2`) **giảm chú ý cục bộ và mở rộng tầm chú ý toàn cục sớm hơn** (đặc biệt rõ trên CIFAR-100 100% với $\Delta$ Local = `-7,35` điểm % ở `layer 0` và `-3,88` điểm % ở `layer 1`).
