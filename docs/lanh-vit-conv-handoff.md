# Bàn giao Kiến trúc ViT-Conv — Lan Anh → Hiền & Minh (Nhóm 20)

**Người phụ trách:** Nguyễn Thị Lan Anh (`24022256`).  
**Nguồn ý tưởng:** Xiao et al. (2021), *Early Convolutions Help Transformers See Better* ([arXiv:2106.14881](https://arxiv.org/abs/2106.14881)), điều chỉnh cho ảnh $32\times32$ trên CIFAR-10 và CIFAR-100 để bảo toàn lưới token và giữ độ chênh tham số $\le 3\%$ so với `ViT` gốc.

---

## 1. Tên Factory, Mã nguồn và Tệp YAML Cấu hình

| Hạng mục | Đường dẫn / Giá trị chuẩn |
|---|---|
| **Mã nguồn mô hình** | `src/models/vit_conv.py` (tái sử dụng nguyên `TransformerBlock` / `MultiHeadSelfAttention` từ `src/models/vit.py`) |
| **Tên Factory (YAML)** | **`src.models.vit_conv:build_model`** |
| **Tên kiến trúc tự tách (`architecture`)** | **`vit_conv`** (tương thích trực tiếp với `scripts/rq1_effects.py` và `src/visualize.py`) |
| **YAML 10 lớp (CIFAR-10, 100 epoch)** | `configs/extension/vit_conv_cifar10.yaml` |
| **YAML 100 lớp (CIFAR-100, 100 epoch)** | `configs/extension/vit_conv_cifar100.yaml` |
| **YAML Smoke 100 lớp cho seed 44 của Hiền** | `configs/extension/vit_conv_cifar100_smoke_seed44.yaml` (`seed=44`, `split_seed=2028`, `epochs=1`) |
| **Kiểm thử tự động** | `tests/test_vit_conv.py` |

**Lưu ý khi đổi seed/tỷ lệ từ YAML mẫu:**
- Chỉ đổi `seed`, `data.split_seed` (`42/2026`, `43/2027`, `44/2028`), `data.ratio` (`'0.10'`, `'0.50'`, `'1.00'`) và giữ nguyên toàn bộ `model.kwargs` cùng recipe AdamW (`lr: 0.0003`, `weight_decay: 0.05`, `batch_size: 128`, `epochs: 100`).
- Với CIFAR-100 giữ `data.dataset: cifar100`, `data.splits_dir: results/splits/cifar100`, `model.kwargs.num_classes: 100`.
- Lệnh smoke test nhanh cho seed 44 của Hiền:
  ```powershell
  python -X utf8 -m src.train --config configs/extension/vit_conv_cifar100_smoke_seed44.yaml --device cpu --run-dir runs/extension/smoke_vit_conv_seed44
  python -X utf8 -m src.evaluate --config configs/extension/vit_conv_cifar100_smoke_seed44.yaml --checkpoint runs/extension/smoke_vit_conv_seed44/best.pt --split val --device cpu --out-csv tmp/smoke_vit_conv_seed44.csv --predictions tmp/smoke_vit_conv_seed44.json
  ```

---

## 2. Bảng Chi tiết Từng Tầng của `ConvStem` (`32×32 → 8×8`, `D=96`)

Thay duy nhất lớp `PatchEmbedding` (`Conv2d(3, 96, k=4, s=4)`) của `ViT` bằng chuỗi 3 tầng tích chập $3\times3$ (`Conv-BN-GELU`) kết thúc bằng lớp chiếu tuyến tính $1\times1$ (`stem_channels: [16, 16, 32]`):

| Tầng | Phép toán | Kernel | Stride | Padding | Kênh vào → ra | Norm / Activation | Kích thước Tensor ra | Tham số học được |
|---|---|---:|---:|---:|---:|---|---:|---:|
| 1 | `Conv2d` (bias=False) | $3\times3$ | 2 | 1 | $3 \rightarrow 16$ | `BatchNorm2d(16)` + `GELU` | `[B, 16, 16, 16]` | `464` |
| 2 | `Conv2d` (bias=False) | $3\times3$ | 1 | 1 | $16 \rightarrow 16$ | `BatchNorm2d(16)` + `GELU` | `[B, 16, 16, 16]` | `2.336` |
| 3 | `Conv2d` (bias=False) | $3\times3$ | 2 | 1 | $16 \rightarrow 32$ | `BatchNorm2d(32)` + `GELU` | `[B, 32, 8, 8]` | `4.672` |
| 4 | `Conv2d` (bias=True) | $1\times1$ | 1 | 0 | $32 \rightarrow 96$ | Không *(chiếu tuyến tính)* | `[B, 96, 8, 8]` | `3.168` |
| Trải phẳng | `flatten(2).transpose(1, 2)` | — | — | — | — | — | `[B, 64, 96]` | `0` |
| **Tổng Stem** | **Receptive field $7\times7$ chồng lấp** | — | **tổng $4$** | — | $3 \rightarrow 96$ | — | **`[B, 64, 96]`** | **`10.640`** |

*(Ghi chú: Tổng tham số `ConvStem` là `10.640`, tăng `+5.936` so với `4.704` của `PatchEmbedding`. Các tầng `BatchNorm2d` có 128 buffer `running_mean/running_var` không tính vào tham số học được và được lưu nguyên vẹn trong `state_dict` khi checkpoint/resume.)*

---

## 3. Bảng Đối chiếu Số Token & Tham số: `ViT` gốc vs `ViT-Conv` (10 và 100 lớp)

| Dataset / Số lớp | Kiến trúc | Factory | Lưới không gian | Tổng Token (`CLS` + Patch) | Stem / PatchEmbed | Encoder + CLS + PE | Head + Final LN | Tổng Tham số học được | Chênh lệch vs `ViT` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **CIFAR-10 (10 lớp)** | `ViT` gốc | `src.models.vit:build_model` | $8\times8$ | **65** (`1 + 64`) | `4.704` | `268.416` | `1.162` | **274.282** | `0,00%` |
| **CIFAR-10 (10 lớp)** | **`ViT-Conv`** | `src.models.vit_conv:build_model` | $8\times8$ | **65** (`1 + 64`) | `10.640` | `268.416` | `1.162` | **280.218** | **`+5.936` (`+2,16%`)** |
| **CIFAR-10 (10 lớp)** | `ViT-Conv` (NoPos)* | `use_pos_embed: false` | $8\times8$ | **65** (`1 + 64`) | `10.640` | `262.176` | `1.162` | **273.978** | `-0,11%` vs ViT |
| **CIFAR-100 (100 lớp)** | `ViT` gốc | `src.models.vit:build_model` | $8\times8$ | **65** (`1 + 64`) | `4.704` | `268.416` | `9.892` | **283.012** | `0,00%` |
| **CIFAR-100 (100 lớp)** | **`ViT-Conv`** | `src.models.vit_conv:build_model` | $8\times8$ | **65** (`1 + 64`) | `10.640` | `268.416` | `9.892` | **288.948** | **`+5.936` (`+2,10%`)** |
| **CIFAR-100 (100 lớp)** | `ResNet` *(tham chiếu)* | `src.models.resnet:build_model` | — | — | `464` | `271.360` | `6.500` | **278.324** | `-1,66%` vs ViT |

*(\*Hỗ trợ sẵn `use_pos_embed: false` cho nhánh tùy chọn Mốc D `ViT-Conv-NoPos`, giảm đúng $65\times96=6.240$ tham số.)*

---

## 4. Cách Lấy Ma trận Attention theo `layer` và `head`

`ViTConv` giữ **100% tương thích ngược** với `VisionTransformer.get_attention_weights()` (dùng trực tiếp cho `src/visualize.py`) và bổ sung thêm hàm tiện ích `get_attention_map(layer, head)`:

```python
import torch

model.eval()
with torch.inference_mode():
    logits = model(images)  # images: [B, 3, 32, 32] -> logits: [B, 10] hoặc [B, 100]

# Cách 1: API chuẩn dùng chung với ViT gốc và src/visualize.py
attns = model.get_attention_weights()  # list gồm 4 tensor, mỗi tensor [B, 4, 65, 65]
# attns[layer] với layer in {0, 1, 2, 3}; trục head in {0, 1, 2, 3}
# Mỗi hàng theo dim=-1 đã qua softmax (tổng = 1.0) và detach() khỏi autograd.

# Cách 2: API truy xuất trực tiếp theo layer và head
all_attn = model.get_attention_map()                   # [4, B, 4, 65, 65] (toàn bộ layer & head)
layer_2  = model.get_attention_map(layer=2)            # [B, 4, 65, 65]    (tất cả head ở block 2)
l3_h1    = model.get_attention_map(layer=3, head=1)    # [B, 65, 65]       (block 3, head 1)

# Trích CLS -> 64 patch (lưới 8x8) tại tầng cuối, trung bình 4 head:
cls_to_patch = model.get_attention_map(layer=-1)[:, :, 0, 1:].mean(dim=1).reshape(-1, 8, 8)

# Trích Patch-to-Patch (bỏ CLS ở chỉ số 0) và chuẩn hóa lại theo hàng cho RQ2:
p2p = model.get_attention_map(layer=0, head=0)[:, 1:, 1:]          # [B, 64, 64]
p2p_norm = p2p / p2p.sum(dim=-1, keepdim=True).clamp_min(1e-12)    # tổng mỗi hàng = 1.0
```
