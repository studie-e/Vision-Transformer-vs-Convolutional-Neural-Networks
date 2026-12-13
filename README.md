# So sánh Vision Transformer và CNN khi thay đổi lượng dữ liệu huấn luyện

**Đề tài 3 · Bài tập lớn môn Học sâu · Nhóm 20**

Python · PyTorch · torchvision · TensorBoard · Git LFS

Trên CIFAR-10, ResNet đạt độ chính xác test cao hơn ViT ở cả ba mức dữ liệu. Khi tăng tập huấn luyện từ 4.500 lên 45.000 ảnh, khoảng cách trung bình thu hẹp từ **23,12 xuống 16,74 điểm phần trăm**. Nhóm dùng kết quả này để khảo sát hai câu hỏi tiếp theo. Thêm tích chập vào đầu ViT có giúp khi ít ảnh? Tăng số bước huấn luyện trên tập nhỏ bù được bao nhiêu phần chênh lệch?

[Báo cáo ACL (PDF)](reports/Nhom20_DeTai03.pdf) · [Mã nguồn báo cáo cho Overleaf](reports/Nhom20_DeTai03_Overleaf.zip) · [Slide tuần 4](slides/week4.pdf)

## 📖 Mục lục

1. [Tóm tắt](#tom-tat)
2. [Dữ liệu](#du-lieu)
3. [Mô hình và kiến trúc](#mo-hinh)
4. [Đánh giá](#danh-gia)
5. [Triển khai và demo](#demo)
6. [Giới hạn và hướng phát triển](#gioi-han)
7. [Tác động và ứng dụng](#ung-dung)
8. [Tác giả và giấy phép](#tac-gia)

<a id="tom-tat"></a>

## 📖 1. Tóm tắt

Theo đề bài, nhóm tự cài một ViT nhỏ bằng PyTorch và so sánh với ResNet có số tham số gần bằng nhau. Hai mô hình phân loại cùng các ảnh RGB 32 × 32, huấn luyện từ đầu trên 10%, 50% và 100% dữ liệu CIFAR-10. Đầu ra cho mỗi ảnh gồm nhãn dự đoán và xác suất từng lớp. Với ViT, nhóm còn trích xuất bản đồ attention để xem các token chú ý đến đâu.

Phần mở rộng thử bỏ positional embedding, đánh giá Swin và thay lớp chiếu patch bằng convolutional stem (ViT-Conv). Nhóm bổ sung CIFAR-100 để khảo sát phân loại chi tiết hơn, ghép dự đoán theo từng ảnh để phân tích lỗi, và chạy thêm đối chứng giữ cố định số bước cập nhật.

```text
configs/       Cấu hình huấn luyện và các biến thể thí nghiệm
src/           Dữ liệu, mô hình, huấn luyện, đánh giá và suy luận
scripts/       Tái lập bảng kết quả, kiểm tra checkpoint và phân tích
tests/         Kiểm thử dữ liệu, mô hình và vòng huấn luyện
runs/          Checkpoint và log theo từng lượt chạy
results/       Manifest chia tập, bảng số liệu, dự đoán và hình
docs/          Giao thức và tài liệu bàn giao của nhóm
reports/       Báo cáo ACL, nguồn LaTeX và gói Overleaf
slides/        Tài liệu thuyết trình
```

<a id="du-lieu"></a>

## 📂 2. Dữ liệu

CIFAR-10 có 10 lớp. CIFAR-100 có 100 lớp chi tiết thuộc 20 nhóm, cho phép phân biệt lỗi nhầm trong cùng nhóm với lỗi nhầm sang nhóm khác. Mỗi bộ có 50.000 ảnh huấn luyện gốc và 10.000 ảnh test chính thức. [Nguồn dữ liệu CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html)

- **Chia tập.** Với mỗi seed chia dữ liệu, nhóm tách phân tầng 5.000 ảnh làm validation. Từ 45.000 ảnh còn lại, nhóm lấy ba tập con lồng nhau gồm 4.500, 22.500 và 45.000 ảnh.
- **Ghép cặp.** Các kiến trúc dùng chung chỉ số ảnh ở mỗi cặp seed chia tập/huấn luyện: (2026, 42), (2027, 43), (2028, 44).
- **Tiền xử lý.** Khi huấn luyện, ảnh được crop ngẫu nhiên có padding, lật ngang ngẫu nhiên và chuẩn hóa theo bộ dữ liệu. Khi đánh giá trên ảnh gốc, chỉ chuyển sang tensor và chuẩn hóa.

<a id="mo-hinh"></a>

## 🏗️ 3. Mô hình và kiến trúc

| Mô hình | Thiết kế cho ảnh nhỏ | Tham số trên CIFAR-10 |
|---|---|---:|
| ResNet | Ba stage tích chập 16/32/64 kênh, mỗi stage có ba residual block | 272.474 |
| ViT | Patch 4 × 4, tạo 64 token ảnh và một token CLS. Encoder có bốn tầng, bốn head, chiều ẩn 96 | 274.282 |
| ViT-Conv | Thay phép chiếu patch bằng ba lớp tích chập 3 × 3 và một lớp 1 × 1, giữ lưới token và encoder của ViT | 280.218 |

Hai baseline chênh khoảng 0,66% tham số. Cả hai dùng cross-entropy, batch 128, lịch learning rate cosine và 100 epoch. ResNet dùng SGD với learning rate 0,05 và momentum 0,9. ViT và ViT-Conv dùng AdamW với learning rate 0,0003 và weight decay 0,05. Nhóm chọn checkpoint có top-1 validation cao nhất, giữ epoch sớm hơn khi hòa điểm. [Mã mô hình](src/models/) · [Cấu hình baseline](configs/week2/README.md) · [Cấu hình mở rộng](configs/extension/)

<a id="danh-gia"></a>

## ✅ 4. Đánh giá

**Thí nghiệm theo đề gốc.** Bảng dưới là top-1 accuracy (%) trên 10.000 ảnh **test CIFAR-10**, trình bày trung bình ± độ lệch chuẩn mẫu qua ba cặp seed. [Bảng nguồn gồm cả validation và test](results/minh_week4/baseline_table.tex)

| Dữ liệu train | Số ảnh | ResNet | ViT |
|---|---:|---:|---:|
| 10% | 4.500 | 74,56 ± 0,46 | 51,44 ± 0,25 |
| 50% | 22.500 | 87,68 ± 0,04 | 67,07 ± 0,10 |
| 100% | 45.000 | 91,72 ± 0,05 | 74,97 ± 0,58 |

![Độ chính xác validation của ResNet và ViT theo lượng dữ liệu CIFAR-10](results/hien_week4/validation_scaling.png)

**Thí nghiệm mở rộng.**

| Câu hỏi | Kết quả quan sát |
|---|---|
| RQ1 · Thêm tích chập vào ViT giúp ở mức dữ liệu nào? | Trên **test CIFAR-100**, hiệu số ViT-Conv trừ ViT là **+1,72 / +0,79 / −0,09 điểm phần trăm** ở 10/50/100%. Trên validation CIFAR-10, hiệu ứng ở 10% đổi dấu giữa các seed. |
| RQ2 · Những lỗi nào thay đổi? | Ở CIFAR-100 10%, ViT-Conv giảm lần lượt 207, 103 và 65 lỗi nhầm sang nhóm lớp khác trên validation. Attention tầng đầu lại giảm tỷ trọng chú ý cục bộ so với ViT. |
| RQ3 · Độ bền và chi phí thay đổi thế nào? | Khi dịch ảnh 4 pixel, ViT-Conv mất nhiều accuracy hơn ViT trong cả 12 cặp so sánh. Trên CIFAR-100, thời gian suy luận trung bình cho batch 128 tăng từ 2,059 lên 2,253 ms trong cùng phép đo GPU. |
| RQ4 · Huấn luyện lâu hơn bù được bao nhiêu khi ít ảnh? | Khi tăng tập 10% từ 3.600 lên 17.600 bước, khoảng cách **validation CIFAR-10** so với baseline 50% thu hẹp **31,09% với ResNet** và **18,08% với ViT**. |

[Registry 54 lượt baseline và mở rộng](results/extension/registry/extension_registry.csv) · [Kết quả test](results/extension/test/) · [Attention](results/extension/attention/) · [Đối chứng số bước](results/extension/fixed_updates/rq4_comparison.csv)

<a id="demo"></a>

## 🚀 5. Triển khai và demo

Nhóm đã chạy dự án trên Windows với Python 3.13.7 và PyTorch 2.11.0+cu128. Demo một ảnh chạy được trên CPU. Các lệnh dưới đây dùng PowerShell tại thư mục gốc của repo.

**Cài môi trường và lấy checkpoint**

```powershell
git lfs install
git clone https://github.com/studie-e/Vision-Transformer-vs-Convolutional-Neural-Networks.git
cd Vision-Transformer-vs-Convolutional-Neural-Networks
git lfs pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

**Chạy demo ngay với ảnh có sẵn.** Lệnh nạp ResNet đã huấn luyện và ghi nhãn cùng xác suất 10 lớp vào JSON. Có thể đổi đối số `--image` để thử ảnh khác. [Ảnh mẫu](results/minh_week4/demo_input.png) · [Đầu ra đã lưu](results/minh_week4/demo_resnet.json)

```powershell
python -m src.predict --image results/minh_week4/demo_input.png --checkpoint runs/week2/resnet_d100_s42/best.pt --device cpu --out tmp/demo_prediction.json
```

**Huấn luyện lại một baseline.** Ví dụ sau chuẩn bị CIFAR-10, kiểm tra nhãn và manifest rồi chạy ViT ở mức 10%. Dùng thư mục run mới để giữ các checkpoint đã công bố.

```powershell
python -X utf8 -m src.data --dataset cifar10 --generate --download
python -X utf8 -m src.data --dataset cifar10 --verify --verify-labels
python -m src.train --config configs/week2/vit_10.yaml --run-dir runs/readme_vit10
```

**Kiểm tra và tái lập.** Lệnh thứ hai đối chiếu bằng chứng của giai đoạn baseline và các đối chứng tuần 4. Lệnh cuối sinh bảng LaTeX từ số liệu đã lưu. [Quy trình chi tiết](docs/minh-week4.md)

```powershell
python -m pytest -q
python -X utf8 -m scripts.reproduce_week4 --strict
python -X utf8 -m scripts.week4_tables
```

<a id="gioi-han"></a>

## 🔍 6. Giới hạn và hướng phát triển

Ba cặp seed thay đổi đồng thời cách chia tập và khởi tạo trọng số. ResNet và ViT dùng optimizer riêng. Vì vậy, chênh lệch quan sát được phản ánh cả kiến trúc và công thức huấn luyện. Đối chứng số bước được thực hiện trên validation CIFAR-10 sau khi nhóm đã xem kết quả test của giai đoạn trước, với phạm vi hai baseline ResNet và ViT.

Hai thí nghiệm tiếp theo có thể tách các ảnh hưởng này rõ hơn: thay đổi độc lập seed chia tập và seed khởi tạo để đo từng nguồn biến thiên, rồi thay từng thành phần của convolutional stem để xác định phần nào tạo ra mức cải thiện ở chế độ ít ảnh.

<a id="ung-dung"></a>

## 🎯 7. Tác động và ứng dụng

- **Chọn baseline cho ảnh nhỏ.** Với 4.500 ảnh CIFAR-10 và ngân sách của nhóm, ResNet đạt 74,56% test accuracy. Đây là mốc tham chiếu cụ thể trước khi thử kiến trúc phức tạp hơn.
- **Lập ngân sách thí nghiệm.** Đối chứng số bước giúp ước lượng phần cải thiện có thể đạt bằng cách huấn luyện lâu hơn trên số ảnh hiện có.
- **Giảng dạy và kiểm tra mô hình.** Demo trả về xác suất từng lớp. Manifest, dự đoán từng ảnh và attention map cho phép người đọc lần từ một nhận xét trong báo cáo về các ảnh và checkpoint liên quan. [Phân tích theo seed](results/extension/seed_validation/)

<a id="tac-gia"></a>

## 👥 8. Tác giả và giấy phép

| Thành viên | MSSV | Phần phụ trách |
|---|---|---|
| Nguyễn Thị Lan Anh | 24022256 | ViT, ablation positional embedding, ViT-Conv và attention |
| Nguyễn Nhật Minh | 24022406 | ResNet, Swin, trainer, registry, chi phí tính toán, đối chứng số bước và demo |
| Nguyễn Thị Hiền | 24022321 | Dữ liệu, giao thức đánh giá, thống kê ghép cặp, phân tích lỗi, độ bền khi dịch ảnh, test và tổng hợp báo cáo |

**Giấy phép:** kho hiện chưa công bố giấy phép riêng cho mã nguồn của nhóm.
