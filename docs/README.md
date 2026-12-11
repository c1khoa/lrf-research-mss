# Tài liệu dự án LRF

| File | Nội dung |
|---|---|
| [`00_baseline-configs.md`](00_baseline-configs.md) | Kế hoạch thực nghiệm: các model so sánh, protocol chung (dữ liệu, augmentation, đánh giá), ablation, lịch train, kết quả hiện có |
| [`01_data-pipeline.md`](01_data-pipeline.md) | Luồng dữ liệu: split, đọc và resample 16 kHz ngay khi load, `RemixDataset` / `TrackDataset`, augmentation, ví dụ vòng train, test |
| [`02_config-rules.md`](02_config-rules.md) | Nguyên tắc tham số: mọi tham số nằm trong `configs/*.yaml`, chỉ load qua `src/utils/config.py`, không có giá trị mặc định trong code |
| [`03_training.md`](03_training.md) | Train và đánh giá: lệnh, thư mục run, màn hình train, công thức train, resume, `evaluate.py`, hình theo bài (STFT, waveform, τ), `report/` (bảng, Wilcoxon, hình), độ phức tạp, MLflow / DagsHub, cách thêm model |
| [`04_kaggle-colab-local.md`](04_kaggle-colab-local.md) | Chạy trên Kaggle, Colab và local bằng một lệnh `script/run.sh` (tự cài, lấy dữ liệu, tự resume từ DagsHub), tùy chọn, ví dụ ablation, quy tắc đặt tên; phần làm bằng tay và đánh giá |
| [`05_train-plan.md`](05_train-plan.md) | Kế hoạch train cho 2 người trên Kaggle: danh sách run (model + seed), ai chạy run nào, trạng thái, lệnh copy sẵn, quy tắc |

Tài liệu về dataset (nguồn gốc, license, cấu trúc thư mục, errata, trích dẫn): [`../data/musdb18hq/README.md`](Journal/project/data/musdb18hq/README.md).

Kiểm tra nhanh sau khi sửa code dữ liệu: `python -m pytest tests -q`.
