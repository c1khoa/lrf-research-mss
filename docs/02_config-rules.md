# 02 · Nguyên tắc tham số và config

> Áp dụng cho mọi code trong `src/`, `script/` và `tests/`. Cập nhật: 08/12/2026

## Nguyên tắc

1. **Mọi tham số nằm trong `configs/*.yaml`.** Không có hằng số nào nằm trong file `.py`: không đặt biến kiểu `SPEED_PAD = 64` hay `EPS = 1e-8` đầu file, không viết số thẳng trong code (`round(x / 100) * 100`), không dùng giá trị mặc định trong chữ ký hàm (`def f(rolloff=0.99)`, `def forward(x, ts=1.0)`). Quy tắc này áp dụng cả cho **epsilon chống chia cho 0** và **hằng số của công thức chuẩn** (ví dụ ERB: 21.4, 0.00437, 24.7, 9.265), kèm comment ghi nguồn.
2. **Chỉ có một chỗ load config: `src/utils/config.py`.**
   - `load_config(name, override)` đọc yaml và gộp sâu (deep merge) phần ghi đè.
   - `need(cfg, "a.b.c")` lấy một giá trị bắt buộc.
   - Không module nào được tự mở file yaml.
3. **Không có giá trị mặc định ẩn trong code.** Thiếu key trong yaml thì `need()` báo `KeyError` kèm tên key đầy đủ, ví dụ `config key 'augment.speed.pad' is missing`. Không âm thầm dùng một con số nằm trong code.
4. **Ghi đè cho từng run bằng dict, được gộp sâu với yaml.** Ví dụ `RemixDataset(augment={"speed": {"p": 0.3}})` chỉ đổi `speed.p`, còn `speed.range`, `snap_hz`, `pad` vẫn lấy từ yaml. Tham số `None` trong hàm nghĩa là "lấy theo config", không phải một giá trị mặc định riêng.
5. **Mỗi tham số trong yaml có một comment** giải thích nó là gì, đơn vị gì, và lấy từ đâu (ví dụ "torchaudio default", "Demucs").
6. **Mỗi run phải lưu lại toàn bộ config đã dùng** (sau khi gộp phần ghi đè) cạnh checkpoint và log, để tái lập được kết quả.

## Ngoại lệ được phép

| Được viết thẳng trong code | Lý do |
|---|---|
| Hằng số toán học và hằng số cấu trúc: `0`, `1`, `-1`, `2` trong `(w, 1 - w)`, `x.mean(1)`, chỉ số trục | Không phải tham số chỉnh được |
| Giá trị trung tính, không làm gì cả: `multiple=1` (không làm tròn), `targets=None` (dùng `loader.default_targets`) | Không đổi kết quả, chỉ là "tắt" |
| Quy tắc đặt tên trong `splits.safe_name()` | Là logic định dạng tên file, không phải siêu tham số. Đổi quy tắc đồng nghĩa với đổi tên toàn bộ dataset |
| Số dùng riêng trong test (vị trí cắt, ngưỡng sai số) | Là dữ liệu của test |

## File config hiện có

| File | Nội dung |
|---|---|
| `configs/musdb.yaml` | `dataset` (stem, nhóm), `splits`, `loader` (sample rate, độ dài đoạn, length, seed, worker, resample), `augment` |
| `configs/train.yaml` | `run` (thư mục, thiết bị, seed), `dataloader`, `train` (số bước, batch, clip), `optim`, `loss`, `eval` (validation khi train, hình mỗi epoch), `figures` (hình theo bài: kích thước, đoạn 10 s, τ), `mlflow` (DagsHub), `log` |
| `configs/eval.yaml` | `evaluate` (split test, BSSEval, examples, hình, report), `pretrained` (umxhq, htdemucs), `report` (gộp seed, kiểm định, bảng, hình) |
| `configs/<model>.yaml` | mục `model`, với `name` trùng `src/models/<name>.py` |

Một run ghép `musdb.yaml` + `train.yaml` + `<model>.yaml` bằng `load_run_config()`, rồi áp `--set key=value`. Key trong `--set` phải có sẵn trong config, gõ sai tên key sẽ báo lỗi chứ không âm thầm thêm key mới. Config đã ghép được lưu ở `runs/<name>/config.yaml`.

## Kiểm tra

`tests/test_dataset.py::test_params_come_from_config` kiểm tra ba điều:
- Các giá trị được lấy đúng từ yaml.
- Ghi đè một phần được gộp sâu.
- Xóa một key thì báo lỗi đúng tên key.

Trước khi commit, có thể soát nhanh các số còn nằm trong code:
```bash
grep -rnE "^[A-Z_]{2,} *= *[0-9]|=[0-9.]+[,)]|[^a-zA-Z_0-9.]1e-[0-9]" src
```
