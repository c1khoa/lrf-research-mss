# 03 · Train và đánh giá

> Code: `src/train.py`, `src/evaluate.py`, `src/training/`, `src/evaluation/`, `src/models/__init__.py`
> Config: `configs/train.yaml`, `configs/eval.yaml` · Test: `tests/test_train.py` · Cập nhật: 08/12/2026

## Lệnh

Chạy từ thư mục `project/`:

```bash
# train
python src/train.py --model lrf       --name lrf_liquid_s0             # A4, LRF liquid
python src/train.py --model lrf_fixed --name lrf_fixed_s0              # A3, LRF fixed
python src/train.py --model lrf_fixed --name lrf_fixed_s1 --seed 1
python src/train.py --name lrf_liquid_s0 --resume                    # chạy tiếp từ runs/<name>/last.pt

# chạy thử vài phút
python src/train.py --model lrf --name smoke --set train.steps=20 --set train.epoch_steps=10 --set eval.limit=2

# đánh giá trên tập test
python src/evaluate.py --models run:lrf_liquid_s0,run:lrf_fixed_s0
python src/evaluate.py --models mixture,umxhq,htdemucs               # cần nhóm poetry `baselines`
```

- **Config của một run** = `musdb.yaml` + `train.yaml` + `<model>.yaml`, sau đó áp từng `--set key=value`. Key phải có sẵn, gõ sai tên sẽ báo lỗi. Nguyên tắc xem ở `docs/02`.
- `--seed N` là cách viết tắt của `--set run.seed=N`. Seed này dùng cho cả torch/numpy/random lẫn `RemixDataset`.
- Không ghi đè run cũ: nếu `runs/<name>/` đã có dữ liệu mà không có `--resume` thì script dừng lại.

## Thư mục của một run: `runs/<name>/`

| File | Nội dung |
|---|---|
| `config.yaml` | Toàn bộ config đã ghép. `--resume` và `evaluate.py` đọc lại file này |
| `log.txt` | Mọi dòng đã in ra màn hình |
| `train.csv` | Mỗi `log.every` bước: trung bình `loss`, `wave`, `stft`, `grad`, `lr`, `skipped`, `s_per_step` |
| `valid.csv` | Mỗi epoch: SDR từng target, SDR `mixture`, có phải best không, thời gian validation |
| `last.pt` | Model, optimizer (Adam), step, epoch, best, trạng thái RNG |
| `best.pt` | Như `last.pt`, ở epoch có SDR của `eval.select` cao nhất |
| `nonfinite_<k>.pt` | Các batch đầu tiên có gradient không hữu hạn (đã bỏ qua), tối đa `train.nonfinite_dumps` |

## Màn hình khi train

```
── run lrf_liquid_s0 ─────────────────────────────────────────────────────────────
  model      : lrf · 45,824 params · hop 128 · delay 64 samples
  device     : cuda
  data       : 86 train / 14 valid tracks · targets ['vocals', 'drums', 'bass', 'other']
  excerpt    : 16000 samples (1.00 s) · batch 8
  augment    : remix, gain[0.25, 1.25]
  schedule   : 20,000 steps = 20 epochs × 1000 · lr 0.001 → 0.0001 (cosine)
  validation : every epoch · 10 s chunks · best by vocals
  seed       : 0
  output     : .../runs/lrf_liquid_s0
────────────────────────────────────────────────────────────────────────────────
epoch  1/20 100%|████████████████████████| 1000/1000 [18:20<00:00, 1.10s/step] │ loss 0.6194 │ wave 0.0324 │ stft 0.5870 │ grad 0.50 │ lr 9.98e-04
epoch  1/20 · step 1,000/20,000 · 1.10 s/step · elapsed 18m45s · ETA 5h56m
  train │ loss 0.6399 │ wave 0.0328 │ stft 0.6071 │ grad 0.51 │ skipped 0
  valid │ vocals   1.20 dB │ drums   2.10 dB │ bass   0.80 dB │ other   0.50 dB │ mixture  25.04 dB │ 25 s  ★ best vocals
```
Các số trong khung trên chỉ là ví dụ minh họa. Phần postfix của thanh tiến trình là trung bình trên cửa sổ `log.every` bước gần nhất. Dòng `train` là trung bình cả epoch.

**Đọc các chỉ số**
- `wave`, `stft`: hai thành phần của loss (`loss = wave_l1·wave + stft_l1·stft`).
- `grad`: norm gradient trước khi clip. Nếu nó tăng vọt hoặc `skipped` > 0 thì xem lại `nonfinite_*.pt`.
- `mixture`: SDR giữa tổng các ước lượng và mixture đầu vào. Số cao nghĩa là các output vẫn cộng lại đúng bằng mixture. Với LRF, đây là chất lượng tái tạo của filterbank.

## Công thức train (`configs/train.yaml`)

| Mục | Giá trị | Ghi chú |
|---|---|---|
| Số bước | 20 000 = 20 epoch × 1000 bước | Mỗi epoch là một lần validation và lưu checkpoint |
| Batch, đoạn | 8 × 1 s | Độ dài đoạn làm tròn theo `hop` của model |
| Optimizer | Adam, lr 1e-3, cosine giảm dần xuống 0.1× | lr tính lại ở mỗi bước, nên resume không lệch lịch |
| Loss | L1 dạng sóng + Σ L1 biên độ STFT (256/512/1024, hop n/4) | Giống `train.py` cũ |
| Bù độ trễ | Target được dịch đi `model.delay` mẫu | |
| Grad clip | 5.0. Gradient không hữu hạn thì bỏ batch | |
| Validation | Mean SDR trên 14 bài valid, cắt đoạn 10 s, chọn best theo vocals | Chỉ là cách làm nhanh. Số cuối cùng phải lấy từ `evaluate.py` |

**Resume chính xác:** `last.pt` lưu cả trạng thái Adam và RNG. Dữ liệu của mỗi epoch được xác định bởi `(seed, epoch, idx)`. Vì vậy run bị ngắt rồi `--resume` cho ra **đúng cùng trọng số** với run chạy một mạch; điều này đã được kiểm tra trong `test_train_resume_is_exact_and_evaluate_runs`. Code cũ có lỗi khởi động lại Adam khi resume, giờ đã sửa.

## Đánh giá cuối (`src/evaluate.py`, `configs/eval.yaml`)

- Đọc `TrackDataset(split="test")`, nên mọi model nhận cùng một mixture mono 16 kHz.
- `run:<name>` dựng lại model từ `runs/<name>/config.yaml` rồi nạp `best.pt` (`evaluate.checkpoint`). Mỗi bài chạy **một lượt có trạng thái trên toàn bài**, không cắt đoạn.
- `mixture` là mốc dưới (trả về chính mixture cho mọi target). `umxhq` và `htdemucs` là model pretrained, input được resample lên tần số gốc của chúng (stereo) rồi resample về lại. Hai model này cho ra 4 stem, rồi được gộp theo `dataset.groups` nếu target là nhóm (ví dụ accompaniment).
- Metric: cSDR, SIR, SAR (BSSEval v4, cửa sổ 1 s, median theo cửa sổ rồi median theo bài) và uSDR (SDR toàn cục, trung bình theo bài). Kèm số tham số và RTF.
- Kết quả: `results/<tag>/<model>.csv` (từng bài, từng nguồn), `summary.csv` và một bảng in ra màn hình.

## Các model hiện có

| `--model` | Config | Model | Tham số (4 nguồn) |
|---|---|---|---|
| `lrf` | `configs/lrf.yaml` | **A4 LRF liquid**: CfC chỉnh cả mask lẫn τ | 45,824 |
| `lrf_fixed` | `configs/lrf_fixed.yaml` (`inherit: lrf`, `liquid: false`) | **A3 LRF fixed**: τ giữ ở giá trị khởi tạo vật lý | 45,824 |

- Code ở `src/models/lrf.py`, test ở `tests/test_lrf.py`. Test kiểm tra: streaming khớp offline, tính causal, ổn định khi τ biến động mạnh, các nguồn cộng lại bằng output của filterbank, đệ quy theo khối khớp vòng lặp từng mẫu, filterbank tái tạo được tín hiệu lúc khởi tạo, smooth và ifeat. Ngoài ra **output khớp từng mẫu với `proposal/Newpaper/lrf/model.py` cũ** khi dùng cùng trọng số, cho cả A3 lẫn A4.
- Với 2 nguồn (`--set dataloader.targets=[vocals,accompaniment]`), model có 37,504 tham số, đúng bằng các run cũ. Chênh lệch +8,320 ở bản 4 nguồn nằm hết ở lớp mask (`nh × S × K`).
- A5 (LRF + IF) là `--set model.ifeat=true`. Có thể tạo thêm `configs/lrf_if.yaml` với `inherit: lrf` khi bắt đầu chạy P2.
- Chạy thử trên Mac (CPU, i7-9750H): khoảng 3–5 s/bước, validation khoảng 50–75 s mỗi bài (đoạn 10 s). Trên GTX 1650, code cũ chạy khoảng 0.9–2 s/bước.

## Thêm một model

1. Tạo `configs/<name>.yaml` với mục `model:` (có `name: <name>`) chứa **mọi** siêu tham số của model.
2. Tạo `src/models/<name>.py` theo khuôn sau:
   ```python
   from models import register
   from utils.config import need

   @register("<name>")
   class MyModel(nn.Module):
       @classmethod
       def from_config(cls, cfg):              # đọc tham số bằng need(cfg, "model.xxx")
           ...
       def forward(self, x):                   # x (B, T) -> y (B, S, T), hoặc (y, state)
           ...
   # bắt buộc có thuộc tính int: self.hop (độ dài input phải là bội số), self.delay (độ trễ, số mẫu)
   ```
3. `python src/train.py --model <name> --name <name>_s0`. Trainer, validation và evaluate dùng lại nguyên, không cần sửa.
