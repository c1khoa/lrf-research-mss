# 03 · Train và đánh giá

> Code: `src/train.py`, `src/evaluate.py`, `src/report.py`, `src/training/`, `src/evaluation/`, `src/utils/tracking.py`, `src/models/__init__.py`
> Config: `configs/train.yaml`, `configs/eval.yaml` · Test: `tests/test_train.py`, `tests/test_report.py` · Cập nhật: 09/12/2026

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

# gộp nhiều lần eval thành một report
python src/report.py results/main results/baselines --out results/paper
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
| `figures/epoch_<k>/<track>/` | Hình và audio của 2 bài valid (`eval.figures.tracks`) ở epoch k (mục "Hình theo bài" bên dưới) |
| `figures/final_best/<track>/` | Khi train xong: hình và audio của **mọi** bài valid, vẽ bằng `best.pt` (`eval.figures.final`) |
| `mlflow_run_id` | Id của run MLflow tương ứng; `--resume` log tiếp vào run này |

## Màn hình khi train

```
── run lrf_liquid_s0 ─────────────────────────────────────────────────────────────
  model      : lrf · 45,824 params · hop 128 · delay 64 samples
  device     : cuda
  data       : 86 train / 14 valid tracks · targets ['vocals', 'drums', 'bass', 'other']
  excerpt    : 96000 samples (6.00 s) · batch 8
  augment    : remix, gain[0.25, 1.25]
  schedule   : 20,000 steps = 20 epochs × 1000 · lr 0.001 → 0.0001 (cosine)
  validation : every epoch · 10 s chunks · best by vocals
  figures    : every 1 epoch(s) · 2 tracks · at the end all 14 tracks with best.pt
  seed       : 0
  output     : .../runs/lrf_liquid_s0
  mlflow     : lrf-mss · run 3f2a… · https://dagshub.com/c1khoa/LRF-Research-MSS.mlflow
────────────────────────────────────────────────────────────────────────────────
epoch  1/20 100%|████████████████████████| 1000/1000 [18:20<00:00, 1.10s/step] │ loss 0.6194 │ wave 0.0324 │ stft 0.5870 │ grad 0.50 │ lr 9.98e-04
epoch  1/20 · step 1,000/20,000 · 1.10 s/step · elapsed 18m45s · ETA 5h56m
  train │ loss 0.6399 │ wave 0.0328 │ stft 0.6071 │ grad 0.51 │ skipped 0
  valid │ vocals   1.20 dB │ drums   2.10 dB │ bass   0.80 dB │ other   0.50 dB │ mixture  25.04 dB │ 25 s  ★ best vocals
  figs  │ 14 tracks → .../runs/lrf_liquid_s0/figures/epoch_001 │ 600 s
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
| Batch, đoạn | 8 × 6 s (48 s audio mỗi bước, khoảng 267 giờ cho 20k bước) | Độ dài đoạn làm tròn theo `hop` của model. Bộ nhớ GPU khoảng 0,19 GB cho mỗi giây audio của một bước (8 × 6 s ≈ 9 GB; T4 chứa tối đa khoảng 60 s). Các run cũ: 8 × 1 s |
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
- Metric: cSDR, SIR, SAR (BSSEval v4, cửa sổ 1 s, median theo cửa sổ rồi median theo bài) và uSDR (SDR toàn cục, trung bình theo bài).
- Không ghi chồng: nếu `results/<tag>/` đã có dữ liệu thì script dừng (csv sẽ bị nối thêm dòng). Chọn `--tag` khác.
- **Nên đánh giá mọi seed và mọi model trong một lệnh** để report gộp seed và chạy kiểm định cùng lúc:
  ```bash
  python src/evaluate.py --tag main --models run:lrf_liquid_s0,run:lrf_liquid_s1,run:lrf_liquid_s2,run:lrf_fixed_s0,run:lrf_fixed_s1,run:lrf_fixed_s2,mixture
  python src/report.py results/main results/baselines --out results/paper    # gộp nhiều lần eval
  ```

### Output trong `results/<tag>/`

| File | Nội dung |
|---|---|
| `<model>.csv` | Từng bài × từng nguồn: cSDR, SIR, SAR, uSDR |
| `summary.csv` | Từng model × từng nguồn, gộp qua bài (cũng in ra màn hình) |
| `models.csv` | Từng model: params, causal, latency (hop + delay, ms), MMAC/s, state KB, RTF, thiết bị |
| `tracks/<model>/<track>/` | Model `run:` (`evaluate.figures.tracks`, mặc định mọi bài): overview + các đoạn 10 s (hình + audio), xem mục dưới |
| `examples/<track>/` | Đoạn `evaluate.examples` (mặc định 60–70 s của 2 bài): `mixture.wav`, `reference/*.wav`, `<model>/*.wav` (trang demo), `<model>/trace_*.npz` (LRF: τ theo thời gian) |
| `report/` | Do `src/report.py` tạo (`evaluate.report: true`), xem dưới |

### Hình theo bài (`src/evaluation/figures.py`, cấu hình ở `figures` trong `configs/train.yaml`)

Ước lượng và τ lấy từ **một lượt chạy stateful trên toàn bài** (`separate(..., trace=True)`), rồi được tách thành các file nhỏ:

```
<track>/
├── overview.png          cả bài: STFT mixture · heatmap τ change · dải τ theo nhóm band + năng lượng stem;
│                         khung = các đoạn chi tiết
└── <a>-<b>s/             mỗi đoạn figures.segments.seconds (10 s)
    ├── stft.png          mixture + mỗi stem: ground truth (trái) | inference (phải), STFT
    ├── wave.png          cùng bố cục, waveform
    ├── tau.png           (đọc chính) STFT mixture, dưới là dải τ theo nhóm band + dải năng lượng từng stem
    ├── tau_map.png       heatmap: τ / τ0 và τ change theo thời gian
    └── audio/            mixture.wav, ref_<stem>.wav, est_<stem>.wav
```

- **Kích thước:** mọi panel rộng hết ảnh (`figures.width`, 16 inch) và có tỉ lệ ngang : dọc = `figures.panel_aspect` (mặc định 2:1; 4:3 là `1.333`), ảnh cao dần theo số panel. Trong `tau.png`, khối dải (τ + 4 stem) cao bằng một panel. Cỡ chữ `figures.font_size`.
- **Số dB trên tiêu đề inference** là điểm của **cả bài**, không phải riêng đoạn 10 s: khi validation là SDR toàn cục (như `valid.csv`), khi evaluate là cSDR (BSSEval, như `<model>.csv`).
- **Các đoạn:** `segments.starts` (cố định, mặc định 60 s, giống nhau mọi epoch để so sánh) cộng `segments.auto` đoạn (mặc định 1) nơi τ thay đổi nhiều nhất, không chồng lên nhau. Đoạn tự chọn chỉ dùng để khám phá; hình cho paper nên dùng đoạn cố định.
- **Các panel τ:**

| Panel | Công thức | Cho biết |
|---|---|---|
| `relative to the init` (`tau_map.png`) | log2(τ / τ0) | model đã dịch τ khỏi gammatone bao nhiêu (thường cố định theo thời gian) |
| `change over time` (`tau_map.png`, `overview.png`) | log2(τ / median của band trên cả bài) | **phần liquid**: τ đổi theo nội dung. Thang màu theo phân vị `trace_percentile`, vì block đầu luôn chạy ở τ0 |
| dải dưới STFT (`tau.png`, `overview.png`) | `change over time` gộp theo nhóm band (`figures.tau.band_groups_hz`, mặc định < 300 Hz, 300 Hz–2 kHz, > 2 kHz), làm mượt `smooth_ms`; dưới nó mỗi stem thật một dải năng lượng RMS | τ phản ứng với nguồn nào. Không lấy trung bình cả 64 band vì các band thường đổi ngược chiều nhau và triệt tiêu |

- **Validation, mỗi epoch:** mỗi `eval.figures.every` epoch, cho các bài trong `eval.figures.tracks` (mặc định 2 bài: `ANiMAL-Rockshow`, `Actions-One_Minute_Smile`; `null` = mọi bài valid trong `eval.limit`), mỗi bài 2 đoạn 10 s, lưu ở `runs/<name>/figures/epoch_<k>/<track>/`. Tên bài không có trong tập valid sẽ được báo một dòng ở đầu log và bỏ qua. Mỗi bài tốn thêm một lượt stateful (CPU Mac: bài 200 s khoảng 35 s chạy và 7 s vẽ). Tắt: `--set eval.figures.every=0`.
- **Validation, khi train xong** (`eval.figures.final: true`): nạp `best.pt` (đúng model mà `evaluate.py` sẽ dùng) rồi vẽ **mọi** bài valid vào `runs/<name>/figures/final_best/<track>/`. Tiêu đề ghi `best.pt (epoch k · step n)`. Màn hình in thêm dòng `figs │ final, best.pt of epoch k │ 14 tracks → ...` ngay trước `done`. Tắt: `--set eval.figures.final=false`.
- **Evaluate:** chỉ model `run:`, lưu ở `results/<tag>/tracks/<model>/<track>/`. Không tốn thêm lượt chạy (dùng chung lượt tính metric).
- Model không có trace vẫn có `overview.png` (chỉ STFT) `stft.png` và `wave.png`, không có `tau.png`, `tau_map.png`.

### `report/` (`src/report.py`, mục `report` trong `configs/eval.yaml`)

- **Gộp seed:** `run:<nhóm>_s<k>` (`report.seed_regex`) là một model. Mỗi seed được gộp qua bài (median với cSDR/SIR/SAR, mean với uSDR), rồi lấy **mean ± std qua seed**. `avg` = trung bình 4 nguồn.
- `table_<metric>.csv`, `tables.md` (mọi metric), `tables.tex` (metric chính, booktabs, ô tốt nhất in đậm): mỗi dòng một model, có cột params / causal / latency / MMAC/s / state / RTF.
- `wilcoxon.csv`: `report.reference` (mặc định nhóm `run:` đầu tiên) so với từng model khác, theo từng nguồn và avg. Wilcoxon signed-rank ghép cặp theo bài (giá trị đã trung bình qua seed), hiệu chỉnh Holm trên toàn bộ phép kiểm, kèm median chênh lệch và số bài thắng.
- Hình: `box_cSDR` (phân bố theo bài), `pareto` (cSDR avg so với params và MMAC/s, trục log), `curves` (train loss và valid SDR theo step, đọc `runs/<name>/*.csv`), `example_<track>` (spectrogram mixture / reference / mỗi model một seed), `trace_<track>_<model>_tau_ms` (τ theo thời gian dưới spectrogram mixture, và độ lệch so với median của từng band).

### Độ phức tạp (`src/evaluation/complexity.py`)

- **MMAC/s** lấy từ `model.macs_per_second()` (tuỳ chọn trong hợp đồng model). Với LRF đây là **đếm giải tích dạng streaming từng mẫu** (như khi chạy trên MCU): nhân phức = 4 MAC, thực × phức = 2, Linear = in × out; không tính phép cộng đơn, bias, và các hàm phi tuyến (exp, log, tanh, softmax, và exp/cos/sin khi đổi τ thành hệ số cực). Cấu hình mặc định: A4 ≈ 37.4, A3 ≈ 36.9 MMAC/s.
- **state KB**: tổng byte của state mà `forward` trả về (batch 1), tức bộ nhớ trạng thái của **bản cài đặt tham chiếu**. Với LRF 67.5 KB, phần lớn là delay line tổng hợp `S × K × delay` float32 (64 KB). Bản MCU có thể nhỏ hơn.
- Model pretrained (umxhq, htdemucs) là offline: latency / MMAC/s / state ghi `n/a`. Số liệu của các paper khác điền tay nếu cần.

## MLflow / DagsHub (`src/utils/tracking.py`, mục `mlflow` trong `configs/train.yaml`)

Mọi thứ vẫn ghi ra đĩa như trên; MLflow là bản sao để xem trên web. Lỗi mạng chỉ in một dòng cảnh báo, không dừng train.

- **Kết nối:** `mlflow.tracking_uri: https://dagshub.com/c1khoa/LRF-Research-MSS.mlflow` (đuôi `.mlflow`). Token không để trong config. Lấy token ở DagsHub → Settings → Tokens, lưu vào Kaggle Secrets tên `DAGSHUB_TOKEN`, rồi chạy đầu notebook:
  ```python
  import os
  from kaggle_secrets import UserSecretsClient
  os.environ["MLFLOW_TRACKING_USERNAME"] = "c1khoa"          # hoặc tài khoản collaborator của repo
  os.environ["MLFLOW_TRACKING_PASSWORD"] = UserSecretsClient().get_secret("DAGSHUB_TOKEN")
  ```
  Ở máy local thì `export` hai biến đó trong shell.
- **Tự tắt, train vẫn chạy và lưu đủ ra đĩa:**

| Tình huống | Kiểm tra lúc | Dòng in ra |
|---|---|---|
| Chưa cài gói mlflow | khởi tạo | `mlflow: package not installed ...` |
| Thiếu `MLFLOW_TRACKING_USERNAME` hoặc `MLFLOW_TRACKING_PASSWORD` (`mlflow.require_credentials: true`) | khởi tạo, **không gọi mạng** | `mlflow: MLFLOW_TRACKING_PASSWORD not set, tracking off ...` |
| Sai user/token hoặc không có quyền trên repo (401/403) | bắt đầu run | `mlflow: credentials rejected ...` |
| Không kết nối được server | bắt đầu run | `mlflow: server not reachable ...` |
| Mạng rớt giữa chừng | mỗi lần gửi | một dòng cảnh báo, lần sau thử lại |

  Header in `mlflow : off` khi đã tắt.
- **Gói:** `mlflow-skinny` (chỉ client) nằm trong dependencies chính. Muốn xem UI ở local thì cài thêm `mlflow` đầy đủ.
- **Chạy offline:** `--set mlflow.enabled=false`, hoặc `--set mlflow.tracking_uri=mlruns` để ghi ra thư mục `mlruns/` ở local (code tự bật `MLFLOW_ALLOW_FILE_STORE`, vì MLflow 3 mặc định từ chối kho dạng thư mục).
- **Trên Kaggle:** các cell đầy đủ ở `docs/04_kaggle-colab-local.md`.
- **Kiểm tra kết nối:** chạy lệnh "chạy thử vài phút" ở đầu file. Dòng `mlflow` trong header phải có run id, và run `smoke` xuất hiện ở tab Experiments của repo DagsHub.
- **Experiment:** một experiment chung `lrf-mss`; lọc theo tag `kind` (`train` / `report`), `model`, `seed`, `run`.

| Lúc | `train.py` đẩy lên |
|---|---|
| Bắt đầu | params = toàn bộ config đã làm phẳng (`train.steps`, `model.liquid`...), tags |
| Mỗi `log.every` step | `train/loss`, `train/wave`, `train/stft`, `train/grad`, `train/lr`, `train/s_per_step` |
| Mỗi epoch | `valid/<stem>`, `valid/mixture`, `valid/best_<select>`; `config.yaml`, `log.txt`, `train.csv`, `valid.csv`; `checkpoints/last.pt`, và `checkpoints/best.pt` khi tốt hơn (`mlflow.checkpoints`) |
| Mỗi lần vẽ hình | `figures/epoch_<k>/`: chỉ các file có đuôi trong `mlflow.upload_ext`, nên không có audio |
| Khi train xong | `figures/final_best/` (mọi bài valid, `best.pt`), `log.txt` cuối cùng |

- **Resume:** run id được lưu ở `runs/<name>/mlflow_run_id`; `--resume` log tiếp vào đúng run cũ.
- **`evaluate.py`:** mỗi model một run riêng: `report/<tag>` (1 model) hoặc `report/<tag>/<model>` (nhiều model), tag `kind=report`, `model`. Metrics là `eval_<split>/<metric>/<stem>` và `eval_<split>/<metric>/avg` lấy từ `summary.csv` (ví dụ `eval_valid/cSDR/vocals`). Tên model **không** nằm trong key, nên ở chế độ Chart mỗi key là một chart so sánh mọi model. Artifacts (ở run của model đầu tiên) là các file của `results/<tag>/` (csv, `report/`, png), không có audio.

## Các model hiện có

| `--model` | Config | Model | Tham số (4 nguồn) | Độ trễ | MMAC/s |
|---|---|---|---|---|---|
| `stft_erb_gru` | `configs/stft_erb_gru.yaml` | **A1 STFT-ERB+GRU**: STFT sqrt-Hann 192/96, 64 dải ERB, GRU 64, gain nội suy về bin, giữ pha mixture | 41,600 | 12 ms | 9.73 |
| `stft_erb_gru_w256` | `configs/stft_erb_gru_w256.yaml` (`inherit: stft_erb_gru`) | A1 biến thể: cửa sổ 256 / hop 128 (cùng tốc độ điều khiển với LRF) | 41,600 | 16 ms | 8.16 |
| `gammatone_gru` | `configs/gammatone_gru.yaml` (`inherit: lrf_fixed`, `ctrl: gru`) | **A2 Gammatone+GRU**: A3 với `nn.GRUCell` thay CfC | 45,888 (41,728 dùng thật) | 12 ms | 36.86 |
| `lrf_fixed` | `configs/lrf_fixed.yaml` (`inherit: lrf`, `liquid: false`) | **A3 LRF fixed**: τ giữ ở giá trị khởi tạo vật lý | 45,824 (41,664 dùng thật) | 12 ms | 36.86 |
| `lrf` | `configs/lrf.yaml` | **A4 LRF liquid**: CfC chỉnh cả mask lẫn τ | 45,824 | 12 ms | 37.38 |
| `lrf_if` | `configs/lrf_if.yaml` (`inherit: lrf`, `ifeat: true`) | **A5 LRF liquid + IF** | 49,920 | 12 ms | 41.99 |
| `convtasnet_tiny` | `configs/convtasnet_tiny.yaml` | **A6 Conv-TasNet-tiny causal**: N 64, L 16, B 32, H 40, P 3, X 4, R 2, cLN, mask softmax | 46,833 | 1 ms | 94.59 |
| `lrf_static` | `configs/lrf_static.yaml` (`inherit: lrf_fixed`, `learn_tau0: true`) | **AB1** τ học được nhưng tĩnh theo thời gian | 45,888 | 12 ms | 36.86 |

- "Dùng thật": khi `liquid: false`, head `dtau` (4,160 tham số) vẫn tồn tại nhưng không nhận gradient. A1 và A2 có cùng bộ điều khiển (GRU 64 + head mask), nên Q1 chỉ khác phần front end.
- A6 có receptive field 496 mẫu (31 ms): đây là đặc điểm của Conv-TasNet ở ngân sách này, cần ghi rõ trong bài. Code tự viết (không dùng Asteroid) để streaming có state như LRF; cLN giữ tổng tích lũy trong state.
- Mọi ablation của `docs/00` mục 5 chạy bằng `--set model.<key>=...` trên `lrf` (`order`, `K`, `hop`, `delay`, `tau_range`, `nh`, `ctrl`), riêng AB1 dùng `--model lrf_static`. Lệnh copy sẵn ở `docs/05`.
- Test cho các model mới ở `tests/test_group_a.py`: streaming khớp offline, causal, gradient hữu hạn trên im lặng, số MAC và state, A1 cộng các nguồn ra đúng input trễ `delay` mẫu, A1 và A2 dùng cùng bộ điều khiển, τ của `lrf_static` học được nhưng không đổi theo thời gian.
- LRF (A2–A5, AB1): code ở `src/models/lrf.py`, test ở `tests/test_lrf.py`. Test kiểm tra: streaming khớp offline, tính causal, ổn định khi τ biến động mạnh, các nguồn cộng lại bằng output của filterbank, đệ quy theo khối khớp vòng lặp từng mẫu, filterbank tái tạo được tín hiệu lúc khởi tạo, smooth và ifeat. Ngoài ra **output khớp từng mẫu với `proposal/Newpaper/lrf/model.py` cũ** khi dùng cùng trọng số, cho cả A3 lẫn A4.
- Với 2 nguồn (`--set dataloader.targets=[vocals,accompaniment]`), model có 37,504 tham số, đúng bằng các run cũ. Chênh lệch +8,320 ở bản 4 nguồn nằm hết ở lớp mask (`nh × S × K`).
- A5 (LRF + IF) là `--model lrf_if`, tương đương `--model lrf --set model.ifeat=true`.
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
   Tuỳ chọn (xem `src/models/__init__.py`):
   - `macs_per_second()`: số MAC mỗi giây, để điền cột MMAC/s và hình pareto.
   - `forward(x, state=None, trace=True)` trả `(y, state, {name: {"values": (B, F, K), "freqs", "frame_rate", "base"}})`: đại lượng nội bộ theo thời gian (LRF: `tau_ms`), dùng để vẽ `tau.png`, `tau_map.png` và trace trong report. Không có thì hình chỉ có STFT và waveform.
3. `python src/train.py --model <name> --name <name>_s0`. Trainer, validation và evaluate dùng lại nguyên, không cần sửa.
