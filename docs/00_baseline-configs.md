# Kế hoạch thực nghiệm LRF: model, cấu hình, lịch train

> Cập nhật: 11/12/2026 (nhóm A và ablation đã có code). Nguồn: proposal `LRF_proposal (3).pdf` và code model cũ ở `proposal/Newpaper/lrf/`. Phần dữ liệu đã chuyển sang `project/src/data/` (`docs/01`). Mọi tham số tuân theo `docs/02` (chỉ nằm trong `configs/*.yaml`).
> Các thông số mang nhãn ⚠️ được lấy từ trí nhớ, chưa đối chiếu với repo gốc. Cần kiểm tra trước khi chạy.

---

## 0. Mục tiêu và luận điểm cần chứng minh

**Model đề xuất là LRF (Liquid Resonator Filterbank):** 64 bộ lọc gammatone bậc 4 chạy hồi quy trên từng mẫu. Một mạng CfC chạy mỗi 8 ms để (a) dự đoán mặt nạ cho từng dải và (b) chỉnh hằng số thời gian τ của các bộ lọc theo nội dung. Model causal, độ trễ khoảng 12 ms, khoảng 40k tham số.

**Câu hỏi chính:** ở ngân sách nhỏ và causal, dãy bộ lọc có τ thích nghi theo nội dung có tách nguồn tốt hơn dãy bộ lọc cố định không?

Chuỗi so sánh: hai model đứng cạnh nhau chỉ khác **một** thành phần.

```
STFT-ERB+GRU ──(đổi STFT → gammatone)──► Gammatone+GRU ──(đổi GRU → CfC)──► LRF fixed ──(bật chỉnh τ)──► LRF liquid ⭐
   Q1: gammatone có hơn STFT?            Q2: CfC có hơn GRU?             Q3: τ thích nghi có giúp? (luận điểm chính)
```

Ngoài ra còn hai so sánh:
- **Conv-TasNet-tiny**: so LRF với một dãy bộ lọc *học được nhưng cố định* (Q4).
- **Model lớn**: chỉ làm mốc tham chiếu, không phải đối thủ.

---

## 1. Protocol chung (bắt buộc cho mọi model train lại)

### 1.1 Dữ liệu
| Mục | Giá trị |
|---|---|
| Dataset | MUSDB18-HQ |
| Split | Split chính thức của gói `musdb`: **86 train / 14 valid / 50 test**. 14 bài valid đã được tách sẵn ra `data/musdb18hq/val/`. Không dùng 84/16 theo thư mục. |
| Kênh | Mono, lấy trung bình hai kênh trái/phải |
| Tần số lấy mẫu | **16 kHz** (`torchaudio.functional.resample`) |
| Nguồn | **4 nguồn: `vocals`, `drums`, `bass`, `other`** (mặc định từ 08/12/2026; trước đó là 2 nguồn vocals / accompaniment). Bản 2 nguồn vẫn chạy được với `--set dataloader.targets=[vocals,accompaniment]`. Mixture = tổng các nguồn, tính lại khi load (MUSDB18-HQ có mixture gốc bằng tổng stem, sai lệch khoảng −70 dB) |
| Định dạng | Không lưu dữ liệu trung gian. Mọi model đọc wav gốc qua `src/data/dataset.py`, chuyển mono và 16 kHz ngay khi load (`docs/01`). |

### 1.2 Augmentation khi train
Bảng chính dùng đúng cấu hình mặc định ở mục `augment` của `configs/musdb.yaml`:
- **Random remix**: mỗi stem trong 4 stem (vocals, drums, bass, other) lấy từ một bài và một vị trí ngẫu nhiên riêng.
- **Random gain** 0.25–1.25 cho từng stem.
- Không dùng downmix ngẫu nhiên (bản mono của đảo kênh), đảo dấu, đổi tốc độ hay tắt stem. Các augmentation này đã có trong `src/data/augment.py` nhưng để p = 0, chỉ bật cho ablation hoặc khi chạy lại công thức gốc của model khác (nhóm B).
- Mỗi run ghi `RemixDataset(...).aug.describe()` vào log.

### 1.3 Đánh giá
- Script: `eval_compare.py` (cần chuyển sang đọc `TrackDataset`). Mọi model nhận cùng một mixture 16k mono.
- Chạy **streaming có trạng thái trên toàn bài**, không reset state theo từng đoạn.
- Metric:
  - **cSDR / SIR / SAR**: BSSEval v4, cửa sổ 1 s, median theo cửa sổ rồi median theo bài (kiểu SiSEC18).
  - **uSDR**: SDR toàn cục, trung bình theo bài (kiểu MDX21).
- Chi phí: số tham số, MAC/giây (ước lượng lý thuyết), độ trễ thuật toán (ms), RTF.
- Thống kê:
  - **≥ 3 seed** mỗi cấu hình, báo mean ± std.
  - So sánh theo cặp từng bài bằng **Wilcoxon signed-rank**, ngưỡng p < 0.05.
  - Áp dụng cho các cặp Q1–Q4 ở mục 0.

### 1.4 Robustness, test chéo (chỉ eval, không train)
| Tập | Mục đích | Xử lý |
|---|---|---|
| **MoisesDB** (~240 bài) | Test chéo dataset | Downmix mono, 16 kHz, các stem khác vocals / drums / bass (guitar, piano, …) gộp vào `other` |
| **MUSDB18-XL** | Mixture bị master và nén mạnh như nhạc thương mại | Như trên, nhưng **mixture phải đọc từ file**, không tính bằng tổng stem: sau khi master thì mixture không còn bằng tổng các stem. `TrackDataset` hiện tính mixture bằng tổng, nên cần thêm tùy chọn đọc `mixture.wav` |

Cả hai tập đều chưa có loader. Cần thêm vào `src/data/` (đường dẫn và cấu hình đặt trong yaml riêng), xem mục 6.

---

## 2. Nhóm A: cùng ngân sách (~40k tham số, causal). Đây là BẢNG CHÍNH

**Công thức train giống hệt nhau** cho mọi model trong nhóm (theo `train.py` cũ). Khi chuyển trainer sang `project/src`, các giá trị dưới đây đặt trong `configs/train.yaml`:

| Tham số | Giá trị |
|---|---|
| Số bước | **20 000**. Đây là số các run hiện có đã dùng (`train_tab.ps1`), trong khi default của `train.py` là 30 000. Cần chốt một con số; xem mục 6. |
| Batch | 8 |
| Độ dài đoạn | 6.0 s (96 000 mẫu), `loader.seg`, batch 8 (`train.batch_size`). Với LRF làm tròn theo hop (`multiple=128`). Các run cũ dùng 1 s × 8 |
| Dữ liệu | `RemixDataset(split="train")`, 4 nguồn `[vocals, drums, bass, other]`, augmentation theo mục 1.2 |
| Optimizer | Adam, lr 1e-3, cosine decay xuống 0.1× |
| Grad clip | 5.0. Batch có gradient không hữu hạn thì bỏ qua. |
| Loss | L1 dạng sóng + Σ L1 biên độ STFT, n_fft ∈ {256, 512, 1024}, hop = n/4 |
| Bù độ trễ | Target được dịch đi `delay` mẫu |
| Chọn checkpoint | Vocals SDR tốt nhất trên tập valid (14 bài), eval mỗi 1000 bước |
| Seed | 3 seed (0, 1, 2), truyền vào cả `RemixDataset(seed=...)` lẫn `torch`/`numpy` của trainer |

### A1. STFT-ERB+GRU, kiểu RNNoise ✅ `--model stft_erb_gru`
| Mục | Giá trị |
|---|---|
| Phân tích | STFT, cửa sổ sqrt-Hann **192 mẫu (12 ms), hop 96 (6 ms)**, cho độ trễ khoảng 12 ms bằng LRF |
| Biến thể phụ | Cửa sổ 256 (16 ms) / hop 128 (8 ms): cùng tốc độ điều khiển với LRF. `--model stft_erb_gru_w256` |
| Đặc trưng | 64 dải ERB tam giác, 40 Hz–7.6 kHz (giống LRF), lấy log năng lượng |
| Mạng | GRU 1 lớp, hidden 64 |
| Đầu ra | Linear 64 → S×64 (S = 4 nguồn), softmax theo nguồn, nên tổng các nguồn bằng mixture |
| Tổng hợp | Nội suy gain từ dải ERB về bin STFT, giữ pha của mixture, iSTFT bằng overlap-add |
| Tham số | **41,600** (4 nguồn, hidden 64). Giữ hidden 64 = đúng bộ điều khiển của A2 (A2 dùng thật 41,728), nên Q1 chỉ khác front end. Dải thấp hẹp hơn khoảng cách bin (83 Hz ở cửa sổ 192) không chứa bin nào: đặc trưng của chúng là công suất nội suy tại tâm dải. |
| Code | `src/models/stft_erb_gru.py`, `configs/stft_erb_gru.yaml`. Độ trễ = cửa sổ = 192 mẫu (12 ms), 9.73 MMAC/s |

### A2. Gammatone+GRU ✅ `--model gammatone_gru`
- Giống LRF fixed hoàn toàn (`liquid=False`), chỉ thay `CfC` bằng `nn.GRUCell(K, nh)`: `model.ctrl: gru` (`configs/gammatone_gru.yaml`, `inherit: lrf_fixed`).
- 45,888 tham số (4 nguồn), 41,728 dùng thật (head `dtau` không dùng khi `liquid=False`).

### A3. LRF fixed ✅ `--model lrf_fixed`
- K=64, hop=128, nh=64, order=4, delay=64, fmin=40, fmax=7600.
- τ cố định bằng giá trị khởi tạo vật lý: băng thông gammatone 1.019·ERB(f), theo Hohmann.
- 37 504 tham số với 2 nguồn; 45,824 với 4 nguồn (41,664 dùng thật).

### A4. LRF liquid ⭐ ✅ `--model lrf`
- Như A3, thêm head `dtau` với log τ = log τ₀ + 2·tanh(W h), tức `tau_range=2.0`.
- 37 504 tham số với 2 nguồn; 45,824 với 4 nguồn.

### A5. LRF liquid + IF ✅ `--model lrf_if`
- Bộ điều khiển nhận thêm độ lệch tần số tức thời của mỗi dải (`configs/lrf_if.yaml`, `inherit: lrf`, `ifeat: true`).
- 41 600 tham số với 2 nguồn; 49,920 với 4 nguồn.
- ⚠️ Run trước đã gặp NaN (`liquid_if.resume.log`), cần theo dõi.

### A6. Conv-TasNet-tiny causal ✅ `--model convtasnet_tiny`
| Mục | Giá trị |
|---|---|
| Nguồn code | **Tự viết** ở `src/models/convtasnet_tiny.py` theo Luo & Mesgarani (2019), bản causal (conv giãn causal, cLN), không phụ thuộc Asteroid, để streaming có state theo cùng hợp đồng với LRF. Mask softmax theo nguồn (`model.mask_act`, có thể đổi sang sigmoid như paper hoặc relu như Asteroid). |
| Điểm khởi đầu | N=64, L=16 (1 ms), B=32, H=40, P=3, X=4, R=2, cLN (causal) |
| Tham số | **46,833** (4 nguồn) với đúng cấu hình khởi đầu, sát LRF (45,824) nên giữ nguyên. Độ trễ L/2 + L/2 = 16 mẫu (1 ms), 94.59 MMAC/s |
| Lưu ý | Receptive field 496 mẫu (31 ms) cho các lớp conv; cLN thì nhìn toàn bộ quá khứ. Đây là đặc điểm của model ở ngân sách này, cần ghi rõ trong bài. |
| Train | Dùng **trainer của LRF** (cùng loss, bước, augmentation), không dùng trainer của Asteroid |

---

## 3. Nhóm B: model lớn, cùng protocol (train lại, mốc tham chiếu)

Giữ **công thức gốc** của từng model, chỉ đổi dữ liệu sang 16k mono, 2 nguồn. Train tới khi hội tụ (early stopping).

### B1. UMX-16k (Open-Unmix)
Lấy model từ repo `openunmix`, nhưng **dữ liệu đọc qua `RemixDataset` / `TrackDataset`** (cùng split, mono, 16 kHz với mọi model). Không dùng `scripts/train.py` với dữ liệu trên đĩa. Cần một trainer hoặc adapter nhỏ, dùng `seg=6.0` và `length = 64 × 86` mẫu mỗi epoch (tương đương `samples_per_track` = 64).

| Tham số | Gốc (44.1k stereo) ⚠️ | Retrain 16k mono | Lý do |
|---|---|---|---|
| `nb_channels` | 2 | **1** | mono |
| `nfft` / `nhop` | 4096 / 1024 (~93 ms) | **1536 / 384** (96 ms) | giữ độ phân giải ~10 Hz/bin |
| `bandwidth` | 16 000 Hz | **8 000** (toàn dải) | Nyquist ở 16 kHz là 8 kHz |
| `hidden_size` | 512 | 512 | |
| `nb_layers` | 3 | 3 | |
| `seq_dur` | 6 s | 6 s | |
| `samples_per_track` | 64 | 64 | |
| Augmentation | gain + đảo kênh, `random_track_mix` | `remix` + `gain` [0.25, 1.25]; có thể bật `downmix` thay cho đảo kênh | mono; augmentation lấy từ `augment.py` |
| Optimizer | Adam lr 1e-3, wd 1e-5, lr-decay patience 80, gamma 0.3, early-stop patience 140 | giữ nguyên | |
| Target | mỗi nguồn một model | 4 nguồn `vocals, drums, bass, other` | giống mọi model khác |
| Suy luận | Wiener EM `niter=1` | `niter=1` | train ở 16k nên không còn lỗi NaN như khi upsample |

Hai biến thể:
- **B1a: UMX-16k BLSTM** (`unidirectional=False`), không causal, làm mốc trên.
- **B1b: UMX-16k LSTM** (`unidirectional=True`), causal, làm baseline causal cỡ lớn.

**Kiểm tra pipeline:** bản `umxhq` pretrained chạy upsample đạt 6.59 dB vocals cSDR. B1a phải đạt **≥ khoảng 6.5 dB**. Nếu thấp hơn hẳn thì kiểm tra lại pipeline.

### B2. Conv-TasNet causal, kích thước gốc
- N=512, L=16, B=128, H=512, P=3, X=8, R=3, Sc=128, cLN (causal). Khoảng 5M tham số ⚠️.
- Dùng trainer của LRF với `RemixDataset(seg=4.0)` (4–6 s). Trainer của Asteroid có pipeline dữ liệu riêng, nên chỉ dùng nếu viết adapter đọc từ `RemixDataset`. Đã chọn trainer nào thì dùng thống nhất cho cả hai bản Conv-TasNet.

### B3. HT-Demucs retrain: **không ưu tiên**
- Chỉ có 86 bài train, trong khi transformer cần nhiều dữ liệu. Chạy trên GTX 1650 4 GB cũng không khả thi.
- Nếu reviewer đòi: thuê A100, dùng `demucs` (dora) với pipeline dữ liệu riêng của nó (ngoại lệ duy nhất không đi qua `src/data/`; phải dùng đúng split 86/14/50 và mono 16 kHz), `samplerate=16000`, `audio_channels=1`, `sources=[vocals, accompaniment]`, `nfft=2048`, giữ augmentation gốc, loss L1. Ghi là "HT-Demucs (MUSDB-only, 16k mono)".

---

## 4. Nhóm C: mốc tham chiếu ngoài (đã xong, không train)

Mixture 16k mono → upsample lên 44.1k và nhân thành stereo → chạy model → downmix, resample về 16k.

| Model | Tham số | Vocals cSDR | Accomp cSDR | Ghi chú |
|---|---|---|---|---|
| mixture (mốc dưới) | 0 | −5.16 | 5.16 | |
| umxhq | 8.9M | 6.59 | 12.76 | `niter=0`. Comment trong code ước tính thấp hơn số công bố khoảng 0.3 dB. |
| htdemucs | 42M | 8.47 | 15.11 | **Train thêm khoảng 800 bài ngoài MUSDB**, phải ghi chú trong bảng |

---

## 5. Ablation và phân tích (theo proposal)

Mọi ablation dùng công thức train của nhóm A, 3 seed, chỉ đổi đúng một yếu tố. Tất cả đã chạy được, không cần thêm code: dùng `--set model.<key>=...` trên `--model lrf`, riêng AB1 dùng config riêng. Lệnh copy sẵn ở `docs/05`.

| # | Ablation | Các mức | Cách chạy |
|---|---|---|---|
| AB1 | Chế độ τ | cố định / **học được nhưng tĩnh** / thích nghi | `--model lrf_fixed` / `--model lrf_static` (`learn_tau0: true`) / `--model lrf` |
| AB2 | Bậc bộ lọc | 1, 2, 3, 4 | `--set model.order=1` … |
| AB3 | Bộ điều khiển | CfC / GRU | `--set model.ctrl=gru` (với liquid); không liquid thì là A2 vs A3 |
| AB4 | Đặc trưng IF | có / không | `--model lrf_if` (A5) vs `--model lrf` |
| AB5 | Số dải K | 32, 64, 96 | `--set model.K=32` |
| AB6 | Độ dài khối (hop) | 64 (4 ms), 128 (8 ms), 256 (16 ms) | `--set model.hop=64` |
| AB7 | Độ trễ tổng hợp | delay 32, 64, 128 mẫu | `--set model.delay=32` |
| AB8 | Biên độ chỉnh τ | `tau_range` 1.0, 2.0, 3.0 | `--set model.tau_range=1.0` |
| AB9 | Kích thước CfC | nh 64, 128 | `--set model.nh=128` (đã có run cũ `liquid128`, 115k tham số) |

### Phân tích trần oracle (`oracle.py`, không cần train)
- Áp mặt nạ lý tưởng (IRM) lên dãy bộ lọc, quét bậc 1–4, K, delay.
- **So với STFT ở cùng độ trễ.**
- Kết quả đã có: bậc 1 đạt khoảng 4 dB, gammatone bậc 4 đạt khoảng 8.7 dB vocals SDR.

### Diễn giải τ
- Vẽ τ_k(t) bên dưới spectrogram.
- Đo tương quan giữa mức giảm τ và thời điểm có tiếng trống. Lấy onset từ stem `drums` của MUSDB (`TrackDataset` với `targets` có `drums`).

---

## 6. Việc cần sửa trong code trước khi chạy chính thức

- [x] Chuyển `train.py` và `eval_compare.py` sang `project/src` (`src/train.py`, `src/evaluate.py`, `docs/03`). Tham số train ở `configs/train.yaml`, tham số model ở `configs/<model>.yaml`.
- [x] Seed: `--seed N` seed cho `random`, `numpy`, `torch` và `RemixDataset`.
- [ ] Chốt số bước (20k hay 30k). Vẽ đường vocals SDR trên tập valid của các run cũ: nếu vẫn tăng ở 20k thì tăng số bước cho **toàn bộ** nhóm A.
- [x] Resume lưu và nạp trạng thái Adam và RNG. Run có resume cho ra đúng cùng trọng số với run chạy một mạch (đã có test).
- [x] Thêm `ctrl {cfc,gru}`, `order`, `delay`, `tau_range` và τ học được nhưng tĩnh (`learn_tau0`, `configs/lrf_static.yaml`). Tất cả là key trong `configs/lrf.yaml`, đổi bằng `--set model.<key>=...`.
- [x] Chuyển LRF sang `src/models/lrf.py`: `configs/lrf.yaml` (A4), `configs/lrf_fixed.yaml` (A3). A5 = `--set model.ifeat=true`. Output khớp với code cũ (có test).
- [x] Viết `models/stft_erb_gru.py` (A1) và `models/convtasnet_tiny.py` (A6), cùng `configs/gammatone_gru.yaml` (A2) và `configs/lrf_if.yaml` (A5).
- [ ] Cho UMX và Conv-TasNet đọc dữ liệu qua `RemixDataset` / `TrackDataset` (không còn wav 16k trên đĩa).
- [ ] Loader cho MoisesDB và MUSDB18-XL (mục 1.4). Với XL, mixture phải đọc từ file.
- [x] Kiểm tra causal, ổn định, streaming khớp offline cho mỗi model mới: `tests/test_group_a.py`.

---

## 7. Danh sách run và ước lượng thời gian

Tốc độ đo trên GTX 1650: khoảng 0.9–2.0 s/bước, nên **20k bước mất khoảng 5–11 giờ mỗi run**.

| Ưu tiên | Nhóm | Model | Seed | Số run | Ước lượng |
|---|---|---|---|---|---|
| **P1** | A | A1 STFT-ERB+GRU, A2 Gammatone+GRU, A3 LRF fixed, A4 LRF liquid | 3 | 12 | ~4–5 ngày |
| P2 | A | A5 LRF+IF, A6 Conv-TasNet-tiny | 3 | 6 | ~2–3 ngày |
| P3 | B | B1a, B1b UMX-16k | 1–3 | 2–6 | ~2–4 ngày |
| P4 | — | Ablation AB1, AB2, AB5–AB8 | 3 | ~30–40 | ~2 tuần, có thể giảm còn 1 seed rồi chạy thêm cho các kết quả sát nút |
| P5 | B | B2 Conv-TasNet gốc | 1 | 1 | ~2–3 ngày |
| P6 | — | Eval MoisesDB, MUSDB18-XL; diễn giải τ | — | — | ~2 ngày |

**P1 là điểm quyết định.** Nếu A4 không hơn A3 và A1 một cách có ý nghĩa thống kê, cần xem lại luận điểm trước khi đầu tư vào P3–P6.

---

## 8. Kết quả hiện có (1 seed, 20k bước, vocals cSDR / accomp cSDR, dB)

Các run này dùng bản **2 nguồn** (vocals / accompaniment) và pipeline cũ, nên không so trực tiếp được với run 4 nguồn mới.

| Run | Tham số | Vocals | Accomp |
|---|---|---|---|
| fixed2 (A3) | 37 504 | 1.85 | 7.48 |
| liquid2 (A4) | 37 504 | 2.09 | 8.09 |
| liquid_if (A5) | 41 600 | 2.64 | 8.79 |
| liquid128 (AB9) | 115 648 | 2.45 | 8.52 |

Lưu ý: mỗi cấu hình mới có một seed, các run đã resume với Adam state bị reset, và chưa có A1/A2. Chưa thể kết luận từ các số này.

---

## 9. Bảng kết quả cuối dự kiến trong bài

| Nhóm | Model | Train lại | Causal | Tham số | Độ trễ |
|---|---|---|---|---|---|
| Cùng ngân sách | STFT-ERB+GRU, Gammatone+GRU, Conv-TasNet-tiny, LRF fixed, **LRF liquid**, LRF+IF | ✅ cùng công thức | ✅ | ~40k | ~12 ms |
| Lớn, cùng protocol | UMX-16k BLSTM / LSTM, Conv-TasNet gốc | ✅ công thức gốc | ❌ / ✅ / ✅ | 5–9M | — |
| Tham chiếu ngoài | umxhq, htdemucs (pretrained) | ❌ | ❌ | 8.9M / 42M | — |
