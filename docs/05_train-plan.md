# 05 · Kế hoạch train (2 người, Kaggle)

> Liên quan: `docs/00_baseline-configs.md` (mục 2, 7) · `docs/04_kaggle-colab-local.md` (setup, resume) · Cập nhật: 11/12/2026

Hai người chạy trên hai tài khoản Kaggle. Mỗi người **lấy run đầu tiên chưa ai nhận trong cột của mình**, ghi tên và trạng thái vào bảng, xong thì lấy run kế tiếp. Không ai chạy một run mà người kia đang chạy (trùng `--name` thì ghi đè nhau trên DagsHub).

## 1. Thời gian một run

- Đo trên Kaggle (`lrf_liquid_s1`): khoảng **5.1 s/bước**, nên 20k bước mất khoảng **28–29 giờ**, tức **3 session** 12 giờ (session 2 và 3 dùng `--resume`, xem `docs/04` Cell 5).
- Kaggle giới hạn GPU theo tuần cho mỗi tài khoản (khoảng 30 giờ, xem lại số chính xác ở trang Settings của Kaggle). Như vậy **mỗi tài khoản chỉ được khoảng 1 run mỗi tuần**. 2 người chạy 18 run của P1–P2 mất khoảng 8–9 tuần nếu model nào cũng chậm như LRF; A1 và A6 nhanh hơn nên thực tế ngắn hơn.

## 2. Danh sách run

Trạng thái: ⬜ chưa chạy · 🟡 đang chạy (ghi epoch) · ✅ xong

Mọi model nhóm A đều đã có code và config (`docs/03` mục "Các model hiện có"). Tốc độ s/bước ở trên đo với LRF; A1 nhanh hơn nhiều, A6 ở giữa (đo trên CPU: A1 khoảng 10 lần nhanh hơn LRF, A6 khoảng 2 lần), nên ghi lại s/bước của epoch đầu mỗi model mới.

### P0: chốt số bước (nên làm sớm, vì kết quả có thể buộc chạy lại cả nhóm A)

| # | `--name` | Model | Seed | Người | Trạng thái |
|---|---|---|---|---|---|
| 0 | `lrf_liquid_s0_40k` | A4 | 0 | Người 2 | ⬜ (40k bước, ~2 tuần quota) |

So sánh với `lrf_liquid_s0` (20k). Nếu 40k hơn ít hơn mức chênh giữa các seed (khoảng 0.2–0.3 dB vocals) thì giữ 20k. Nếu muốn tiết kiệm quota, có thể chờ `lrf_liquid_s0/s1` chạy xong 20 epoch, xem đường `valid.csv` rồi mới quyết định có chạy run này hay không.

### P1: chuỗi so sánh chính A1 → A2 → A3 → A4, 3 seed (điểm quyết định của luận điểm)

Chạy theo **seed**: xong cả 4 model của một seed là so sánh được seed đó (Q1 = A1 vs A2, Q2 = A2 vs A3, Q3 = A3 vs A4).

| # | `--name` | Model | `--model` | Seed | Người | Trạng thái |
|---|---|---|---|---|---|---|
| 1 | `lrf_liquid_s0` | A4 | `lrf` | 0 | Người 2 | 🟡 (≥ epoch 8) |
| 2 | `lrf_liquid_s1` | A4 | `lrf` | 1 | Người 1 | 🟡 (epoch 16/20) |
| 3 | `lrf_fixed_s1` | A3 | `lrf_fixed` | 1 | Người 1 | 🟡 |
| 4 | `lrf_fixed_s0` | A3 | `lrf_fixed` | 0 | Người 2 | ⬜ |
| 5 | `stft_erb_gru_s0` | A1 | `stft_erb_gru` | 0 | Người 1 | ⬜ |
| 6 | `gammatone_gru_s0` | A2 | `gammatone_gru` | 0 | Người 2 | ⬜ |
| 7 | `stft_erb_gru_s1` | A1 | `stft_erb_gru` | 1 | Người 1 | ⬜ |
| 8 | `gammatone_gru_s1` | A2 | `gammatone_gru` | 1 | Người 2 | ⬜ |
| 9 | `lrf_liquid_s2` | A4 | `lrf` | 2 | Người 1 | ⬜ |
| 10 | `lrf_fixed_s2` | A3 | `lrf_fixed` | 2 | Người 2 | ⬜ |
| 11 | `stft_erb_gru_s2` | A1 | `stft_erb_gru` | 2 | Người 1 | ⬜ |
| 12 | `gammatone_gru_s2` | A2 | `gammatone_gru` | 2 | Người 2 | ⬜ |

### P2: A5 LRF + IF, A6 Conv-TasNet-tiny

| # | `--name` | Model | `--model` | Seed | Người | Trạng thái |
|---|---|---|---|---|---|---|
| 13 | `lrf_if_s0` | A5 | `lrf_if` | 0 | Người 1 | ⬜ |
| 14 | `convtasnet_tiny_s0` | A6 | `convtasnet_tiny` | 0 | Người 2 | ⬜ |
| 15 | `lrf_if_s1` | A5 | `lrf_if` | 1 | Người 1 | ⬜ |
| 16 | `convtasnet_tiny_s1` | A6 | `convtasnet_tiny` | 1 | Người 2 | ⬜ |
| 17 | `lrf_if_s2` | A5 | `lrf_if` | 2 | Người 1 | ⬜ |
| 18 | `convtasnet_tiny_s2` | A6 | `convtasnet_tiny` | 2 | Người 2 | ⬜ |

### P3: ablation (`docs/00` mục 5), 1 seed trước

Chạy seed 0 trước. Chỉ thêm seed 1, 2 cho các ablation có kết quả sát nút (chênh lệch cỡ mức nhiễu giữa các seed). Mỗi run so với `lrf_liquid_s0` (mức mặc định), trừ khi ghi khác.

| # | `--name` | Ablation | Lệnh thêm (trên nền `--model lrf`, trừ khi ghi khác) | Người | Trạng thái |
|---|---|---|---|---|---|
| 19 | `lrf_static_s0` | AB1 τ học được nhưng tĩnh | `--model lrf_static` (so với `lrf_fixed_s0` và `lrf_liquid_s0`) | | ⬜ |
| 20 | `lrf_order1_s0` | AB2 bậc 1 | `--set model.order=1` | | ⬜ |
| 21 | `lrf_order2_s0` | AB2 bậc 2 | `--set model.order=2` | | ⬜ |
| 22 | `lrf_order3_s0` | AB2 bậc 3 | `--set model.order=3` | | ⬜ |
| 23 | `lrf_gru_s0` | AB3 GRU thay CfC (liquid) | `--set model.ctrl=gru` | | ⬜ |
| 24 | `lrf_k32_s0` | AB5 K = 32 | `--set model.K=32` | | ⬜ |
| 25 | `lrf_k96_s0` | AB5 K = 96 | `--set model.K=96` | | ⬜ |
| 26 | `lrf_hop64_s0` | AB6 hop 64 (4 ms) | `--set model.hop=64` | | ⬜ |
| 27 | `lrf_hop256_s0` | AB6 hop 256 (16 ms) | `--set model.hop=256` | | ⬜ |
| 28 | `lrf_delay32_s0` | AB7 delay 32 | `--set model.delay=32` | | ⬜ |
| 29 | `lrf_delay128_s0` | AB7 delay 128 | `--set model.delay=128` | | ⬜ |
| 30 | `lrf_taur1_s0` | AB8 `tau_range` 1.0 | `--set model.tau_range=1.0` | | ⬜ |
| 31 | `lrf_taur3_s0` | AB8 `tau_range` 3.0 | `--set model.tau_range=3.0` | | ⬜ |
| 32 | `lrf_nh128_s0` | AB9 nh 128 | `--set model.nh=128` | | ⬜ |
| 33 | `stft_erb_gru_w256_s0` | A1 biến thể cửa sổ 256 / hop 128 | `--model stft_erb_gru_w256` | | ⬜ |

AB4 (IF có / không) chính là A5 vs A4 ở P2, không cần run riêng.

## 3. Lệnh

Thay `<MODEL>`, `<NAME>`, `<SEED>` theo bảng. Tên **phải kết thúc bằng `_s<seed>`** để report gộp seed.

```python
# run mới (session đầu)
!python src/train.py --model <MODEL> --name <NAME> --seed <SEED> --set dataset.root={DATA} --set eval.figures.every=5
```

Ví dụ copy được ngay:

```python
# P1
!python src/train.py --model lrf_fixed     --name lrf_fixed_s0     --seed 0 --set dataset.root={DATA} --set eval.figures.every=5
!python src/train.py --model stft_erb_gru  --name stft_erb_gru_s0  --seed 0 --set dataset.root={DATA} --set eval.figures.every=5
!python src/train.py --model gammatone_gru --name gammatone_gru_s0 --seed 0 --set dataset.root={DATA} --set eval.figures.every=5
!python src/train.py --model lrf           --name lrf_liquid_s2    --seed 2 --set dataset.root={DATA} --set eval.figures.every=5
# P2
!python src/train.py --model lrf_if          --name lrf_if_s0          --seed 0 --set dataset.root={DATA} --set eval.figures.every=5
!python src/train.py --model convtasnet_tiny --name convtasnet_tiny_s0 --seed 0 --set dataset.root={DATA} --set eval.figures.every=5
# P3 (ablation)
!python src/train.py --model lrf_static --name lrf_static_s0 --seed 0 --set dataset.root={DATA} --set eval.figures.every=5
!python src/train.py --model lrf        --name lrf_order2_s0 --seed 0 --set dataset.root={DATA} --set eval.figures.every=5 --set model.order=2
!python src/train.py --model lrf        --name lrf_hop64_s0  --seed 0 --set dataset.root={DATA} --set eval.figures.every=5 --set model.hop=64
# P0
!python src/train.py --model lrf --name lrf_liquid_s0_40k --seed 0 --set dataset.root={DATA} --set eval.figures.every=5 --set train.steps=40000
```

Session sau: tải checkpoint về theo `docs/04` Cell 5 (đổi `RUN = "<NAME>"`), rồi:

```python
!python src/train.py --name <NAME> --resume
```

Không cần `--model`, `--seed` hay `--set` nữa: mọi thứ đã lưu trong `runs/<NAME>/config.yaml`.

## 4. Quy tắc

- **Đầu mỗi run, kiểm tra header:** dòng `schedule` phải là `20,000 steps` (hoặc `40,000` với run P0), dòng `model` đúng tên model, số tham số và hop / delay (bảng ở `docs/03`), và `mlflow` có run id.
- **Không đổi công thức train** (lr, batch, số bước, loss) cho riêng một run trong nhóm A. Muốn đổi thì đổi cho tất cả và ghi vào `docs/00`.
- **`eval.figures.every=5`** chỉ ảnh hưởng đến hình, không ảnh hưởng đến trọng số (bước vẽ không dùng RNG). Nó giảm dung lượng hình khoảng 5 lần (khoảng 45 MB mỗi lần vẽ) và tiết kiệm khoảng 100 s mỗi epoch được bỏ qua.
- **Không push hình theo từng epoch lên GitHub.** Kết quả đầy đủ nằm trên DagsHub. Git chỉ giữ checkpoint, csv, log và hình `final_best/`.
- Xong một run thì đổi trạng thái thành ✅ và ghi vocals SDR tốt nhất cùng epoch đạt được vào cột Trạng thái.
