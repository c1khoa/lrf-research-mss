# 01 · Luồng dữ liệu: từ MUSDB18-HQ đến batch train

> Code: `src/data/` · Config: `configs/musdb.yaml` · Cập nhật: 07/12/2026

## Tổng quan

```
data/musdb18hq/                    (gốc: 44.1 kHz stereo, 150 bài, 5 file wav/bài)
        │
        │  ① src/data/prepare_musdb.py    (chạy MỘT lần, offline)
        │     chia split → mono → 16 kHz → lưu
        ▼
data/musdb16k/
  ├── npy/{train,valid,test}/<bài>.npy     float16 (4, T)  [vocals, drums, bass, other]
  ├── wav/{train,valid,test}/<bài>/*.wav   16 kHz mono, cho UMX / Conv-TasNet
  ├── splits/*.txt · manifest.csv · meta.json
        │
        │  ② src/data/dataset.py          (chạy mỗi lần train/eval, online)
        │     RemixDataset (train) · TrackDataset (valid/test)
        ▼
targets (B, S, L)  ──sum(1)──►  mixture (B, L)  ──► model ──► ước lượng (B, S, L)  ──► loss với targets
```

Mọi thiết lập đều nằm trong `configs/musdb.yaml`. Code không chứa hằng số nào.

| Phần config | Dùng ở bước | Nội dung |
|---|---|---|
| `dataset` | ① ② | đường dẫn gốc, `stems`, `groups` |
| `splits` | ① | số bài mỗi split, ánh xạ split → thư mục, danh sách 14 bài valid |
| `prepare` | ① | sample rate, định dạng xuất, các stem xuất ra wav |
| `loader` | ② | target mặc định, độ dài đoạn, gain, remix |

`src/utils/config.py` đọc file yaml. Đường dẫn trong config được hiểu tương đối với **thư mục gốc dự án**, nên chạy script từ thư mục nào cũng được.

---

## ① Tiền xử lý: `prepare_musdb.py`

```bash
python src/data/prepare_musdb.py                  # toàn bộ theo configs/musdb.yaml
python src/data/prepare_musdb.py --limit 2 --out /tmp/smoke   # chạy thử
```
Mất khoảng 5 phút cho 150 bài. Ổ đĩa cần khoảng 4.6 GB cho npy và 7 GB cho wav. Nếu bị ngắt giữa chừng, chạy lại lệnh là được, bài nào đã xong sẽ được bỏ qua.

### 1a. Chia split (`splits.py`)
Theo đúng cách chia mà SiSEC18, Open-Unmix, Demucs, BSRNN dùng. Từ 08/12/2026, 14 bài valid được tách sẵn ra thư mục `val/`:

```
musdb18hq/train/ (86 bài) ──► train
musdb18hq/val/   (14 bài) ──► valid   (đúng splits.valid_tracks)
musdb18hq/test/  (50 bài) ──► test
```
- Danh sách 14 bài valid là danh sách chính thức của gói `musdb` (`validation_tracks` trong [`mus.yaml`](https://github.com/sigsep/sigsep-mus-db/blob/master/musdb/configs/mus.yaml)), trùng với `torchaudio.datasets.musdb_hq`.
- Ánh xạ split → thư mục nằm ở `splits.folders`. Tên split trong output vẫn là `valid`.
- Tên thư mục bài đã được đổi sang dạng an toàn bằng `src/data/rename_tracks.py` (chỉ `[A-Za-z0-9_-]`, ví dụ `Johnny_Lokke-Promises_and_Lies`). Bảng đối chiếu nằm ở `data/musdb18hq/track_names.csv`. Config vẫn giữ tên chính thức, code tự đổi bằng `safe_name()`. Nếu còn tên chưa đổi, `list_tracks()` báo lỗi.
- Script đếm số bài và cảnh báo nếu không đúng 86/14/50. Nếu `val/` không khớp đúng `valid_tracks`, hoặc một bài nằm ở hai thư mục, script báo lỗi và dừng.
- **Tập test không bao giờ được dùng để train hay chọn checkpoint.**

### 1b. Xử lý từng bài
Mỗi bài được giao cho một tiến trình riêng (`ProcessPoolExecutor`):

```
mixture.wav, vocals.wav, drums.wav, bass.wav, other.wav      (44.1 kHz, 2 kênh, PCM16)
    │ soundfile đọc → float32
    │ mono  = trung bình kênh trái và phải
    │ resample 44.1k → 16k   (torchaudio.functional.resample, sinc có cửa sổ, tham số mặc định)
    ▼
    │ tính các nhóm trong `dataset.groups`, ví dụ accompaniment = drums + bass + other
    ▼
lưu npy  : stack 4 stem theo thứ tự `dataset.stems` → float16 (4, T)
lưu wav  : mỗi tên trong `prepare.wav_stems` → <bài>/<tên>.wav (PCM_16)
```

Tại sao **không lưu mixture vào npy**: trong MUSDB18-HQ, mixture bằng tổng 4 stem. Tôi đã đo: sai lệch khoảng −70 dB, chỉ vài LSB. Vì vậy trong lúc train, mixture được tính lại bằng `targets.sum()`. Như vậy luôn có **mixture = tổng các target một cách chính xác**, kể cả sau khi remix và nhân gain. Riêng `mixture.wav` thì lưu bản gốc (đã resample) để các tool ngoài dùng.

### 1c. Đầu ra
| File | Nội dung | Ai dùng |
|---|---|---|
| `npy/<split>/<bài>.npy` | float16, shape (4, T), hàng theo `dataset.stems` | `dataset.py`: LRF và các baseline nhỏ |
| `wav/<split>/<bài>/{mixture,vocals,drums,bass,other,accompaniment}.wav` | 16 kHz mono | UMX, Conv-TasNet (trainer riêng), phân tích τ theo tiếng trống |
| `splits/{train,valid,test}.txt` | tên bài, mỗi dòng một bài | trích dẫn trong bài báo |
| `manifest.csv` | split, tên bài, số mẫu, số giây, peak | kiểm tra nhanh |
| `meta.json` | **toàn bộ config đã dùng**, phiên bản torchaudio, số bài, số giờ | tái lập kết quả |

Lý do dùng npy float16: đọc được bằng `mmap` mà không phải nạp cả file vào RAM, và chỉ tốn một nửa dung lượng so với float32. Sai số của float16 vào khoảng 1e-4, nhỏ hơn nhiều so với mức chất lượng tách nguồn đang đo.

---

## ② Nạp dữ liệu: `dataset.py`

### Chọn target
`targets` quyết định model phải tách ra những gì. Nó được ghép từ `dataset.groups` trong config:

| `targets` | Shape mỗi mẫu | Bài toán |
|---|---|---|
| `[vocals, drums, bass, other]` (mặc định, `loader.default_targets`) | (4, L) | Tách 4 nguồn |
| `[vocals, accompaniment]` | (2, L) | Tách giọng hát và nhạc nền (setting chính của proposal) |

Ràng buộc: bộ target phải **bao đủ mọi stem và mỗi stem đúng một lần**, để tổng các target luôn bằng mixture. Ví dụ `[vocals, drums]` sẽ báo lỗi ngay khi khởi tạo dataset. Muốn thêm nhóm mới, ví dụ `rhythm: [drums, bass]`, chỉ cần sửa yaml.

### `RemixDataset`: dùng cho train
Mỗi lần gọi `__getitem__(idx)`:

```
rng = default_rng([seed, epoch, idx])        ← mẫu được xác định hoàn toàn bởi 3 số này
for mỗi stem s trong (vocals, drums, bass, other):
    nếu remix:  chọn ngẫu nhiên 1 bài và 1 vị trí bắt đầu RIÊNG cho stem s
    ngược lại:  dùng chung 1 bài và 1 vị trí cho cả 4 stem (đoạn nhạc thật)
    cắt đoạn dài L mẫu, chuyển sang float32, nhân gain ~ U(0.25, 1.25)
gộp các stem thành targets   (ví dụ accompaniment = drums + bass + other)
return targets  (S, L)
```

- **Remix** là augmentation chuẩn của Open-Unmix và Demucs. Từ 86 bài có thể tạo ra gần như vô hạn tổ hợp, và model không học thuộc được mối tương quan giữa các stem trong cùng một bài.
- **Gain riêng cho từng stem** làm tỉ lệ giữa các nguồn đa dạng hơn.
- `L = seg × sample_rate`, làm tròn xuống thành bội số của `multiple`. Với LRF, truyền `multiple=hop` (128) để độ dài đoạn luôn là số nguyên lần khối 8 ms.
- `length` là số mẫu trong một "epoch". Vì mẫu được sinh ngẫu nhiên nên con số này tùy chọn. Ví dụ với 20k bước × batch 8 thì `length=160000`.
- **Tính tái lập**: cùng `(seed, epoch, idx)` thì ra đúng cùng một mẫu, không phụ thuộc số worker của DataLoader. Gọi `set_epoch(e)` ở đầu mỗi epoch để có tổ hợp mới. Muốn chạy nhiều seed thì đổi `seed=0, 1, 2`.
- File npy được mở bằng `mmap_mode="r"`: mỗi lần chỉ đọc đúng đoạn cần cắt, nên RAM gần như không tăng.

### `TrackDataset`: dùng cho valid và test
Trả về **nguyên bài**: `(targets (S, T), tên_bài)`, không cắt đoạn, không augmentation. Cách đánh giá:
- Chạy model **streaming có trạng thái trên toàn bài**.
- Tính cSDR/SIR/SAR theo BSSEval v4 với cửa sổ 1 s, và tính uSDR.

---

## Ví dụ ghép vào vòng train

```python
import sys; sys.path.insert(0, "src")
from torch.utils.data import DataLoader
from data.dataset import RemixDataset, TrackDataset

T = ["vocals", "accompaniment"]
train = RemixDataset("data/musdb16k/npy", "train", targets=T, length=8 * 20000, multiple=128, seed=0)
valid = TrackDataset("data/musdb16k/npy", "valid", targets=T)
loader = DataLoader(train, batch_size=8, num_workers=4, shuffle=False)  # tính ngẫu nhiên đã nằm trong dataset

for epoch in range(n_epochs):
    train.set_epoch(epoch)
    for targets in loader:                    # (B, S, L)
        mixture = targets.sum(1)              # (B, L)
        est = model(mixture)                  # (B, S, L)
        loss = loss_fn(est, targets)
```

`shuffle=False` là đúng: mỗi `idx` đã là một mẫu ngẫu nhiên, nên xáo thứ tự không thêm gì mà chỉ làm khó việc tái lập.

---

## Đã kiểm tra (chạy thử 1–2 bài mỗi split, 07/12/2026)
- Đếm đủ **86 / 14 / 50** bài từ `data/musdb18hq`.
- File npy có shape (4, T). Với `targets` 4 nguồn ra (4, 16000), với 2 nguồn ra (2, 16000).
- Gọi `RemixDataset` hai lần với cùng `idx` cho kết quả **giống hệt**.
- `mixture.wav` so với tổng 4 stem trong npy: sai lệch tối đa 3e-4 (do float16 và PCM16).
- Bộ target không hợp lệ bị báo lỗi.
- Chạy script từ thư mục khác (`/private/tmp`) vẫn ghi đúng chỗ.

## Lưu ý
- `train.py` và `eval_compare.py` cũ (ở `proposal/Newpaper/lrf`) đọc npy có shape **(2, T)** nên **không tương thích** với dữ liệu mới. Khi chuyển sang `project/src`, cần cho chúng dùng `RemixDataset` và `TrackDataset`.
- Các bước ① và ② **không** lọc đoạn im lặng (BSRNN có làm bước này). Nếu cần, nên thêm vào `RemixDataset` và ghi rõ trong bài.
- Cần cài: `torch`, `torchaudio`, `soundfile`, `numpy`, `pyyaml`, `tqdm`.
