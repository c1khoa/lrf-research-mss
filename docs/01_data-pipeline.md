# 01 · Luồng dữ liệu: từ MUSDB18-HQ đến batch train

> Code: `src/data/` · Config: `configs/musdb.yaml` · Test: `tests/test_dataset.py` · Cập nhật: 08/12/2026

## Tổng quan

**Không có bước tiền xử lý offline, không lưu npy.** Mọi model (LRF, các baseline nhóm A, Conv-TasNet, UMX) đọc dữ liệu qua cùng một module. Mỗi lần lấy mẫu, module đọc đúng đoạn wav cần dùng và xử lý ngay lúc đó.

```
data/musdb18hq/{train,val,test}/<bài>/{mixture,vocals,drums,bass,other}.wav     (44.1 kHz stereo, PCM16)
        │
        │  src/data/dataset.py   (mỗi lần __getitem__)
        │    splits.py   : bài nào thuộc split nào
        │    đọc đúng đoạn cần dùng (soundfile, start/stop)
        │    stereo → mono → resample 16 kHz  (torchaudio.functional.resample)
        │    augment.py  : remix, gain, ... (chỉ khi train)
        ▼
targets (S, L)  ──sum──►  mixture  ──► model ──► ước lượng (S, L) ──► loss với targets
```

| Phần config | Nội dung |
|---|---|
| `dataset` | đường dẫn gốc, `stems`, `groups` (ví dụ accompaniment = drums + bass + other) |
| `splits` | ánh xạ split → thư mục, số bài mỗi split, danh sách 14 bài valid chính thức |
| `loader` | sample rate (16 kHz), target mặc định, độ dài đoạn train, `length` và `seed` mặc định, số luồng mỗi worker, tham số resample |
| `augment` | các augmentation khi train và xác suất của từng cái |

`src/utils/config.py` là nơi duy nhất đọc yaml. Code không chứa tham số hay giá trị mặc định nào, xem [`02_config-rules.md`](02_config-rules.md). Đường dẫn trong config tính từ **thư mục gốc dự án**, nên chạy từ thư mục nào cũng được.

---

## 1. Chia split (`splits.py`)

```
musdb18hq/train/ (86 bài) ──► train
musdb18hq/val/   (14 bài) ──► valid   (đúng splits.valid_tracks)
musdb18hq/test/  (50 bài) ──► test
```
- Danh sách 14 bài valid là danh sách chính thức của gói `musdb` (`validation_tracks` trong [`mus.yaml`](https://github.com/sigsep/sigsep-mus-db/blob/master/musdb/configs/mus.yaml)), trùng với `torchaudio.datasets.musdb_hq`. SiSEC18, Open-Unmix và Demucs đều dùng danh sách này.
- Tên thư mục bài đã được đổi sang dạng an toàn bằng `src/data/rename_tracks.py` (chỉ gồm `[A-Za-z0-9_-]`, ví dụ `Johnny_Lokke-Promises_and_Lies`). Bảng đối chiếu nằm ở `data/musdb18hq/track_names.csv`. Config vẫn giữ tên chính thức, code tự đổi bằng `safe_name()`.
- `list_tracks()` báo lỗi khi: thiếu thư mục, còn tên bài chưa đổi, một bài nằm ở hai thư mục, hoặc `val/` không khớp đúng `valid_tracks`.
- **Tập test không bao giờ được dùng để train hay chọn checkpoint.**

Tải lại dataset thì làm theo thứ tự: giải nén → chuyển 14 bài valid sang `val/` → `python src/data/rename_tracks.py`.

## 2. Đọc và resample ngay khi load

- **Mono**: trung bình kênh trái và phải.
- **16 kHz**: `torchaudio.functional.resample` (sinc có cửa sổ). Tham số nằm ở `loader.resample` và giữ đúng giá trị mặc định của torchaudio. Tỉ lệ 44100 → 16000 rút gọn thành 441 → 160.
- **Chỉ đọc đúng đoạn cần dùng, mà kết quả vẫn giống hệt resample cả bài.** Bộ resample biến mỗi khối 441 mẫu đầu vào thành 160 mẫu đầu ra. `_Resampler.window()` luôn đọc bắt đầu từ ranh giới một khối, và đọc thêm 2 khối mỗi bên để bộ lọc có đủ ngữ cảnh. Phần vượt ra ngoài đầu hoặc cuối bài được đệm 0, giống cách torchaudio làm khi resample cả bài. Test xác nhận sai khác **bằng 0** ở đầu, giữa và cuối bài.
- **Mixture = tổng các target**, không đọc `mixture.wav`. Trong MUSDB18-HQ, mixture gốc bằng tổng 4 stem (sai lệch khoảng −70 dB). Tính lại bằng tổng giúp mixture luôn khớp chính xác với target, kể cả sau khi đã augmentation.

## 3. Chọn target

| `targets` | Shape mỗi mẫu | Bài toán |
|---|---|---|
| `[vocals, drums, bass, other]` (**mặc định** ở mọi nơi: `loader.default_targets`, `dataloader.targets`, `evaluate.targets`) | (4, L) | Tách 4 nguồn |
| `[vocals, accompaniment]` | (2, L) | Tách giọng hát và nhạc nền (setting 2 nguồn, không còn là mặc định) |

Bộ target phải **bao đủ mọi stem và mỗi stem đúng một lần**, để tổng các target luôn bằng mixture. Nếu không, chương trình báo lỗi ngay khi khởi tạo.

## 4. `RemixDataset`: train

```
rng = default_rng([seed, epoch, idx])          ← mẫu được xác định hoàn toàn bởi 3 số này
for mỗi stem:
    rút tham số augmentation (augment.py)
    remix bật: chọn 1 bài và 1 vị trí RIÊNG cho stem này;  tắt: dùng chung cho cả 4 stem (đoạn nhạc thật)
    đọc đoạn → mono (hoặc downmix ngẫu nhiên) → 16 kHz → đổi tốc độ → gain / đảo dấu / tắt stem
gộp stem thành target → (S, L)
```

### Augmentation (`augment.py`, mục `augment` trong config)

| Tên | Làm gì | Mặc định | Nguồn |
|---|---|---|---|
| `remix` | Mỗi stem lấy từ một bài và vị trí ngẫu nhiên riêng | **bật** | Open-Unmix, Demucs |
| `gain` | Gain ngẫu nhiên cho từng stem, U(lo, hi) | **[0.25, 1.25]** | Open-Unmix, Demucs |
| `downmix` | Mono = w·L + (1−w)·R với w ~ U(0,1), thay cho trung bình. Đây là bản mono của đảo kênh | p = 0 | Open-Unmix, Demucs (đảo kênh) |
| `flip` | Đảo dấu tín hiệu của stem (x → −x) | p = 0 | Demucs |
| `speed` | Đổi tốc độ bằng resample, cao độ và nhịp đổi cùng nhau như băng từ, trong khoảng [0.94, 1.06]. Tần số đích làm tròn theo `snap_hz`; `pad` là số mẫu ngữ cảnh mỗi bên | p = 0 | Demucs (repitch) |
| `dropout` | Tắt hẳn một stem, để model gặp cả mixture không có vocals, không có trống, … | p = 0 | |

- **Mặc định chỉ bật remix và gain**, đúng protocol của bảng chính (`docs/00`, mục 1.2). Các augmentation còn lại dùng cho ablation hoặc để chạy lại công thức gốc của model khác.
- Đổi cho từng run mà không sửa yaml: `RemixDataset(..., augment={"flip": 0.5, "speed": {"p": 0.3}})`. Dict này được gộp sâu với yaml, nên các key không ghi vẫn giữ giá trị trong yaml.
- Khi tắt remix, các stem phải thẳng hàng với nhau, nên dùng chung tốc độ và trọng số downmix.
- Mỗi stem luôn rút cùng các số ngẫu nhiên theo cùng thứ tự. Nhờ vậy, bật hoặc tắt một augmentation không làm thay đổi các lựa chọn ngẫu nhiên khác.
- `RemixDataset(...).aug.describe()` cho biết những augmentation đang bật. Nên ghi dòng này vào log của mỗi run.

### Tham số
- `seg` (mặc định `loader.seg` = 1 s), `multiple`: `L = seg × 16000`, làm tròn xuống thành bội số của `multiple`. Với LRF, truyền `multiple=hop` (128).
- `length` (mặc định `loader.length` = 32000, tức 1000 bước × batch 32; `train.py` luôn truyền `epoch_steps × batch_size`): số mẫu trong một epoch.
- `seed` (mặc định `loader.seed` = 0): dùng 0, 1, 2 cho 3 seed.
- **Tái lập**: cùng `(seed, epoch, idx)` thì ra đúng cùng một mẫu, dù chạy bao nhiêu worker. Gọi `set_epoch(e)` **trước** vòng lặp của mỗi epoch. Số epoch nằm trong bộ nhớ dùng chung, nên vẫn đến được các worker giữ lại bằng `persistent_workers=True`.

## 5. `TrackDataset`: valid và test

Trả về **nguyên bài**: `(targets (S, T), tên_bài)`, không cắt đoạn, không augmentation. Đọc một bài mất khoảng 1 s, nên đặt `cache=True` cho valid để giữ sẵn trong RAM (14 bài, khoảng 260 MB) và dùng với `num_workers=0`. Cách đánh giá: chạy model streaming có trạng thái trên toàn bài, tính cSDR/SIR/SAR theo BSSEval v4 (cửa sổ 1 s) và uSDR.

---

## Ví dụ vòng train

```python
import sys; sys.path.insert(0, "src")                 # chạy từ thư mục project/
from torch.utils.data import DataLoader
from data.dataset import RemixDataset, TrackDataset, worker_init

def main():
    train = RemixDataset(split="train", multiple=128, seed=0)   # 4 nguồn; length, seg, augment: theo yaml
    valid = TrackDataset(split="valid", cache=True)
    print("augment:", train.aug.describe())
    loader = DataLoader(train, batch_size=8, num_workers=4, worker_init_fn=worker_init,
                        persistent_workers=True)       # shuffle=False: mỗi idx đã là một mẫu ngẫu nhiên

    for epoch in range(20):                            # 20 × 1000 bước = 20k bước
        train.set_epoch(epoch)
        for targets in loader:                         # (B, S, L)
            mixture = targets.sum(1)                   # (B, L)
            ...
        for targets, name in valid:                    # (S, T)
            ...

if __name__ == "__main__":                             # bắt buộc khi num_workers > 0 (macOS, Windows)
    main()
```

- `worker_init` đặt số luồng torch của mỗi worker theo `loader.worker_threads`. Phải dùng hàm có sẵn này, đừng dùng `lambda`, vì `lambda` không pickle được khi worker khởi tạo bằng `spawn`.
- Đo trên Mac (i7-9750H): mỗi mẫu train mất khoảng 12–17 ms; batch 8 với 4 worker mất khoảng 50 ms, nhanh hơn nhiều so với một bước train trên GTX 1650.

## Kiểm tra

```bash
python -m pytest tests -q        # cần data/musdb18hq; khoảng 6 s
```
Test kiểm tra: số bài mỗi split, shape, target không hợp lệ bị báo lỗi, augmentation mặc định đúng protocol, đoạn cắt giống hệt resample cả bài, tổng stem khi tắt augmentation khớp `mixture.wav`, tái lập theo seed và epoch, từng augmentation, và việc `set_epoch` đến được persistent worker.

## Lưu ý
- `train.py` và `eval_compare.py` cũ (ở `proposal/Newpaper/lrf`) đọc npy nên **không còn dùng được**. Khi chuyển sang `project/src`, cần cho chúng dùng `RemixDataset` và `TrackDataset`.
- UMX: không dùng `scripts/train.py` của openunmix với dữ liệu trên đĩa nữa. Cần một trainer hoặc adapter đọc từ `RemixDataset` (đặt `seg=6.0` theo công thức gốc).
- Chưa lọc đoạn im lặng (BSRNN có làm bước này). Nếu cần, thêm vào `augment.py` và ghi rõ trong bài.
- Mixture luôn được tính bằng tổng target. Điều này đúng với MUSDB18-HQ nhưng **sai với MUSDB18-XL** (mixture đã master, không bằng tổng stem). Khi thêm loader cho XL và MoisesDB phải đọc mixture từ file (`docs/00`, mục 1.4).
