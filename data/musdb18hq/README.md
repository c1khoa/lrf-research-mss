# MUSDB18-HQ

> Bộ dữ liệu chuẩn cho bài toán tách nguồn âm nhạc (music source separation). Thư mục này chứa bản gốc MUSDB18-HQ, đã tách 14 bài valid ra `val/`.
> Trang chính thức: https://sigsep.github.io/datasets/musdb.html

---

## 1. Giới thiệu

**MUSDB18** gồm **150 bài hát trọn vẹn** (khoảng 10 giờ), nhiều thể loại. Mỗi bài có bản mix và **4 stem tách rời**: `vocals`, `drums`, `bass`, `other`. Bộ dữ liệu do nhóm SigSep phát hành năm 2017 (Rafii, Liutkus, Stöter, Mimilakis, Bittner) và là dữ liệu chính của cuộc thi **SiSEC 2018**. Từ đó nó trở thành benchmark mặc định cho Open-Unmix, Demucs, BSRNN, …

**MUSDB18-HQ** (2019) có nội dung giống hệt MUSDB18, chỉ khác định dạng:

| | MUSDB18 | MUSDB18-HQ (bản trong thư mục này) |
|---|---|---|
| Định dạng | `.stem.mp4` (5 luồng AAC 256 kbps) | `.wav` không nén, mỗi stem một file |
| Băng thông | Bị cắt ở 16 kHz do nén | Đầy đủ tới 22 kHz |
| Mixture = tổng stem | Gần đúng (mixture được nén riêng) | Đúng, trừ các lỗi nêu ở mục 5 |
| Dung lượng | 4.4 GB | 22.7 GB khi tải, 29 GB sau khi giải nén ở máy này |

Cả hai bản đều là stereo, 44.1 kHz. SigSep lưu ý: muốn so trực tiếp với các bài tham gia SiSEC 2018 thì nên dùng bản MUSDB18 nén. Project này làm việc ở 16 kHz (băng thông 8 kHz), thấp hơn mức cắt 16 kHz của bản nén, nên dùng bản nào cũng cho tín hiệu đầu vào gần như nhau.

## 2. Nguồn gốc các bài

| Số bài | Nguồn | License |
|---|---|---|
| 100 | DSD100, lấy từ The 'Mixing Secrets' Free Multitrack Download Library | Theo điều khoản của thư viện gốc |
| 46 | MedleyDB | CC BY-NC-SA 4.0 |
| 2 | Native Instruments (stems pack) | Theo Native Instruments |
| 2 | The Easton Ellises (cuộc thi remix của heise) | CC BY-NC-SA 3.0 |

**Chỉ được dùng cho nghiên cứu học thuật, phi thương mại.** Muốn tải phải gửi yêu cầu truy cập trên Zenodo. Không chia sẻ lại file audio. License của từng bài có trong danh sách chi tiết trên trang chính thức.

## 3. Cấu trúc thư mục

```
data/musdb18hq/
├── train/   86 bài
├── val/     14 bài   (tách từ train/ gốc ngày 08/12/2026, xem mục 4)
├── test/    50 bài
├── track_names.csv   split, tên gốc, tên mới
└── <split>/<Nghệ_sĩ-Tên_bài>/
        mixture.wav  vocals.wav  drums.wav  bass.wav  other.wav     (stereo, 44.1 kHz)
```

Mọi file trong cùng một bài có cùng độ dài.

**Tên thư mục bài đã được đổi sang dạng an toàn** (08/12/2026, bằng `src/data/rename_tracks.py`): chỉ gồm `[A-Za-z0-9_-]`, không có dấu cách, `&`, `'`, `,`, `( )`, `.`. Quy tắc: ` - ` → `-`, `&` → `and`, bỏ `' , ( ) .`, dấu cách → `_`. Ví dụ `Johnny Lokke - Promises & Lies` → `Johnny_Lokke-Promises_and_Lies`. Bảng đối chiếu tên gốc và tên mới nằm ở `track_names.csv`. Trong README này tên bài vẫn ghi theo tên gốc để dễ trích dẫn.

Nếu tải lại dataset thì chạy lại theo thứ tự: chuyển 14 bài valid sang `val/`, sau đó chạy `python src/data/rename_tracks.py`.

## 4. Chia split

Bản phát hành gốc chỉ có hai thư mục, `train/` (100 bài) và `test/` (50 bài). Tập validation **không do SiSEC quy định**. Nó là danh sách 14 bài cố định trong gói `musdb`, và Open-Unmix, Demucs, torchaudio, … đều dùng đúng danh sách này. Project giữ nguyên quy ước đó và tách sẵn 14 bài ra `val/`:

| Split | Thư mục | Số bài | Thời lượng | Dài nhất / ngắn nhất / trung bình |
|---|---|---|---|---|
| train | `train/` | 86 | 5.33 giờ | 629 s / 13 s / 223 s |
| valid | `val/` | 14 | 1.03 giờ | 421 s / 164 s / 264 s |
| test | `test/` | 50 | 3.46 giờ | 430 s / 76 s / 249 s |

14 bài valid (`validation_tracks` trong [`musdb/configs/mus.yaml`](https://github.com/sigsep/sigsep-mus-db/blob/master/musdb/configs/mus.yaml)):

```
Actions - One Minute Smile                     Alexander Ross - Goodbye Bolero
ANiMAL - Rockshow                              Clara Berry And Wooldog - Waltz For My Victims
Fergessen - Nos Palpitants                     James May - On The Line
Johnny Lokke - Promises & Lies                 Leaf - Summerghost
Meaxic - Take A Step                           Patrick Talbot - A Reason To Leave
Skelpolu - Human Mistakes                      Traffic Experiment - Sirens
Triviul - Angelsaint                           Young Griffo - Pennies
```

- Danh sách này cũng nằm trong `configs/musdb.yaml` (`splits.valid_tracks`). `src/data/splits.py` sẽ báo lỗi nếu `val/` không khớp đúng danh sách.
- **Tập test chỉ dùng để báo kết quả cuối**, không dùng để train hay chọn checkpoint.

## 5. Lỗi đã biết (errata của SigSep)

| Bài | Split | Lỗi |
|---|---|---|
| Al James - Schoolboy Facination | test | Synth vocals bị mix vào `other` |
| Chris Durban - Celebrate | train | Nhạc cụ khác lọt vào `vocals` |
| Detsky Sad - Walkie Talkie | test | `other` bị mix vào `drums` |
| Enda Reilly - Cur An Long Ag Seol | test | Có tiếng nói ở đầu track `other` |
| Hop Along - Sister Cities | train | Nhạc cụ khác lọt vào `vocals` |
| Leaf - Wicked | train | Guitar điện bị mix vào `drums` ở 2:20 và 3:02 |
| PR - Oh No | test | Kênh trái: tổng các stem không bằng mixture |

Project không sửa các bài này, để giữ so sánh được với các nghiên cứu khác.

## 6. Cách project dùng dữ liệu

Không có bước tiền xử lý offline. Mọi model đọc thẳng thư mục này qua `src/data/dataset.py`. Mỗi lần lấy mẫu, module đọc đúng đoạn wav cần dùng, chuyển stereo sang mono (trung bình hai kênh), resample về **16 kHz** và áp augmentation nếu đang train.

- `RemixDataset`: các đoạn train ngẫu nhiên, mặc định có remix và gain cho từng stem. Các augmentation khác cấu hình ở mục `augment` của `configs/musdb.yaml`.
- `TrackDataset`: nguyên bài cho valid và test, không có augmentation.
- Mặc định đầu ra là 4 nguồn theo thứ tự `[vocals, drums, bass, other]`. Có thể gộp thành `[vocals, accompaniment]` nếu cần.

Chi tiết ở `docs/01_data-pipeline.md`.

## 7. Trích dẫn

```bibtex
@misc{musdb18-hq,
  author    = {Rafii, Zafar and Liutkus, Antoine and St{\"o}ter, Fabian-Robert and
               Mimilakis, Stylianos Ioannis and Bittner, Rachel},
  title     = {{MUSDB18-HQ} - an uncompressed version of {MUSDB18}},
  month     = aug,
  year      = 2019,
  doi       = {10.5281/zenodo.3338373},
  url       = {https://doi.org/10.5281/zenodo.3338373}
}
```

Nếu dùng bản nén thì trích `10.5281/zenodo.1117372` (MUSDB18, 2017). Khi báo kết quả SiSEC thì trích thêm Stöter et al., *The 2018 Signal Separation Evaluation Campaign*, LVA/ICA 2018 ([arXiv:1804.06267](https://arxiv.org/abs/1804.06267)).

## 8. Liên kết

- Trang dataset: https://sigsep.github.io/datasets/musdb.html
- MUSDB18-HQ trên Zenodo: https://doi.org/10.5281/zenodo.3338373
- Gói `musdb` (parser và danh sách split): https://github.com/sigsep/sigsep-mus-db
- `museval` (BSSEval v4): https://github.com/sigsep/sigsep-mus-eval
