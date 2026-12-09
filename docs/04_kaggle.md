# 04 · Chạy trên Kaggle

> Liên quan: `docs/03_training.md` (lệnh, output, MLflow) · Cập nhật: 09/12/2026

Code clone vào `/kaggle/working/lrf-research-mss`. Dữ liệu ở `/kaggle/input/datasets/anhkhoacs/musicdb18-hq`. Kết quả lên DagsHub `c1khoa/LRF-Research-MSS`.

## Chuẩn bị một lần

1. **Token DagsHub:** vào dagshub.com, bấm avatar → **Your Settings** → **Tokens**, rồi copy token.
2. **Kaggle Secrets:** trong notebook, mở **Add-ons** → **Secrets** → **Add Secret**, đặt Label `DAGSHUB_TOKEN` và Value là token. **Tick ô** để gắn secret vào notebook.
3. **Notebook settings:** chọn Accelerator **GPU**, bật **Internet on** (tài khoản Kaggle phải xác minh số điện thoại).
4. **Dữ liệu:** thêm dataset `anhkhoacs/musicdb18-hq` vào notebook bằng **Add Input**.

## Cell 1: setup (chạy đầu mỗi session)

```python
!pip install -q museval mlflow-skinny     # torch, scipy, matplotlib, soundfile... Kaggle đã có sẵn
import os
from kaggle_secrets import UserSecretsClient
os.environ["MLFLOW_TRACKING_USERNAME"] = "c1khoa"
os.environ["MLFLOW_TRACKING_PASSWORD"] = UserSecretsClient().get_secret("DAGSHUB_TOKEN")
%cd /kaggle/working
!git clone https://github.com/c1khoa/lrf-research-mss.git
%cd /kaggle/working/lrf-research-mss
DATA = "/kaggle/input/datasets/anhkhoacs/musicdb18-hq/musdb18hq"
```

- Dùng `pip`, không dùng `poetry install`. `pyproject.toml` ghim `torch 2.6.0+cu124` nên Poetry sẽ tải lại torch (2–3 GB), và bản đó có thể không khớp CUDA của Kaggle.
- Các lệnh `!python ...` ở các cell sau tự nhận `os.environ` đã đặt ở đây.
- Biến Python `DATA` được dùng trong lệnh `!` dưới dạng `{DATA}`.
- Repo GitHub để private thì `git clone` cần GitHub token, cũng lưu trong Secrets.

## Cell 2: kiểm tra

```python
!ls {DATA}                                 # phải có train/ val/ test/ (dataset.folders trong configs/musdb.yaml)
!nvidia-smi -L                             # có GPU

import mlflow
mlflow.set_tracking_uri("https://dagshub.com/c1khoa/LRF-Research-MSS.mlflow")
print([e.name for e in mlflow.search_experiments()])   # in ra danh sách = kết nối DagsHub OK; lỗi 401/403 = sai token/quyền
```

## Cell 3: chạy thử (khoảng 5 phút)

```python
!python src/train.py --model lrf --name smoke --set dataset.root={DATA} \
    --set train.steps=20 --set train.epoch_steps=10 --set eval.limit=1
```

Trong header phải thấy `device : cuda` và dòng `mlflow` có run id. Run `smoke` phải xuất hiện ở tab **Experiments** trên DagsHub. Nếu thấy `mlflow : off` thì đọc dòng `mlflow: ...` ngay phía trên để biết lý do (bảng các trường hợp ở `docs/03`).

## Cell 4: train

Lệnh mặc định:

```python
!python src/train.py --model lrf --name lrf_liquid_s0 --seed 0 --set dataset.root={DATA}
```

| Thay đổi                         | Lệnh                                                                                                                 |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Seed khác                        | `--name lrf_liquid_s1 --seed 1` (tên phải kết thúc bằng `_s<seed>` để report gộp seed)                               |
| A3 (τ cố định)                   | `--model lrf_fixed --name lrf_fixed_s0`                                                                              |
| Hình mỗi epoch | Mặc định 2 bài (`ANiMAL-Rockshow`, `Actions-One_Minute_Smile`). Thưa hơn: `--set eval.figures.every=5`; đổi bài: `--set "eval.figures.tracks=[ANiMAL-Rockshow]"`; tắt: `--set eval.figures.every=0` |
| Hình cuối (mọi bài valid, `best.pt`) | Mặc định bật; tắt: `--set eval.figures.final=false` |
| Không đẩy lên DagsHub            | `--set mlflow.enabled=false`                                                                                         |

- `dataset.root` được lưu vào `runs/<name>/config.yaml`, nên khi `--resume` và `evaluate.py run:<name>` sẽ dùng lại, không cần `--set` thêm.
- Một epoch gồm 1000 step, validation và vẽ hình. Hãy xem số `s/step` và `ETA` ở epoch đầu để ước lượng xem 20 000 step có vừa trong giới hạn **12 tiếng** của một session không.
- Notebook đang mở (chế độ interactive) sẽ dừng khi tắt trình duyệt. Muốn chạy hết mà không cần mở máy thì dùng **Save Version → Save & Run All (Commit)**.

## Cell 5: train tiếp ở session mới (`--resume`)

Session mới không còn `runs/`. Lấy lại từ DagsHub: sau mỗi epoch, `last.pt`, `best.pt`, `config.yaml`, csv và log đều đã được đẩy lên.

```python
import mlflow, shutil
mlflow.set_tracking_uri("https://dagshub.com/c1khoa/LRF-Research-MSS.mlflow")
RUN = "lrf_liquid_s0"
run = mlflow.search_runs(experiment_names=["lrf-mss"], filter_string=f"tags.run = '{RUN}' and tags.kind = 'train'",
                         order_by=["attributes.start_time DESC"], max_results=1, output_format="list")[0]
d = f"runs/{RUN}"
os.makedirs(d, exist_ok=True)
for f in ["config.yaml", "log.txt", "train.csv", "valid.csv", "checkpoints/last.pt", "checkpoints/best.pt"]:
    shutil.copy(mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path=f), d)
open(f"{d}/mlflow_run_id", "w").write(run.info.run_id)    # để --resume log tiếp vào đúng run này
print(run.info.run_id, sorted(os.listdir(d)))
```

```python
!python src/train.py --name lrf_liquid_s0 --resume
```

Có thể thêm `--set` khi resume, ví dụ `--set train.steps=30000` để train thêm.

## Cell 6: đánh giá

Cần có thư mục `runs/<name>/` của mọi run sẽ đánh giá. Nếu là session mới, chạy Cell 5 cho từng run, nhưng **chỉ cần** `config.yaml` và `checkpoints/best.pt`.

```python
!python src/evaluate.py --tag main --set dataset.root={DATA} \
    --models run:lrf_liquid_s0,run:lrf_liquid_s1,run:lrf_liquid_s2,run:lrf_fixed_s0,run:lrf_fixed_s1,run:lrf_fixed_s2,mixture
```

- Kết quả nằm ở `results/main/` (bảng, `report/`, hình) và run `report/main` trên DagsHub (không có audio).
- Lấy file về máy: tab **Output** của notebook, hoặc nén lại:
  ```python
  !cd results && zip -qr /kaggle/working/main.zip main
  ```
