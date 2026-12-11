# 04 · Chạy trên Kaggle, Colab và máy local

> Liên quan: `docs/03_training.md` (lệnh, output, MLflow) · `docs/05_train-plan.md` (danh sách run) · Cập nhật: 11/12/2026

## Một lệnh: `script/run.sh`

Một lệnh `run.sh` làm hết từ A đến Z: cài package, lấy dữ liệu, rồi **tự chọn** chạy mới, chạy tiếp (`--resume`) hay dừng. Session nào cũng chạy lại **đúng hai cell đó, không sửa gì**.

Mỗi lần chạy, script làm theo thứ tự:
1. Nhận ra đang ở Kaggle (`/kaggle/input`), Colab (`/content`) hay máy local.
2. Kaggle và Colab: `pip install museval mlflow-skinny` (Colab thêm `kaggle`). Máy local: không cài gì, dùng env đang bật (`lrf-env`).
3. Dữ liệu:
   - Kaggle: dùng dataset `anhkhoacs/musicdb18-hq` đã thêm vào notebook.
   - Colab: lần đầu tự tải MUSDB18-HQ từ Kaggle về `/content/musdb18hq`.
   - Local: dùng `configs/musdb.yaml`.
4. Tìm checkpoint mới nhất: so `runs/<name>/last.pt` trên máy (kể cả bản đi kèm khi `git clone`) với bản trên DagsHub, rồi lấy bản có `step` lớn hơn.
5. Chạy `train.py`: run mới, `--resume`, hoặc báo **đã xong** rồi dừng nếu đã đủ `train.steps`.

### Notebook nội bộ

`docs/kaggle.ipynb` và `docs/colab.ipynb` là hai notebook nội bộ, **đã ghi sẵn token** DagsHub (và Kaggle key cho Colab) nên không cần cài Secrets. Cả hai nằm trong `.gitignore` (`docs/*.ipynb`) nên không bao giờ bị push. **Đừng gỡ dòng đó khỏi `.gitignore`**, vì repo GitHub đang public. Cũng đừng Share/Publish notebook có token trên Kaggle hay Colab.

Mỗi notebook có **2 cell**:
- **Cell 1 (setup):** đặt token, `git clone` (hoặc `git pull`), rồi script setup riêng của nền tảng: `script/setup_colab.sh` (cài package, kiểm tra GPU, tải MUSDB18-HQ từ Kaggle và giải nén vào `/content/musdb18hq` ở session đầu, giống notebook cũ) hoặc `script/setup_kaggle.sh` (cài package, kiểm tra GPU, tìm dataset trong `/kaggle/input`). Cuối Cell 1 in đường dẫn dataset, nội dung (`test train val`), dung lượng và danh sách experiment MLflow. Không cần sửa gì.
- Cell 2 luôn ghi rõ `--platform colab` hoặc `--platform kaggle` (Colab cũng có thư mục `/kaggle`, nên không để script tự đoán) và `--name`.
- Thấy `NO GPU` thì đổi runtime sang GPU (Colab: Runtime → Change runtime type) trước khi train.
- **Cell 2 (train):** lệnh `run.sh`. Chỉ sửa cell này (`--model`, `--seed`, `--name`, `-- --set ...`).

Mỗi session chạy cả hai cell. Muốn chạy run khác trong cùng session thì chỉ cần sửa và chạy lại Cell 2.

**Kaggle.** Cần bật Accelerator **GPU**, bật **Internet on** (tài khoản phải xác minh số điện thoại), thêm dataset `anhkhoacs/musicdb18-hq` bằng **Add Input**:

```python
import os
os.environ["DAGSHUB_USER"] = "c1khoa"
os.environ["DAGSHUB_TOKEN"] = "<token DagsHub>"        # notebook nội bộ đã có sẵn giá trị
!git clone -q https://github.com/c1khoa/lrf-research-mss.git /kaggle/working/lrf-research-mss || git -C /kaggle/working/lrf-research-mss pull -q
!bash /kaggle/working/lrf-research-mss/script/setup_kaggle.sh
```

```python
!bash /kaggle/working/lrf-research-mss/script/run.sh --platform kaggle --model lrf_fixed --seed 1 --name lrf_fixed_s1
```

**Colab.** Chọn runtime GPU. Lần đầu Cell 1 mất thêm vài phút để tải và giải nén dữ liệu vào `/content/musdb18hq` (giống notebook cũ; script nhận cả `/content/musdb18hq` lẫn `/content/musdb18hq/musdb18hq`). Cuối Cell 1 phải thấy dòng `data: ...` có `train val test` và `mlflow experiments: [...]`:

```python
import os
os.environ["DAGSHUB_USER"] = "c1khoa"
os.environ["DAGSHUB_TOKEN"] = "<token DagsHub>"
os.environ["KAGGLE_USERNAME"] = "<user Kaggle>"
os.environ["KAGGLE_KEY"] = "<key Kaggle>"              # hoặc KAGGLE_API_TOKEN với token kiểu mới (KGAT_...)
!git clone -q https://github.com/c1khoa/lrf-research-mss.git /content/lrf-research-mss || git -C /content/lrf-research-mss pull -q
!bash /content/lrf-research-mss/script/setup_colab.sh
```

```python
!bash /content/lrf-research-mss/script/run.sh --platform colab --model lrf_fixed --seed 1 --name lrf_fixed_s1
```

Muốn dùng Secrets thay vì ghi token: Kaggle dùng `UserSecretsClient().get_secret("DAGSHUB_TOKEN")`, Colab dùng `google.colab.userdata.get(...)`, gán vào đúng các biến môi trường ở trên.

**Máy local.** Lệnh gốc vẫn dùng được như cũ. `run.sh` chỉ thêm phần tự resume:

```bash
bash script/run.sh --model lrf_fixed --seed 1
python src/train.py --model lrf_fixed --name lrf_fixed_s1 --seed 1      # lệnh gốc, không đổi
```

**Quan trọng:** notebook clone code từ GitHub, nên mọi thay đổi trong `src/`, `configs/` và `script/` phải được **push trước** thì Kaggle và Colab mới thấy.

### Tùy chọn

| Tùy chọn | Ý nghĩa | Mặc định |
|---|---|---|
| `--model M` | `configs/M.yaml` (danh sách model ở bảng dưới) | bắt buộc |
| `--seed S` | seed cho `random`, `numpy`, `torch` và dữ liệu | bắt buộc |
| `--name NAME` | tên run, phải kết thúc bằng `_s<seed>` để report gộp seed | `M_sS`; riêng `lrf` thành `lrf_liquid_sS` (khớp các run cũ) |
| `--data PATH` | thư mục MUSDB18-HQ (phải có `train/`) | Kaggle input / Colab `/content/musdb18hq` / `configs/musdb.yaml` |
| `--figures-every N` | vẽ hình mỗi N epoch, chỉ áp dụng khi tạo run mới | 5 |
| `-- ...` | mọi thứ sau `--` được đưa thẳng cho `train.py`, ví dụ `-- --set model.order=2` | |

### Model (nhóm A và ablation)

| `--model` | Model | Tên run mặc định |
|---|---|---|
| `stft_erb_gru` | A1 STFT-ERB+GRU (cửa sổ 192, hop 96, 12 ms) | `stft_erb_gru_s<seed>` |
| `stft_erb_gru_w256` | A1, biến thể cửa sổ 256, hop 128 (16 ms) | `stft_erb_gru_w256_s<seed>` |
| `gammatone_gru` | A2 Gammatone+GRU | `gammatone_gru_s<seed>` |
| `lrf_fixed` | A3 LRF fixed | `lrf_fixed_s<seed>` |
| `lrf` | A4 LRF liquid ⭐ | `lrf_liquid_s<seed>` |
| `lrf_if` | A5 LRF liquid + IF | `lrf_if_s<seed>` |
| `convtasnet_tiny` | A6 Conv-TasNet-tiny causal | `convtasnet_tiny_s<seed>` |
| `lrf_static` | AB1 τ học được nhưng tĩnh | `lrf_static_s<seed>` |

### Ví dụ

```bash
# nhóm A
bash script/run.sh --model stft_erb_gru --seed 0
bash script/run.sh --model lrf --seed 2                                   # -> lrf_liquid_s2

# ablation: đổi tham số model bằng --set, LUÔN kèm --name riêng
bash script/run.sh --model lrf --seed 0 --name lrf_order2_s0  -- --set model.order=2
bash script/run.sh --model lrf --seed 0 --name lrf_hop64_s0   -- --set model.hop=64
bash script/run.sh --model lrf --seed 0 --name lrf_gru_s0     -- --set model.ctrl=gru
bash script/run.sh --model lrf --seed 0 --name lrf_taur1_s0   -- --set model.tau_range=1.0

# kiểm tra số bước: 40k từ đầu
bash script/run.sh --model lrf --seed 0 --name lrf_liquid_s0_40k -- --set train.steps=40000
```

(Trên notebook thì thêm `!` và đường dẫn đầy đủ, ví dụ `!bash /kaggle/working/lrf-research-mss/script/run.sh ...`.)

### Quy tắc

- **Đổi tham số model thì phải có `--name` riêng.** Nếu không, run sẽ trùng tên với run gốc, và script sẽ resume nhầm vào checkpoint không khớp với model.
- **Giữ nguyên dòng lệnh qua các session.** Phần sau `--` được truyền lại cả khi resume. Đổi `model.*` giữa chừng sẽ làm checkpoint không nạp được.
- **Không đổi công thức train** (lr, batch, `train.steps`) cho riêng một run của bảng chính, trừ các thí nghiệm riêng như run 40k.
- Tăng `train.steps` cho một run đã xong thì script sẽ chạy tiếp (`resume`), không báo xong. Lịch lr khi đó bị giãn ra (xem `docs/03`).
- Kiểm tra header ở đầu mỗi run: `device : cuda`, dòng `schedule` (20,000 steps), dòng `model` đúng model và số tham số, dòng `mlflow` có run id.
- Kaggle chạy nền: **Save Version → Save & Run All (Commit)**, khỏi phải mở trình duyệt. Một session tối đa 12 giờ. Hết giờ thì chạy lại cell, script sẽ tự resume từ epoch cuối đã lên DagsHub.

## Làm bằng tay (tương đương `run.sh`)

Các mục dưới đây là từng bước mà `run.sh` làm tự động. Dùng khi cần gỡ lỗi.

Code clone vào `/kaggle/working/lrf-research-mss`. Dữ liệu ở `/kaggle/input/datasets/anhkhoacs/musicdb18-hq`. Kết quả lên DagsHub `c1khoa/LRF-Research-MSS`.

## Chuẩn bị một lần

1. **Token DagsHub:** vào dagshub.com, bấm avatar → **Your Settings** → **Tokens**, rồi copy token.
2. **Kaggle Secrets** (không bắt buộc nếu dùng notebook nội bộ đã có token): trong notebook, mở **Add-ons** → **Secrets** → **Add Secret**, đặt Label `DAGSHUB_TOKEN` và Value là token. **Tick ô** để gắn secret vào notebook.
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
| Hình mỗi epoch | `configs/train.yaml` vẽ mỗi epoch (`run.sh` đặt 5 cho run mới), 2 bài (`ANiMAL-Rockshow`, `Actions-One_Minute_Smile`). Thưa hơn: `--set eval.figures.every=5`; đổi bài: `--set "eval.figures.tracks=[ANiMAL-Rockshow]"`; tắt: `--set eval.figures.every=0` |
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
    --models run:stft_erb_gru_s0,run:gammatone_gru_s0,run:lrf_fixed_s0,run:lrf_liquid_s0,run:lrf_if_s0,run:convtasnet_tiny_s0,mixture
# thêm _s1, _s2 của mỗi model khi đã có; report tự gộp theo seed
```

- Kết quả nằm ở `results/main/` (bảng, `report/`, hình) và run `report/main` trên DagsHub (không có audio).
- Lấy file về máy: tab **Output** của notebook, hoặc nén lại:
  ```python
  !cd results && zip -qr /kaggle/working/main.zip main
  ```
