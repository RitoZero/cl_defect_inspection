# RUNBOOK.md
# Tất cả lệnh cần thiết để chạy project

# Paper L2P train với batch=256, lr=0.03. Tôi dùng batch=32 — nhỏ hơn 8 lần. Nếu giữ nguyên lr=0.03 với batch nhỏ hơn thì gradient update quá lớn so với lượng data mỗi batch → không ổn định.
---

## 1. Cài đặt môi trường

```bash
# Tạo môi trường conda
conda create -n cl_defect python=3.10 -y
conda activate cl_defect

# Cài đặt thư viện
pip install -r requirements.txt

# Kiểm tra CUDA
python -c "import torch; print(torch.cuda.is_available())"
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

---

## 2. Chạy trên VS Code (Local)

```bash
# Kích hoạt môi trường
conda activate cl_defect

# Di chuyển vào project
cd D:\StudySphere\Scholar\cl_defect_inspection

# Chạy L2P (default config)
python main.py neu_det_l2p --data-path "./data/NEU-DET" --device cuda

# Chạy L2P với custom hyperparameters
python main.py neu_det_l2p --data-path "./data/NEU-DET" --device cuda ^
  --size 30 --top_k 3 --length 5 ^
  --pull_constraint_coeff 0.1 ^
  --epochs 20 --lr 0.03 --batch-size 32 ^
  --output_dir "./output/run_s30_k3_e20"

# Chạy Fine-tune baseline (không CL)
python scripts/finetune_baseline.py

# Chỉ eval (dùng checkpoint đã lưu)
python main.py neu_det_l2p --data-path "./data/NEU-DET" --device cuda --eval
```

---

## 3. Chạy trên Google Colab

```python
# Cell 1 — Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Cell 2 — Cài thư viện
!pip install timm==0.6.12 -q

# Cell 3 — Kiểm tra file tồn tại
import os
base = '/content/drive/MyDrive/CL/Colab Notebooks/cl_defect_inspection'
print(os.path.exists(f'{base}/main.py'))
print(os.path.exists(f'{base}/configs/neu_det_l2p.py'))

# Cell 4 — Chạy L2P (thay đổi thông số ở đây)
base = '/content/drive/MyDrive/CL/Colab Notebooks/cl_defect_inspection'

SIZE    = 30     # số prompt trong pool
TOP_K   = 3      # chọn K prompt gần nhất
LENGTH  = 5      # số token mỗi prompt
COEFF   = 0.1    # trọng số key matching loss
EPOCHS  = 20     # epoch mỗi task
LR      = 0.03   # learning rate
BS      = 32     # batch size

PYTHONPATH = f"{base}/src/models:{base}/src/strategies:{base}/src/utils:{base}/src/datasets:{base}/configs"
OUTPUT_DIR = f"{base}/output/run_s{SIZE}_k{TOP_K}_l{LENGTH}_c{COEFF}_e{EPOCHS}"

%cd "{base}"
!PYTHONPATH="{PYTHONPATH}" python main.py neu_det_l2p \
  --data-path "./data/NEU-DET" \
  --size {SIZE} --top_k {TOP_K} --length {LENGTH} \
  --pull_constraint_coeff {COEFF} \
  --epochs {EPOCHS} --lr {LR} --batch-size {BS} \
  --output_dir "{OUTPUT_DIR}"

# Cell 5 — Chạy Fine-tune baseline
!PYTHONPATH="{PYTHONPATH}" python scripts/finetune_baseline.py
```

---

## 4. Ablation study — các config đã chạy

| Run                |  Size  | Top-K | Length | Coeff |  LR   | Avg Acc | Forgetting |
| :----------------- | :----: | :---: | :----: | :---: | :---: | :-----: | :--------: |
| baseline           |   10   |   5   |   5    |  0.1  | 0.03  |  78.6%  |   49.2%    |
| **run_s30_k3**     | **30** | **3** |   5    |  0.1  | 0.03  |  78.6%  |   49.2%    |
| **run_s30_k3_l10** | **30** | **3** | **10** |  0.1  | 0.03  | *70.6%* |  *58.3%*   |
| *finetune*         |   —    |   —   |   —    |   —   | 3e-4  |  **?**  | **~100%**  |

---

## 5. Cấu trúc output

```
output/
    run_s30_k3_e20/
        checkpoint/
            task1_checkpoint.pth
            task2_checkpoint.pth
            task3_checkpoint.pth
    finetune_baseline/
        metrics.json
```
