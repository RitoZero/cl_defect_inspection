# config.py
# Tất cả hyperparameters tập trung tại đây
# Only fix the hyperparameters in this file, do not change the code in other files

# ==================== DATASET ====================
import os
if os.path.exists("/content/drive"):
    DATA_ROOT = "/content/drive/MyDrive/Colab Notebooks/CL/cl_defect_inspection/data/NEU-DET"
else:
    DATA_ROOT = r"D:\StudySphere\Scholar\cl_defect_inspection\data\NEU-DET"
NUM_CLASSES = 6 # Tổng số lớp trong NEU-DET
CLASS_NAMES = [
    "crazing", #0
    "inclusion", #1
    "patches", #2
    "pitted_surface", #3
    "rolled-in_scale", #4
    "scratches", #5
]

# Chia thành 3 task, mỗi task gồm 2 class
TASK_SPLIT = [
    [0, 1], # Task 1: crazing, inclusion
    [2, 3], # Task 2: patches, pitted
    [4, 5], # Task 3: rolled, scratches
]
NUM_TASKS = len(TASK_SPLIT)

# ==================== SYSTEM ====================
DEVICE = "cuda" # 'cuda' hoặc 'cpu', tùy vào cấu hình máy tính
SEED = 42 # Random seed để đảm bảo tính tái lập của kết quả
NUM_WORKERS = 4 # Số worker cho DataLoader, có thể điều chỉnh tùy vào CPU của bạn
IMAGE_SIZE  = 224 # Kích thước ảnh đầu vào cho ViT (224 là chuẩn cho ViT base)
BATCH_SIZE  = 32  # Batch size, giảm xuống 16 nếu gặp OOM
VIT_MODEL = "vit_base_patch16_224" # ViT model, có thể thay bằng "vit_tiny_patch16_224" hoặc "vit_small_patch16_224" nếu muốn model nhẹ hơn