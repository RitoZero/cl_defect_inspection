# src/strategies/train.py
# Vòng lặp train Class-Incremental Learning qua từng task

import os
import sys
import torch
import torch.nn as nn

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "configs"))
import config

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.models.vision_transformer import L2PModel


# ==================== TRAIN MỘT EPOCH ====================

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Train model qua 1 epoch.

    Returns:
        avg_loss : float — loss trung bình của epoch
        accuracy : float — accuracy trên tập train
    """
    model.train()
    total_loss    = 0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Classification loss
        logits   = model(images)
        cls_loss = criterion(logits, labels)

        # Key diversity loss — buộc prompt pool học key riêng cho từng task
        query      = model.backbone.get_query(images)
        query_norm = nn.functional.normalize(query, dim=-1)
        keys_norm  = nn.functional.normalize(model.prompt_pool.keys, dim=-1)
        sim        = query_norm @ keys_norm.T
        key_loss   = -sim.topk(config.TOP_K, dim=-1).values.mean()

        # Tổng loss
        loss = cls_loss + 0.1 * key_loss

        loss.backward()
        optimizer.step()

        total_loss    += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


# ==================== TRAIN MỘT TASK ====================

def train_one_task(model, task, device):
    """
    Train model trên một task cụ thể.

    Args:
        model  : L2PModel
        task   : dict từ split_into_tasks() — có task_id, class_ids, train_loader, val_loader
        device : "cuda" hoặc "cpu"

    Returns:
        val_accuracy : float — accuracy trên val set sau khi train xong task này
    """
    task_id    = task["task_id"]
    class_ids  = task["class_ids"]
    num_new    = len(class_ids)

    print(f"\n{'='*50}")
    print(f"Bắt đầu Task {task_id + 1} — classes: {[config.CLASS_NAMES[i] for i in class_ids]}")
    print(f"{'='*50}")

    # Mở rộng head cho class mới
    model.expand_head(num_new_classes=num_new)
    model = model.to(device)

    # Chỉ train Prompt Pool và Classification Head — không train backbone
    trainable_params = list(model.prompt_pool.parameters()) + \
                       list(model.head.parameters())

    optimizer = torch.optim.Adam(
        trainable_params,
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()

    train_loader = task["train_loader"]
    val_loader   = task["val_loader"]

    best_val_acc = 0.0

    for epoch in range(config.EPOCHS_PER_TASK):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val_acc = evaluate_task(model, val_loader, device)

        print(f"Epoch [{epoch+1:2d}/{config.EPOCHS_PER_TASK}] "
              f"loss={train_loss:.4f} | train_acc={train_acc:.3f} | val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc

    _freeze_used_keys(model, task["train_loader"], device)
    return best_val_acc

def _freeze_used_keys(model, loader, device):
    """
    Tìm keys được dùng nhiều nhất trong task vừa train
    và đánh dấu để không update trong task tiếp theo.
    """
    model.eval()
    key_usage = torch.zeros(config.POOL_SIZE).to(device)

    with torch.no_grad():
        for images, _ in loader:
            images     = images.to(device)
            query      = model.backbone.get_query(images)
            query_norm = torch.nn.functional.normalize(query, dim=-1)
            keys_norm  = torch.nn.functional.normalize(
                             model.prompt_pool.keys, dim=-1)
            sim        = query_norm @ keys_norm.T        # [B, pool_size]
            topk_idx   = sim.topk(config.TOP_K, dim=-1).indices
            for idx in topk_idx.view(-1):
                key_usage[idx] += 1

    # Freeze top-K keys được dùng nhiều nhất
    topk_used = key_usage.topk(config.TOP_K).indices
    for idx in topk_used:
        model.prompt_pool.keys.grad = None
        model.prompt_pool.keys.data[idx] = \
            model.prompt_pool.keys.data[idx].detach()

    # Đăng ký hook để block gradient cho các key đã freeze
    if not hasattr(model.prompt_pool, '_frozen_key_ids'):
        model.prompt_pool._frozen_key_ids = set()
    model.prompt_pool._frozen_key_ids.update(topk_used.tolist())

    def freeze_hook(grad):
        grad = grad.clone()
        for idx in model.prompt_pool._frozen_key_ids:
            grad[idx] = 0
        return grad

    # Xóa hook cũ nếu có, đăng ký hook mới
    if hasattr(model.prompt_pool, '_key_hook'):
        model.prompt_pool._key_hook.remove()
    model.prompt_pool._key_hook = \
        model.prompt_pool.keys.register_hook(freeze_hook)

    print(f"Frozen keys: {sorted(model.prompt_pool._frozen_key_ids)}")
    
    
# ==================== EVAL MỘT TASK ====================

def evaluate_task(model, loader, device):
    """
    Đánh giá accuracy trên một DataLoader.

    Returns:
        accuracy : float
    """
    model.eval()
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += images.size(0)

    return total_correct / total_samples


# ==================== TRAIN CONTINUAL ====================

def train_continual(model, tasks, device):
    """
    Vòng lặp train chính — train tuần tự qua từng task.
    Sau mỗi task, test accuracy trên TẤT CẢ task đã học.

    Args:
        model  : L2PModel
        tasks  : list of dict từ split_into_tasks()
        device : "cuda" hoặc "cpu"

    Returns:
        acc_matrix : list[list[float]]
            acc_matrix[i][j] = accuracy trên task j sau khi học xong task i
            Dùng để tính BWT và Forgetting Measure
    """
    acc_matrix = []  # acc_matrix[i][j]

    for task in tasks:
        # Train task hiện tại
        train_one_task(model, task, device)

        # Sau khi train xong, test trên tất cả task đã học
        row = []
        print(f"\nKết quả sau Task {task['task_id'] + 1}:")

        for prev_task in tasks[:task["task_id"] + 1]:
            acc = evaluate_task(model, prev_task["val_loader"], device)
            row.append(acc)
            print(f"  Task {prev_task['task_id'] + 1}: {acc:.3f}")

        acc_matrix.append(row)

    return acc_matrix


# ==================== QUICK TEST ====================

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from datasets.dataset import split_into_tasks

    device = config.DEVICE
    tasks  = split_into_tasks()
    model  = L2PModel()

    acc_matrix = train_continual(model, tasks, device)

    print("\n===== ACCURACY MATRIX =====")
    for i, row in enumerate(acc_matrix):
        print(f"Sau Task {i+1}: {[f'{a:.3f}' for a in row]}")