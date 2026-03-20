# scripts/finetune_baseline.py
# Baseline: Fine-tune ViT thẳng qua từng task, KHÔNG có CL strategy
# Mục đích: thấy Catastrophic Forgetting tệ nhất có thể xảy ra
# So sánh với L2P để thấy L2P cải thiện được bao nhiêu

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import timm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'datasets'))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'utils'))
sys.path.insert(0, os.path.join(BASE_DIR, 'configs'))

from dataset import split_into_tasks
from logger import print_task_header, print_epoch, print_task_result, print_final_summary
from evaluate import compute_accuracy_matrix, print_metrics, save_metrics
import config


# ==================== CONFIG ====================

EPOCHS  = 20
LR      = 3e-4
DEVICE  = config.DEVICE


# ==================== MODEL ====================

def build_model(num_classes):
    """ViT pretrained, KHÔNG frozen — toàn bộ model được train."""
    model = timm.create_model(
        config.VIT_MODEL,
        pretrained=True,
        num_classes=num_classes,
    )
    return model


# ==================== TRAIN ONE EPOCH ====================

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss    = 0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss    += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, total_correct / total_samples


# ==================== EVALUATE ====================

def evaluate_task(model, loader, device):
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

    return total_correct / total_samples * 100


# ==================== MAIN ====================

def main():
    device = torch.device(DEVICE)
    tasks  = split_into_tasks()

    # Model bắt đầu với 0 class, mở rộng dần
    model      = None
    num_classes = 0
    acc_matrix  = np.zeros((len(tasks), len(tasks)))

    for task in tasks:
        task_id   = task['task_id']
        class_ids = task['class_ids']
        num_new   = len(class_ids)

        # Mở rộng head hoặc tạo model mới cho task đầu tiên
        num_classes += num_new

        old_model = model
        model     = build_model(num_classes).to(device)

        # Copy weight cũ vào model mới (giữ head cũ)
        if old_model is not None:
            with torch.no_grad():
                # Copy toàn bộ backbone
                old_state = old_model.state_dict()
                new_state = model.state_dict()
                for k in new_state:
                    if k in old_state and new_state[k].shape == old_state[k].shape:
                        new_state[k] = old_state[k]
                model.load_state_dict(new_state)

        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        criterion = nn.CrossEntropyLoss()

        class_names = [config.CLASS_NAMES[i] for i in class_ids]
        print_task_header(task_id, class_names)

        # Train
        for epoch in range(EPOCHS):
            loss, train_acc = train_one_epoch(
                model, task['train_loader'], optimizer, criterion, device
            )
            print_epoch(epoch + 1, EPOCHS, loss=loss, train_acc=train_acc)

        # Evaluate tất cả task đã học
        for prev_task in tasks[:task_id + 1]:
            acc = evaluate_task(model, prev_task['val_loader'], device)
            acc_matrix[prev_task['task_id'], task_id] = acc

        accs = [acc_matrix[i, task_id] for i in range(task_id + 1)]
        print_task_result(task_id, accs)

    # Final summary
    acc_list = [[acc_matrix[j, i] for j in range(i + 1)] for i in range(len(tasks))]
    print_final_summary(acc_list)

    metrics = compute_accuracy_matrix(acc_matrix)
    print_metrics(metrics)
    save_metrics(metrics, os.path.join(BASE_DIR, 'output', 'finetune_baseline', 'metrics.json'))


if __name__ == '__main__':
    main()