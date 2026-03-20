# src/utils/evaluate.py
# Tính các metrics đánh giá Continual Learning

import numpy as np


def compute_accuracy_matrix(acc_matrix: np.ndarray) -> dict:
    """
    Nhận acc_matrix shape (num_tasks, num_tasks).
    acc_matrix[i][j] = accuracy trên task i sau khi train xong task j.

    Returns dict chứa tất cả metrics.
    """
    num_tasks = acc_matrix.shape[0]

    # Last column — accuracy sau task cuối
    last_col = acc_matrix[:, num_tasks - 1]  # ← sửa từ last_row thành last_col
    avg_acc  = float(np.mean(last_col))

    if num_tasks > 1:
        diagonal = np.diag(acc_matrix)
        bwt = float(np.mean(
            [acc_matrix[j, num_tasks - 1] - diagonal[j] for j in range(num_tasks - 1)]
        ))
        fm = float(np.mean(
            [np.max(acc_matrix[j, :]) - acc_matrix[j, num_tasks - 1]
             for j in range(num_tasks - 1)]
        ))
    else:
        bwt = 0.0
        fm  = 0.0

    per_task_acc = {
        f"task_{j+1}": float(acc_matrix[j, num_tasks - 1])
        for j in range(num_tasks)
    }

    return {
        "avg_accuracy" : round(avg_acc, 4),
        "forgetting"   : round(fm, 4),
        "bwt"          : round(bwt, 4),
        "per_task_acc" : per_task_acc,
        "acc_matrix"   : acc_matrix.tolist(),
    }

def print_metrics(metrics: dict):
    """In kết quả đẹp ra terminal."""
    BOLD  = "\033[1m"
    GREEN = "\033[92m"
    RED   = "\033[91m"
    RESET = "\033[0m"

    print(f"\n{'═'*50}")
    print(f"{BOLD}  Evaluation Metrics{RESET}")
    print(f"{'═'*50}")
    print(f"  Average Accuracy : {GREEN}{metrics['avg_accuracy']:.2f}%{RESET}")
    print(f"  Forgetting (FM)  : {RED}{metrics['forgetting']:.2f}%{RESET}")
    print(f"  Backward Transfer: {RED}{metrics['bwt']:.2f}{RESET}")
    print(f"{'═'*50}\n")

def save_metrics(metrics: dict, output_path: str):
    """Lưu metrics ra file JSON."""
    import json, os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved → {output_path}")