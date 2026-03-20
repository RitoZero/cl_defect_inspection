# src/utils/logger.py
# Logger gọn gàng hơn cho training

import time

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
GRAY   = "\033[90m"


def color_acc(acc):
    """Tô màu accuracy theo mức độ."""
    if acc >= 90:
        return f"{GREEN}{acc:.1f}%{RESET}"
    elif acc >= 70:
        return f"{YELLOW}{acc:.1f}%{RESET}"
    else:
        return f"{RED}{acc:.1f}%{RESET}"


def print_task_header(task_id, class_names):
    print(f"\n{'─'*55}")
    print(f"{BOLD}  Task {task_id + 1}{RESET}  →  {CYAN}{', '.join(class_names)}{RESET}")
    print(f"{'─'*55}")


def print_epoch(epoch, total_epochs, loss, train_acc, val_acc=None):
    bar_len = 20
    filled  = int(bar_len * epoch / total_epochs)
    bar     = "█" * filled + "░" * (bar_len - filled)

    val_str = f"  val {color_acc(val_acc * 100)}" if val_acc is not None else ""
    print(
        f"  [{bar}] {epoch:2d}/{total_epochs}"
        f"  loss {loss:6.4f}"
        f"  train {color_acc(train_acc * 100)}"
        f"{val_str}"
    )


def print_task_result(task_id, accs):
    """In accuracy trên tất cả task đã học sau khi train xong task hiện tại."""
    print(f"\n  {BOLD}Kết quả sau Task {task_id + 1}:{RESET}")
    for i, acc in enumerate(accs):
        arrow = "←" if i == task_id else "  "
        print(f"    Task {i+1} {arrow}  {color_acc(acc)}")


def print_final_summary(acc_matrix):
    """In bảng tóm tắt cuối cùng."""
    print(f"\n{'═'*55}")
    print(f"{BOLD}  Tóm tắt kết quả{RESET}")
    print(f"{'═'*55}")

    num_tasks = len(acc_matrix)

    for i, row in enumerate(acc_matrix):
        accs = "  ".join(color_acc(a) for a in row)
        print(f"  Sau Task {i+1}:  {accs}")

    print(f"{'═'*55}\n")