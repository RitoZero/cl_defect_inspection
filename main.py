# main.py
# Entry point cho NEU-DET L2P

import sys
import os
import argparse
import datetime
import random
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")

# ==================== PATH SETUP ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'models'))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'strategies'))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'utils'))
sys.path.insert(0, os.path.join(BASE_DIR, 'src', 'datasets'))
sys.path.insert(0, os.path.join(BASE_DIR, 'configs'))

from timm.models import create_model
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer

from engine import train_and_evaluate
import models
import utils
from dataset import split_into_tasks
from evaluate import compute_accuracy_matrix, print_metrics, save_metrics


# ==================== DATASET ====================

def build_neu_dataloader(args):
    """Tạo dataloader cho NEU-DET từ dataset.py."""
    tasks = split_into_tasks(root=args.data_path)

    data_loader = []
    for task in tasks:
        data_loader.append({
            'train': task['train_loader'],
            'val':   task['val_loader'],
        })

    class_mask = [task['class_ids'] for task in tasks]
    return data_loader, class_mask


# ==================== MAIN ====================

def main(args):
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cudnn.benchmark = True

    # Auto generate output_dir nếu dùng default
    if args.output_dir == './output':
        args.output_dir = (
            f"./output/run"
            f"1_s{args.size}"
            f"_k{args.top_k}"
            f"_l{args.length}"
            f"_c{args.pull_constraint_coeff}"
            f"_e{args.epochs}"
            f"_lr{args.lr}"
        )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Dataset
    data_loader, class_mask = build_neu_dataloader(args)

    # Original model — frozen hoàn toàn, extract query
    print(f"\nLoading ViT backbone: {args.model}")
    original_model = create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.nb_classes,
    )
    for p in original_model.parameters():
        p.requires_grad = False
    original_model.to(device)

    # L2P model — có Prompt Pool
    model = create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.nb_classes,
        prompt_length=args.length,
        embedding_key=args.embedding_key,
        prompt_init=args.prompt_key_init,
        prompt_pool=args.prompt_pool,
        prompt_key=args.prompt_key,
        pool_size=args.size,
        top_k=args.top_k,
        batchwise_prompt=args.batchwise_prompt,
        prompt_key_init=args.prompt_key_init,
        head_type=args.head_type,
        use_prompt_mask=args.use_prompt_mask,
    )

    '''
    # Freeze backbone
    if args.freeze:
        for n, p in model.named_parameters():
            if n.startswith(tuple(args.freeze)):
                p.requires_grad = False

    model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params : {n_params:,}")
    print(f"Tasks            : {args.num_tasks}")
    print(f"Epochs / task    : {args.epochs}")
    print(f"Pool size        : {args.size}  |  Top-K: {args.top_k}")
    print(f"Output dir       : {args.output_dir}\n")
    '''
    # ==================== CẬP NHẬT: FREEZE BACKBONE ====================
    if args.freeze:
        # 1. Default Deny: Đóng băng toàn bộ mạng (ViT Backbone)
        for p in model.parameters():
            p.requires_grad = False
            
        # 2. Whitelist: Chỉ cấp quyền cập nhật cho Prompt và Classifier Head
        for n, p in model.named_parameters():
            if 'prompt' in n.lower() or 'head' in n.lower():
                p.requires_grad = True

    model.to(device)

    # Đếm số lượng tham số đang được huấn luyện
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 3. DEBUG CHUẨN ĐOÁN: In ra chính xác những layer nào đang học
    print("\n[DEBUG] DANH SÁCH CÁC LAYER ĐANG ĐƯỢC HUẤN LUYỆN:")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(f"  + {n}")
    print("====================================================\n")
    # ==================================================================
    
    # Log thông số như cũ
    print(f"Trainable params : {n_params:,}")
    print(f"Tasks            : {args.num_tasks}")
    print(f"Epochs / task    : {args.epochs}")
    print(f"Pool size        : {args.size}  |  Top-K: {args.top_k}")
    print(f"Output dir       : {args.output_dir}\n")
    # ===================================================================

    # Optimizer & scheduler
    if args.unscale_lr:
        global_batch_size = args.batch_size
    else:
        global_batch_size = args.batch_size * args.world_size
    args.lr = args.lr * global_batch_size / 256.0

    optimizer    = create_optimizer(args, model)
    lr_scheduler = create_scheduler(args, optimizer)[0] if args.sched != 'constant' else None
    criterion    = torch.nn.CrossEntropyLoss().to(device)

    # Khởi tạo wandb
    import wandb
    wandb.init(
        project = "cl_defect_inspection",
        name    = os.path.basename(args.output_dir),
        config  = {
            "model"     : args.model,
            "pool_size" : args.size,
            "top_k"     : args.top_k,
            "length"    : args.length,
            "coeff"     : args.pull_constraint_coeff,
            "epochs"    : args.epochs,
            "lr"        : args.lr,
            "batch_size": args.batch_size,
            "num_tasks" : args.num_tasks,
        }
    )

    # ==================== EVAL ONLY MODE ====================
    if args.eval:
        print("Eval mode — loading checkpoints...")
        acc_matrix = np.zeros((args.num_tasks, args.num_tasks))
        from engine import evaluate_till_now
        for task_id in range(args.num_tasks):
            ckpt_path = os.path.join(args.output_dir, f'checkpoint/task{task_id+1}_checkpoint.pth')
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt['model'])
                print(f"  Loaded task {task_id+1} checkpoint")
            else:
                print(f"  No checkpoint for task {task_id+1}")
                continue
            evaluate_till_now(model, original_model, data_loader, device,
                              task_id, class_mask, acc_matrix, args)
        metrics = compute_accuracy_matrix(acc_matrix)
        print_metrics(metrics)
        save_metrics(metrics, os.path.join(args.output_dir, 'eval_metrics.json'))
        return

    # ==================== TRAIN ====================
    start_time = time.time()

    train_and_evaluate(
        model, model, original_model,
        criterion, data_loader, optimizer, lr_scheduler,
        device, class_mask, args
    )

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f"Total training time: {total_time}")


# ==================== ENTRY POINT ====================

if __name__ == '__main__':
    parser = argparse.ArgumentParser('L2P NEU-DET')

    subparser = parser.add_subparsers(dest='subparser_name')
    from neu_det_l2p import get_args_parser
    config_parser = subparser.add_parser('neu_det_l2p')
    get_args_parser(config_parser)

    args = parser.parse_args()
    if args.subparser_name is None:
        args = parser.parse_args(['neu_det_l2p'])

    main(args)