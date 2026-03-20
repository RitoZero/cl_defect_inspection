# ------------------------------------------
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
# ------------------------------------------
# Modification:
# Added code for l2p implementation
# -- Jaeho Lee, dlwogh9344@khu.ac.kr
# ------------------------------------------
import math
import sys
import os
import datetime
import json
from typing import Iterable
from pathlib import Path

import torch
import numpy as np

from timm.utils import accuracy
from timm.optim import create_optimizer

import utils
from logger import print_task_header, print_epoch, print_task_result, print_final_summary
from evaluate import compute_accuracy_matrix, print_metrics, save_metrics


def train_one_epoch(model: torch.nn.Module, original_model: torch.nn.Module,
                    criterion, data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0,
                    set_training_mode=True, task_id=-1, class_mask=None, args=None):

    model.train(set_training_mode)
    original_model.eval()

    if args.distributed and utils.get_world_size() > 1:
        data_loader.sampler.set_epoch(epoch)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('Lr',   utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('Loss', utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    header = f'Train: Epoch[{epoch+1:{int(math.log10(args.epochs))+1}}/{args.epochs}]'

    for input, target in metric_logger.log_every(data_loader, args.print_freq, header):
        input  = input.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.no_grad():
            if original_model is not None:
                output       = original_model(input)
                cls_features = output['pre_logits']
            else:
                cls_features = None

        output = model(input, task_id=task_id, cls_features=cls_features, train=set_training_mode)
        logits = output['logits']

        if args.train_mask and class_mask is not None:
            mask     = class_mask[task_id]
            not_mask = np.setdiff1d(np.arange(args.nb_classes), mask)
            not_mask = torch.tensor(not_mask, dtype=torch.int64).to(device)
            logits   = logits.index_fill(dim=1, index=not_mask, value=float('-inf'))

        loss = criterion(logits, target)
        if args.pull_constraint and 'reduce_sim' in output:
            loss = loss - args.pull_constraint_coeff * output['reduce_sim']

        acc1, acc5 = accuracy(logits, target, topk=(1, 5))

        if not math.isfinite(loss.item()):
            print("Loss is {}, stopping training".format(loss.item()))
            sys.exit(1)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        torch.cuda.synchronize()
        metric_logger.update(Loss=loss.item())
        metric_logger.update(Lr=optimizer.param_groups[0]["lr"])
        metric_logger.meters['Acc@1'].update(acc1.item(), n=input.shape[0])
        metric_logger.meters['Acc@5'].update(acc5.item(), n=input.shape[0])

    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, original_model: torch.nn.Module, data_loader,
             device, task_id=-1, class_mask=None, args=None):
    criterion = torch.nn.CrossEntropyLoss()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test: [Task {}]'.format(task_id + 1)

    model.eval()
    original_model.eval()

    with torch.no_grad():
        for input, target in metric_logger.log_every(data_loader, args.print_freq, header):
            input  = input.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            if original_model is not None:
                output       = original_model(input)
                cls_features = output['pre_logits']
            else:
                cls_features = None

            output = model(input, task_id=task_id, cls_features=cls_features)
            logits = output['logits']

            if args.task_inc and class_mask is not None:
                mask        = class_mask[task_id]
                mask        = torch.tensor(mask, dtype=torch.int64).to(device)
                logits_mask = torch.ones_like(logits, device=device) * float('-inf')
                logits_mask = logits_mask.index_fill(1, mask, 0.0)
                logits      = logits + logits_mask

            loss       = criterion(logits, target)
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))

            metric_logger.meters['Loss'].update(loss.item())
            metric_logger.meters['Acc@1'].update(acc1.item(), n=input.shape[0])
            metric_logger.meters['Acc@5'].update(acc5.item(), n=input.shape[0])

    metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_till_now(model: torch.nn.Module, original_model: torch.nn.Module, data_loader,
                      device, task_id=-1, class_mask=None, acc_matrix=None, args=None):
    stat_matrix = np.zeros((3, args.num_tasks))

    for i in range(task_id + 1):
        test_stats = evaluate(
            model=model, original_model=original_model,
            data_loader=data_loader[i]['val'],
            device=device, task_id=i, class_mask=class_mask, args=args,
        )
        stat_matrix[0, i] = test_stats['Acc@1']
        stat_matrix[1, i] = test_stats['Acc@5']
        stat_matrix[2, i] = test_stats['Loss']
        acc_matrix[i, task_id] = test_stats['Acc@1']

    return test_stats


def train_and_evaluate(model: torch.nn.Module, model_without_ddp: torch.nn.Module,
                       original_model: torch.nn.Module,
                       criterion, data_loader: Iterable, optimizer: torch.optim.Optimizer,
                       lr_scheduler, device: torch.device,
                       class_mask=None, args=None):

    acc_matrix = np.zeros((args.num_tasks, args.num_tasks))
    timestamp  = datetime.datetime.now().strftime('%Y%m%d_%H%M')

    for task_id in range(args.num_tasks):

        # Transfer prompt params từ task trước
        if args.prompt_pool and args.shared_prompt_pool and task_id > 0:
            prev_start = (task_id - 1) * args.top_k
            prev_end   = task_id * args.top_k
            cur_start  = prev_end
            cur_end    = (task_id + 1) * args.top_k
            if not ((prev_end > args.size) or (cur_end > args.size)):
                with torch.no_grad():
                    model.prompt.prompt.grad.zero_()
                    model.prompt.prompt[cur_start:cur_end] = model.prompt.prompt[prev_start:prev_end]
                    optimizer.param_groups[0]['params'] = model.parameters()

        if args.prompt_pool and args.shared_prompt_key and task_id > 0:
            prev_start = (task_id - 1) * args.top_k
            prev_end   = task_id * args.top_k
            cur_start  = prev_end
            cur_end    = (task_id + 1) * args.top_k
            with torch.no_grad():
                model.prompt.prompt_key.grad.zero_()
                model.prompt.prompt_key[cur_start:cur_end] = model.prompt.prompt_key[prev_start:prev_end]
                optimizer.param_groups[0]['params'] = model.parameters()

        if task_id > 0 and args.reinit_optimizer:
            optimizer = create_optimizer(args, model)

        # Header
        class_names = [str(c) for c in class_mask[task_id]]
        print_task_header(task_id, class_names)

        # Train
        for epoch in range(args.epochs):
            train_stats = train_one_epoch(
                model=model, original_model=original_model, criterion=criterion,
                data_loader=data_loader[task_id]['train'], optimizer=optimizer,
                device=device, epoch=epoch, max_norm=args.clip_grad,
                set_training_mode=True, task_id=task_id, class_mask=class_mask, args=args,
            )
            if lr_scheduler:
                lr_scheduler.step(epoch)

            print_epoch(
                epoch + 1, args.epochs,
                loss=train_stats['Loss'],
                train_acc=train_stats['Acc@1'] / 100,
            )

        # Evaluate
        evaluate_till_now(
            model=model, original_model=original_model, data_loader=data_loader,
            device=device, task_id=task_id, class_mask=class_mask,
            acc_matrix=acc_matrix, args=args,
        )

        # Task result
        accs = [acc_matrix[i, task_id] for i in range(task_id + 1)]
        print_task_result(task_id, accs)

        try:
            import wandb
            if wandb.run is not None:
                wandb.log({
                    f"task_{i+1}_acc_after_task_{task_id+1}": acc_matrix[i, task_id]
                    for i in range(task_id + 1)
                })
        except Exception:
            pass
        
        # Save checkpoint
        if args.output_dir and utils.is_main_process():
            ckpt_dir  = Path(os.path.join(args.output_dir, 'checkpoint'))
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f'task{task_id + 1}_checkpoint.pth'
            state_dict = {
                'model'    : model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch'    : epoch,
                'args'     : args,
            }
            if args.sched is not None and args.sched != 'constant':
                state_dict['lr_scheduler'] = lr_scheduler.state_dict()
            utils.save_on_master(state_dict, ckpt_path)

        # Log stats
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch}
        if args.output_dir and utils.is_main_process():
            log_path = os.path.join(args.output_dir, f'log_{timestamp}.txt')
            with open(log_path, 'a') as f:
                f.write(json.dumps(log_stats) + '\n')

    # ==================== FINAL SUMMARY ====================
    acc_list = [[acc_matrix[j, i] for j in range(i + 1)] for i in range(args.num_tasks)]
    print_final_summary(acc_list)

    # Tính và lưu metrics
    metrics = compute_accuracy_matrix(acc_matrix)
    print_metrics(metrics)

    if args.output_dir and utils.is_main_process():
        metrics_path = os.path.join(args.output_dir, f'metrics_{timestamp}.json')
        save_metrics(metrics, metrics_path)
        
    # Log lên wandb
    try:
        import wandb
        if wandb.run is not None:
            wandb.log({
                "avg_accuracy" : metrics["avg_accuracy"],
                "forgetting"   : metrics["forgetting"],
                "bwt"          : metrics["bwt"],
                **{f"task_{k+1}_acc": v
                    for k, v in enumerate(metrics["acc_matrix"][-1])}
            })
            wandb.finish()
    except Exception:
        pass
    