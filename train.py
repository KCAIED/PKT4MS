#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import datetime
import gc
import os
import pickle
import random
import time
import json

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.autograd import Variable
from torch.optim import lr_scheduler

from metrics import ZPDKTLoss
from models import ZPDKT
from process import my_load_dataset


def setup_device(device_str):
    """设置设备并返回设备对象"""
    if device_str.startswith('cuda'):
        if not torch.cuda.is_available():
            print(f"Warning: {device_str} is not available, using CPU instead")
            return torch.device('cpu')
        # 检查指定的GPU是否可用
        device_id = int(device_str.split(':')[1]) if ':' in device_str else 0
        if device_id >= torch.cuda.device_count():
            print(f"Warning: GPU {device_id} is not available, using GPU 0 instead")
            device_id = 0
        device = torch.device(f'cuda:{device_id}')
        print(f"Using GPU: {device}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def setup_directories(args, model_file_name):
    """设置保存目录和文件路径"""
    log = None
    save_dir = args.save_dir
    
    if args.save_dir:
        exp_counter = 0
        now = datetime.datetime.now()
        timestamp = now.strftime('%Y%m%d_%H%M%S')
        save_dir = os.path.join(args.save_dir, f'exp{model_file_name}_{timestamp}')
        
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        meta_file = os.path.join(save_dir, 'metadata.pkl')
        model_file = os.path.join(save_dir, f'{model_file_name}.pt')
        optimizer_file = os.path.join(save_dir, f'{model_file_name}-Optimizer.pt')
        scheduler_file = os.path.join(save_dir, f'{model_file_name}-Scheduler.pt')
        log_file = os.path.join(save_dir, 'log.txt')
        log = open(log_file, 'w')
        
        pickle.dump({'args': args}, open(meta_file, "wb"))
    else:
        print("WARNING: No save_dir provided! Testing (within this script) will throw an error.")
        model_file = None
        optimizer_file = None
        scheduler_file = None
        log_file = None
    
    return save_dir, model_file, optimizer_file, scheduler_file, log_file, log


def train(model, kt_loss, optimizer, scheduler, train_loader, valid_loader, 
          args, device, epoch, best_val_auc, f, log, model_file, optimizer_file, scheduler_file):
    """训练函数（一轮：边训练、边验证）"""
    t = time.time()
    loss_train = []
    kt_train = []
    auc_train = []
    acc_train = []
    model.train()

    for batch_idx, (students, features, answers, difficultys, first_actions, final_answers, 
                    attempt_counts, hint_counts, all_times, iterations) in enumerate(train_loader):
        
        time_start = time.time()
        
        # 移动数据到设备
        features = features.to(device)
        difficultys = difficultys.to(device)
        answers = answers.to(device)
        first_actions = first_actions.to(device)
        final_answers = final_answers.to(device)
        attempt_counts = attempt_counts.to(device)
        hint_counts = hint_counts.to(device)
        all_times = all_times.to(device)
        iterations = iterations.to(device)
    
        pred_res, action_res, final_res = model(features, difficultys, answers, first_actions, final_answers, 
                attempt_counts, hint_counts, all_times, iterations)

        # answers [batch_size, seq_len]
        loss_kt, auc, acc = kt_loss(answers, first_actions, final_answers, pred_res, action_res, final_res)
        loss = loss_kt
        kt_train.append(float(loss_kt.cpu().detach().numpy()))
        if auc != -1 and acc != -1:
            auc_train.append(auc)
            acc_train.append(acc)

        print('batch idx: ', batch_idx, 'loss kt: ', loss_kt.item(), 'auc: ', auc, 'acc: ', acc, end=' ')
        
        loss_train.append(float(loss.cpu().detach().numpy()))
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 裁剪梯度
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        del loss
        print('cost time: ', str(time.time() - time_start))

    loss_val = []
    kt_val = []
    auc_val = []
    acc_val = []

    model.eval()
    with torch.no_grad():  # 验证集 无需反向传播
        for batch_idx, (students, features, answers, difficultys, first_actions, final_answers, 
                    attempt_counts, hint_counts, all_times, iterations) in enumerate(valid_loader):
            
            # 移动数据到设备
            features = features.to(device)
            difficultys = difficultys.to(device)
            answers = answers.to(device)
            first_actions = first_actions.to(device)
            final_answers = final_answers.to(device)
            attempt_counts = attempt_counts.to(device)
            hint_counts = hint_counts.to(device)
            all_times = all_times.to(device)
            iterations = iterations.to(device)

            pred_res, action_res, final_res = model(features, difficultys, answers, first_actions, final_answers, 
                attempt_counts, hint_counts, all_times, iterations)

            # answers [batch_size, seq_len]
            loss_kt, auc, acc = kt_loss(answers, first_actions, final_answers, pred_res, action_res, final_res)
            loss_kt = float(loss_kt.cpu().detach().numpy())
            kt_val.append(loss_kt)
            if auc != -1 and acc != -1:
                auc_val.append(auc)
                acc_val.append(acc)

            loss = loss_kt
            loss_val.append(loss)
            del loss
    
    # 计算平均值
    avg_loss_train = np.mean(loss_train) if loss_train else 0
    avg_auc_train = np.mean(auc_train) if auc_train else 0
    avg_acc_train = np.mean(acc_train) if acc_train else 0
    avg_loss_val = np.mean(loss_val) if loss_val else 0
    avg_auc_val = np.mean(auc_val) if auc_val else 0
    avg_acc_val = np.mean(acc_val) if acc_val else 0
    
    f.write('Epoch: {:04d} '.format(epoch) +
              'loss_train: {:.10f} '.format(avg_loss_train) +
              'auc_train: {:.10f} '.format(avg_auc_train) +
              'acc_train: {:.10f} '.format(avg_acc_train) +
              'loss_val: {:.10f} '.format(avg_loss_val) +
              'auc_val: {:.10f} '.format(avg_auc_val) +
              'acc_val: {:.10f} '.format(avg_acc_val) +
              'time: {:.4f}s'.format(time.time() - t) + '\n')
    print('Epoch: {:04d}'.format(epoch),
          'loss_train: {:.10f}'.format(avg_loss_train),
          'auc_train: {:.10f}'.format(avg_auc_train),
          'acc_train: {:.10f}'.format(avg_acc_train),
          'loss_val: {:.10f}'.format(avg_loss_val),
          'auc_val: {:.10f}'.format(avg_auc_val),
          'acc_val: {:.10f}'.format(avg_acc_val),
          'time: {:.4f}s'.format(time.time() - t))
    
    if args.save_dir and avg_auc_val > best_val_auc:
        print('Best model so far, saving...')
        torch.save(model.state_dict(), model_file)
        torch.save(optimizer.state_dict(), optimizer_file)
        torch.save(scheduler.state_dict(), scheduler_file)

        print('Epoch: {:04d}'.format(epoch),
              'loss_train: {:.10f}'.format(avg_loss_train),
              'auc_train: {:.10f}'.format(avg_auc_train),
              'acc_train: {:.10f}'.format(avg_acc_train),
              'loss_val: {:.10f}'.format(avg_loss_val),
              'auc_val: {:.10f}'.format(avg_auc_val),
              'acc_val: {:.10f}'.format(avg_acc_val),
              'time: {:.4f}s'.format(time.time() - t), file=log)
        log.flush()
    
    res = avg_auc_val
    del loss_train, auc_train, acc_train, loss_val, auc_val, acc_val
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    return res


def test(model, kt_loss, valid_loader, args, device, model_file, log=None):
    """测试函数（把已经训练完的模型，在测试集上测试）"""
    loss_test = []
    kt_test = []
    auc_test = []
    acc_test = []
    
    model.eval()
    model.load_state_dict(torch.load(model_file))
    
    with torch.no_grad():
        for batch_idx, (students, features, answers, difficultys, first_actions, final_answers, 
                    attempt_counts, hint_counts, all_times, iterations) in enumerate(valid_loader):
            
            # 移动数据到设备
            features = features.to(device)
            difficultys = difficultys.to(device)
            answers = answers.to(device)
            first_actions = first_actions.to(device)
            final_answers = final_answers.to(device)
            attempt_counts = attempt_counts.to(device)
            hint_counts = hint_counts.to(device)
            all_times = all_times.to(device)
            iterations = iterations.to(device)
           
            pred_res, action_res, final_res = model(features, difficultys, answers, first_actions, final_answers, 
                attempt_counts, hint_counts, all_times, iterations)
            
            loss_kt, auc, acc = kt_loss(answers, first_actions, final_answers, pred_res, action_res, final_res)
            loss_kt = float(loss_kt.cpu().detach().numpy())
            if auc != -1 and acc != -1:
                auc_test.append(auc)
                acc_test.append(acc)
            kt_test.append(loss_kt)
            loss_test.append(loss_kt)
    
    # 计算平均值
    avg_loss_test = np.mean(loss_test) if loss_test else 0
    avg_auc_test = np.mean(auc_test) if auc_test else 0
    avg_acc_test = np.mean(acc_test) if acc_test else 0
    
    print('--------------------------------')
    print('--------Testing-----------------')
    print('--------------------------------')
    print('loss_test: {:.10f}'.format(avg_loss_test),
          'auc_test: {:.10f}'.format(avg_auc_test),
          'acc_test: {:.10f}'.format(avg_acc_test))
    
    if log is not None:
        print('--------------------------------', file=log)
        print('--------Testing-----------------', file=log)
        print('--------------------------------', file=log)
        print('loss_test: {:.10f}'.format(avg_loss_test),
              'auc_test: {:.10f}'.format(avg_auc_test),
              'acc_test: {:.10f}'.format(avg_acc_test), file=log)
        log.flush()
    
    del loss_test, auc_test, acc_test
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='ZPDKT Training Script')
    parser.add_argument('--device', type=str, default='cuda:2', 
                       help='Device to use for training (e.g., cuda:0, cuda:1, cpu)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--data-file', type=str, default='Algebra05', help='Name of input data file.')
    
    parser.add_argument('--save-dir', type=str, default='logs',
                       help='Where to save the trained model, leave empty to not save anything.')
    parser.add_argument('--load-dir', type=str, default='',
                       help='Where to load the trained model if finetunning. Leave empty to train from scratch')
    
    parser.add_argument('--model', type=str, default='ZPDKT', help='Model type to use.')
    parser.add_argument('--hidden-dim', type=int, default=128, help='Dimension of hidden knowledge states.')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate (1 - keep probability).')
    parser.add_argument('--bias', type=bool, default=True, help='Whether to add bias for neural network layers.')
    parser.add_argument('--head', type=int, default=2, help='the head of GAT')
    parser.add_argument('--difficulty-level', type=int, default=50, help='Number of Difficulty Level.')
    parser.add_argument('--k1', type=float, default=0.50, help='The weight of extra_loss.')
    parser.add_argument('--k2', type=float, default=0.02, help='The weight of extra_loss.')
    parser.add_argument('--theta', type=float, default=0.9, help='How to generate graph')
    
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train.')
    parser.add_argument('--batch-size', type=int, default=128, help='Number of samples per batch.')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='The ratio of training samples in a dataset.')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='The ratio of validation samples in a dataset.')
    parser.add_argument('--shuffle', type=bool, default=True, help='Whether to shuffle the dataset or not.')
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate.')
    parser.add_argument('--lr-decay', type=int, default=200, help='After how epochs to decay LR by a factor of gamma.')
    parser.add_argument('--gamma', type=float, default=1.0, help='LR decay factor.')
    parser.add_argument('--test', type=bool, default=False, help='Whether to test for existed model.')
    parser.add_argument('--test-model-dir', type=str, default='logs/expZPDKT', help='Existed model file dir.')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # 设置设备
    device = setup_device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    
    # 设置目录和文件
    save_dir, model_file, optimizer_file, scheduler_file, log_file, log = setup_directories(args, args.model)
    
    # 加载数据集
    print("Loading dataset...")
    student_num, concept_num, max_concept, max_attempt_count, max_hint_count, \
        base_all_time, all_time_num, base_iteration, iteration_num, \
            train_loader, valid_loader, test_loader, graph = my_load_dataset(
                args.data_file, args.batch_size, args.theta,
                train_ratio=args.train_ratio, val_ratio=args.val_ratio, difficulty_level=args.difficulty_level,
                shuffle=args.shuffle)
    
    args.student_num = student_num
    args.concept_num = concept_num
    args.max_concept = max_concept
    args.max_attempt_count = max_attempt_count
    args.max_hint_count = max_hint_count
    args.base_all_time = base_all_time
    args.all_time_num = all_time_num
    args.base_iteration = base_iteration
    args.iteration_num = iteration_num
    
    # 构建模型
    print("Building model...")
    model = ZPDKT(args.concept_num, args.max_concept, args.hidden_dim, graph, args.head, args.difficulty_level,
                 args.base_all_time, args.all_time_num, args.base_iteration, args.iteration_num,
                 args.max_attempt_count, args.max_hint_count, dropout=args.dropout, bias=args.bias)
    kt_loss = ZPDKTLoss(k1=args.k1, k2=args.k2)
    
    # 将模型移动到设备
    model = model.to(device)
    
    # 构建优化器
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=args.lr_decay, gamma=args.gamma)
    
    # 加载已保存的模型（如果指定）
    if args.load_dir:
        model_file_path = os.path.join(args.load_dir, f'{args.model}.pt')
        optimizer_file_path = os.path.join(args.load_dir, f'{args.model}-Optimizer.pt')
        scheduler_file_path = os.path.join(args.load_dir, f'{args.model}-Scheduler.pt')
        
        model.load_state_dict(torch.load(model_file_path))
        optimizer.load_state_dict(torch.load(optimizer_file_path))
        scheduler.load_state_dict(torch.load(scheduler_file_path))
        print(f"Loaded model from {args.load_dir}")
    
    # 记录结果的文件
    record_time = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    result_file = f"result_{args.model}_{record_time}.txt"
    f = open(result_file, "w")
    
    # 训练或测试
    if not args.test:
        # 训练模型
        print('Starting training...')
        if log is not None:
            print('model: nograph',
              'dataset: %s' % args.data_file,
              'theta: {:.4f}'.format(args.theta),
              'hidden-dim: %d' % args.hidden_dim,
              'k1: {:.4f}'.format(args.k1), 
              'k2: {:.4f}'.format(args.k2), file=log)
            log.flush()
        t_total = time.time()
        best_val_auc = -np.inf
        best_epoch = 0
        
        for epoch in range(args.epochs):
            val_auc = train(model, kt_loss, optimizer, scheduler, train_loader, valid_loader,
                           args, device, epoch, best_val_auc, f, log, model_file, optimizer_file, scheduler_file)
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
        
        print("Optimization Finished!")
        print("Best Epoch: {:04d}".format(best_epoch))
        if log is not None:
            print("Best Epoch: {:04d}".format(best_epoch), file=log)
            log.flush()
        
        # 测试最佳模型
        if model_file and os.path.exists(model_file):
            test(model, kt_loss, valid_loader, args, device, model_file, log)
    else:
        # 直接测试已有模型
        if args.test_model_dir:
            test_model_file = os.path.join(args.test_model_dir, f'{args.model}.pt')
            if os.path.exists(test_model_file):
                test(model, kt_loss, valid_loader, args, device, test_model_file, log)
            else:
                print(f"Error: Model file {test_model_file} not found!")
        else:
            print("Error: Please specify --test-model-dir for testing")
    
    # 清理资源
    f.close()
    if log is not None:
        log.close()
    
    print(f"Results saved to {result_file}")
    if save_dir:
        print(f"Model and logs saved to {save_dir}")


if __name__ == '__main__':
    # 启用梯度异常检测（调试用）
    torch.autograd.set_detect_anomaly(True)
    main()