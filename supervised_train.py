import os
import sys
import math
import json
import argparse
import configparser
from pathlib import Path
from timeit import default_timer as timer
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
import torch.optim as optim
from datasets import TUHDataset, TUHEvalDataset, expand_segments, print_segment_stats, label2class
from models import EEGClassifier
from evaluate import metrics, create_sliding_segments, eval_classifier

criterion = torch.nn.BCEWithLogitsLoss()

def get_param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_arguments():
    parser = argparse.ArgumentParser(description="Pre-train an EEG feature extractor", add_help=False)

    # Checkpoint and log files
    parser.add_argument("--checkpoint-dir", type=Path, default="./sl_checkpoints",
                        help='Path to folder where all checkpoints and log files will be stored')
    parser.add_argument("--checkpoint-freq", type=int, default=25,
                        help='Checkpoint frequency (epochs)')
    parser.add_argument("--model-file", type=str, default="model.pt",
                        help='Name of model file')
    parser.add_argument("--log-dir", type=Path, default="./sl_logs",
                        help='Name of log file')
    parser.add_argument("--log-file", type=str, default="model.log",
                        help='Name of log file')

    # Model
    parser.add_argument("--conv-blocks", type=str, default="64-128-256",
                        help='Convolution blocks for cnn model')

    # Training
    parser.add_argument("--epochs", type=int, default=100,
                        help='Number of epochs')
    parser.add_argument("--batch-size", type=int, default=256,
                        help='Batch size')
    parser.add_argument("--base-lr", type=float, default=1e-3,
                        help='Base learning rate (cosine schedule), effective learning after warmup is [base-lr] * [batch-size] / 256')
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help='Label smoothing')
    parser.add_argument("--wd", type=float, default=1e-6,
                        help='Weight decay')

    # Class balancing
    parser.add_argument("--class-balance", type=int, default=1,
                        help='Class balancing')

    # Running
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda','mps','cpu'],
                        help='device to use for training and evaluation')
    parser.add_argument("--eval-freq", type=int, default=25,
                        help='Evaluation frequency for validation set (epochs)')
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--cache-size", type=float, default=5E9,
                        help="Maximum number of cached EEG samples (default 5E9)")

    # Evaluation
    parser.add_argument('--fast-validation', type=int, default=1,
                        help='Use non-overlapping segments for validation set')
    parser.add_argument('--fast-testing', type=int, default=0,
                        help='Use non-overlapping segments for test set')
    return parser

def get_config():
    config = configparser.ConfigParser()
    ini_path = Path(os.getcwd()) / 'config.ini'
    files_read = config.read(ini_path)
    assert(files_read is not None)
    return config

def get_eeg_segments(args, config):
    # Load segment information
    path_tusz = Path(config['datasets']['path_tusz'])
    train_segments_tusz = torch.load(path_tusz / 'train_segments_tusz.pt')
    val_segments = torch.load(path_tusz / 'dev_segments_tusz.pt')
    test_segments = torch.load(path_tusz / 'eval_segments_tusz.pt')
    if args.verbose > 0:
        print("TUSZ training set")
        print_segment_stats(train_segments_tusz, labeled=True)
        print("Validation set (TUSZ dev)")
        print_segment_stats(val_segments, labeled=True)
        print("Test set (TUSZ eval)")
        print_segment_stats(test_segments, labeled=True)
    return train_segments_tusz, val_segments, test_segments

def get_dataloaders(args, config):
    t_shift = 1 # Shift test segments by 1 second during evaluation

    path_tusz = Path(config['datasets']['path_tusz'])
    train_segments_tusz, val_segments, test_segments = get_eeg_segments(args, config)
    train_dataset = TUHDataset(path_tusz / "train", 'tusz', train_segments_tusz,
                               segment_duration=config.getfloat('eeg', 'segment_duration'),
                               sampling_rate=config.getint('eeg', 'resampling_rate'),
                               cache=args.cache_size, random_crop=True, paired_mode=False)

    # Class balancing obtained with weighted random sampling
    # Source: https://discuss.pytorch.org/t/balanced-sampling-between-classes-with-torchvision-dataloader/2703/9
    if args.class_balance:
        train_labels = np.array([label2class[s[3]]for s in train_segments_tusz])
        class_sample_count = np.array([len(np.where(train_labels == t)[0]) for t in np.unique(train_labels)])
        weight = 1. / class_sample_count
        samples_weight = np.array([weight[t] for t in train_labels])
        samples_weight = torch.from_numpy(samples_weight)
        samples_weigth = samples_weight.double()
        sampler = WeightedRandomSampler(samples_weight, len(samples_weight))
        generator = torch.Generator().manual_seed(42)
    else:
        sampler = None
        generator = None
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers = 0, sampler=sampler)
    if args.verbose > 0:
        print("   Cropping:", train_dataset.random_crop)
        print("cache size:", train_dataset.max_cache_size/1E9, "(x1E9)")
        if args.class_balance:
            print("   Class balancing")
        else:
            print("   Unbalanced w.r.t. class labels")
    
    if args.fast_validation:
        # Split validation and test sets into consecutive 16 second blocks for quick 
        # (and somewhat inaccurate) evaluation. Partial seizure/non-seizure segments are ignored
        expanded_val_segments = expand_segments(val_segments, config.getfloat('eeg', 'segment_duration'))
        val_dataset = TUHDataset(path_tusz / 'dev', 'tusz', expanded_val_segments,
                                 config.getfloat('eeg', 'segment_duration'), 
                                 sampling_rate=config.getint('eeg', 'resampling_rate'),
                                 random_crop=False, paired_mode=False, cache=args.cache_size)
        print("Validation set caching:", val_dataset.max_cache_size/1e9, "(x1E9)")
    else:
        # Sliding window approach where segments are shifted by 1 second. This is costly during training
        val_segments_sliding = create_sliding_segments(val_segments, 'tusz', 
                                                       config.getfloat('eeg', 'segment_duration'), t_shift)
        val_dataset = TUHEvalDataset(path_tusz / 'dev', val_segments_sliding, config.getfloat('eeg', 'segment_duration'), 
                                     t_shift, sampling_rate=config.getint('eeg', 'resampling_rate'))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=0)

    if args.fast_testing:
        expanded_test_segments = expand_segments(test_segments, config.getfloat('eeg', 'segment_duration'))
        test_dataset = TUHDataset(path_tusz / 'eval', 'tusz', expanded_test_segments,
                                  config.getfloat('eeg', 'segment_duration'), 
                                  sampling_rate=config.getint('eeg', 'resampling_rate'),
                                  random_crop=False, paired_mode=False, cache=args.cache_size)
        print("Test set caching:", test_dataset.max_cache_size/1E9, "(x1E9)")
    else:
        test_segments_sliding = create_sliding_segments(test_segments, 'tusz-test', config.getfloat('eeg', 'segment_duration'), t_shift)
        test_dataset = TUHEvalDataset(path_tusz / 'eval', test_segments_sliding, config.getfloat('eeg', 'segment_duration'), 
                                      t_shift, sampling_rate=config.getint('eeg', 'resampling_rate'))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=0)
    return train_loader, val_loader, test_loader

def label_smoothing(target, eps):
    # Pre: 0 <= eps <= 1
    positive_smoothed_labels = 1.0 - eps
    negative_smoothed_labels = eps
    smoothed_target = target * positive_smoothed_labels + (1 - target) * negative_smoothed_labels
    return smoothed_target

def adjust_learning_rate(args, optimizer, loader, step):
    # Cosine with warmup
    # Source: https://github.com/facebookresearch/vicreg/blob/main/main_vicreg.py
    max_steps = args.epochs * len(loader)
    warmup_steps = 10 * len(loader)
    base_lr = args.base_lr * args.batch_size / 256
    if step < warmup_steps:
        lr = base_lr * step / warmup_steps
    else:
        step -= warmup_steps
        max_steps -= warmup_steps
        q = 0.5 * (1 + math.cos(math.pi * step / max_steps))
        end_lr = base_lr * 0.001
        lr = base_lr * q + end_lr * (1 - q)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr

def train(model, train_loader, val_loader, args, optimizer, log_file, num_epochs=100, verbose=True):
    checkpoint_file = Path(args.model_file)
    checkpoint_dir = Path(args.checkpoint_dir) 
    t_start = timer()
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        y_true, y_hat = [], []
        for step, (data, target, _) in enumerate(train_loader, start=epoch * len(train_loader)):
            optimizer.zero_grad()
            lr = adjust_learning_rate(args, optimizer, train_loader, step)
            org_target = target.detach().clone()
            data, target = data.to(args.device), target.to(args.device)
            if args.label_smoothing > 0:
                output = model(data).squeeze()
                smoothed_target = label_smoothing(target, args.label_smoothing)
                loss = criterion(output, smoothed_target.to(torch.float32))
            else:
                output = model(data).squeeze()
                loss = criterion(output, target.to(torch.float32))
            loss.backward()
            optimizer.step()
    
            # Track progress on training set
            y_true += org_target.data.cpu().tolist()
            y_hat += torch.sigmoid(output).cpu().tolist()
            total_loss += loss.item()
            sens, spec, prec, f1, ap_score = metrics(y_true, y_hat)
            stats = dict(
                train_epoch=epoch + 1,
                train_loss=train_loader.batch_size*total_loss/len(y_true),
                train_ap_score=ap_score,
                lr=lr,
                time=(timer() - t_start)
        )
        print(json.dumps(stats), file=log_file)
        
        if verbose:
            print(f'Epoch {epoch + 1:d}, loss={train_loader.batch_size*total_loss/len(y_true):.3f}, sens={sens:1.3f}, ' +
                  f'spec={spec:1.3f}, prec={prec:1.3f}, f1_score={f1:1.3f}, PR-AUC={ap_score:1.3f}, ' +
                  f'lr={lr:.5f} ' +
                  f'({(timer() - t_start):1.3f} s)')
        if (epoch + 1) % args.eval_freq == 0:
            t0 = timer()
            y_true, y_pred, val_loss = eval_classifier(model, criterion, val_loader, args.device)
            val_sens, val_spec, val_prec, val_f1, val_ap_score = metrics(y_true, y_pred)
            print(f'* Validation set: loss={val_loss:1.3f}, sens={val_sens:1.3f}, spec={val_spec:1.3f} ' +
                  f'prec={val_prec:1.3f}, f1_score={val_f1:1.3f}, PR-AUC={val_ap_score:1.3f}' +
                  f' ({(timer() - t0):1.3f} s)')
            stats = dict(val_epoch = epoch + 1, val_loss = val_loss, val_sens = val_sens,
                         val_spec = val_spec, val_prec = val_prec, val_f1 = val_f1, val_ap_score = val_ap_score)
            print(json.dumps(stats), file=log_file)

        if (epoch + 1) % args.checkpoint_freq == 0:
            fname = checkpoint_dir / (checkpoint_file.stem + f"_epoch_{(epoch + 1):d}" + checkpoint_file.suffix)
            if verbose:
                print("Saving checkpoint file:", fname)
            torch.save({'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict()}, fname)
    if verbose:
        print("Saving final model")
    torch.save({'model_state_dict': model.state_dict(), 
               'train_args' : args},
               checkpoint_dir / checkpoint_file)
    return model, optimizer

def main(args, config):
    print(args)

    if (args.checkpoint_dir / args.model_file).is_file():
        print("Warning:" + args.model_file + " already exists. The file will be overwritten")
    if (args.log_dir / args.log_file).is_file():
        print("Warning:" + args.log_file + " already exists. The file will be overwritten")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(args.log_dir / args.log_file, "w", buffering=1)
    print(" ".join(sys.argv), file=log_file)

    train_loader, val_loader, test_loader = get_dataloaders(args, config)
    model = EEGClassifier(args.conv_blocks, n_channels=20, kernel_size=3)
    print("CNN: ", args.conv_blocks)
    print(model)
    model.to(args.device)
    print(f'Number of parameters:, {get_param_count(model) / 1E6:1.2f} M')
    print(f'Batch size: {args.batch_size:1.3f}')
    lr = args.base_lr
    print(f'Base-learning rate: {lr:.3e}')
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    model, optimizer = train(model, train_loader, val_loader, args, optimizer, log_file,
                                      num_epochs=args.epochs, verbose=args.verbose)

    # Test set evaluation
    if args.verbose:
        print("Evaluating test set...")
    t_start = timer()
    y_true, y_hat, test_loss = eval_classifier(model, criterion, test_loader, args.device)
    sensitivity, specificity, precision, f1, ap_score = metrics(y_true, y_hat)
    print(f'* Test set: loss={test_loss:1.3f}, sensitivity={sensitivity:1.3f}, specificity={specificity:1.3f}, ' +
          f'precision={precision:1.3f}, f1_score={f1:1.3f}, PR-AUC={ap_score:1.3f} ' +
          f'({(timer() - t_start):1.3f} s)')

if __name__ == "__main__":
    parser = argparse.ArgumentParser('EEG training script for supervised learning', parents=[get_arguments()])
    args = parser.parse_args()
    config = get_config()
    main(args, config)