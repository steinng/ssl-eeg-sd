import os
import sys
import math
import json
import argparse
import configparser
from pathlib import Path
from timeit import default_timer as timer
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
import torch.optim as optim
from datasets import TUHDataset, expand_segments, print_segment_stats, label2class
from models import EncoderProjector, LinearClassifier
from evaluate import train_linear_classifier, eval_classifier, metrics


def get_param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_arguments():
    parser = argparse.ArgumentParser(description="Pre-train an EEG feature extractor", add_help=False)

    # Datasets
    parser.add_argument("--ssl-trainset", type=str, default="tusz", required=True,
                        choices=['tusz', 'tuh_eeg'],
                        help='Dataset used for SSL training')

    # Checkpoint and log files
    parser.add_argument("--checkpoint-dir", type=Path, default="./checkpoints",
                        help='Path to folder where all checkpoints and log files will be stored')
    parser.add_argument("--checkpoint-freq", type=int, default=25,
                        help='Checkpoint frequency (epochs)')
    parser.add_argument("--model-file", type=str, default="model.pt",
                        help='Name of model file')
    parser.add_argument("--log-dir", type=Path, default="./logs",
                        help='Name of log file')
    parser.add_argument("--log-file", type=str, default="model.log",
                        help='Name of log file')

    # Model
    parser.add_argument("--conv-blocks", type=str, default="64-128-256",
                        help='Convolution blocks')
    parser.add_argument("--projector", type=str, default="512-128",
                        help='Size and number of layers in the projection head')

    # Optimizer
    parser.add_argument("--epochs", type=int, default=100,
                        help='Number of epochs')
    parser.add_argument("--batch-size", type=int, default=64,
                        help='Batch size')
    parser.add_argument("--base-lr", type=float, default=1e-3,
                        help='Base learning rate, effective learning after warmup is [base-lr] * [batch-size] / 256')
    parser.add_argument("--wd", type=float, default=1e-6,
                        help='Weight decay')
    
    # Learning algorithm
    parser.add_argument("--lambd", type=float, default=1/128.0,
                        help='Weight on off-diagonal terms') # Barlow Twins

    # Evaluation
    parser.add_argument("--label-frac", type=float, default=1.0,
                        help='Fraction of labels used in linear probing')
    parser.add_argument("--balance-linprobe", type=int, default=0,
                        help='Class balancing during linear probing')
    
    # Running
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda','mps','cpu'],
                        help='device to use for training and evaluation')
    parser.add_argument("--eval-freq", type=int, default=25,
                        help='Evaluation frequency for validation set (epochs)')
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--cache-size", type=float, default=5E9,
                        help="Maximum number of cached EEG samples (default 5E9)")
    return parser

def get_config():
    config = configparser.ConfigParser()
    ini_path = os.path.join(os.getcwd(), 'config.ini')
    files_read = config.read(ini_path)
    assert(files_read is not None)
    return config

def get_eeg_segments(args, config):
    path_tusz = config['datasets']['path_tusz']
    path_tuh_eeg = config['datasets']['path_tuh_eeg']
    train_segments_tusz = torch.load(os.path.join(path_tusz, 'train_segments_tusz.pt'))
    if args.ssl_trainset == 'tuh_eeg':
        train_segments = torch.load(os.path.join(path_tuh_eeg, 'segments_tuh.pt'))
        path_train = path_tuh_eeg
    elif args.ssl_trainset == 'tusz':
        train_segments = train_segments_tusz
        path_train = os.path.join(path_tusz, 'train')
    else:
        assert False, "Unknown SSL training set"

    val_segments = torch.load(os.path.join(path_tusz, 'dev_segments_tusz.pt'))
    if args.verbose > 0:
        print("SSL training set:", args.ssl_trainset)
        print_segment_stats(train_segments, labeled=False)
        print("TUSZ training set for linear probing")
        print_segment_stats(train_segments_tusz, labeled=True)
        print("Validation set (TUSZ dev)")
        print_segment_stats(val_segments, labeled=True)

    # Exclude patients from the SSL training set that are included the VAL and TEST sets
    test_segments = torch.load(os.path.join(path_tusz, 'eval_segments_tusz.pt'))
    get_patient_id = lambda fname : fname.replace('.edf','')[-18:-10]
    patients_train = {get_patient_id(s[4]) for s in train_segments}
    patients_exclude = {get_patient_id(s[4]) for s in val_segments} | \
                       {get_patient_id(s[4]) for s in test_segments}
    train_segments = [s for s in train_segments if get_patient_id(s[4]) not in patients_exclude]
    patients_train = {get_patient_id(s[4]) for s in train_segments}
    if args.verbose > 0:
        print(f"SSL training set after removing patients from VAL and TEST sets")
        print(f"   Number of patients: {len(patients_train)}")
        print(f"   Segments: {len(train_segments)}")
    return train_segments, train_segments_tusz, val_segments, path_train

def get_dataloaders(args, config):
    train_segments, train_segments_tusz, val_segments, path_train = get_eeg_segments(args, config)
    train_dataset_ssl = TUHDataset(path_train, args.ssl_trainset, train_segments,
                                   segment_duration=config.getfloat('eeg', 'segment_duration'),
                                   sampling_rate=config.getint('eeg', 'resampling_rate'),
                                   cache=args.cache_size, random_crop=True, paired_mode=True)

    # Class balancing during linear probing (optional) within each mini-batch obtained by weighted random sampling
    # Source: https://discuss.pytorch.org/t/balanced-sampling-between-classes-with-torchvision-dataloader/2703/9
    if args.balance_linprobe:
        train_labels = np.array([label2class[s[3]]for s in train_segments_tusz])
        class_sample_count = np.array([len(np.where(train_labels == t)[0]) for t in np.unique(train_labels)])
        weight = 1. / class_sample_count
        samples_weight = np.array([weight[t] for t in train_labels])
        samples_weight = torch.from_numpy(samples_weight)
        samples_weigth = samples_weight.double()
        sampler = WeightedRandomSampler(samples_weight, len(samples_weight))
        generator_linprobe = torch.Generator().manual_seed(42)
    else:
        sampler = None
        generator_linprobe = None

    train_loader_ssl = DataLoader(train_dataset_ssl, batch_size=args.batch_size, shuffle=True,
                                  num_workers = args.num_workers,
                                  pin_memory=True, persistent_workers=True)
    train_dataset_linprobe = TUHDataset(os.path.join(config['datasets']['path_tusz'], 'train'), 'tusz', train_segments_tusz,
                                        segment_duration=config.getfloat('eeg', 'segment_duration'), 
                                        sampling_rate=config.getint('eeg', 'resampling_rate'),
                                        random_crop=True, cache=args.cache_size)
    if args.verbose > 0:
        print("SSL")
        print("   Cropping:", train_dataset_ssl.random_crop)
        print("   paired_mode:", train_dataset_ssl.paired_mode)
        print("   cache size:", train_dataset_ssl.max_cache_size/1E9, "(x1E9)")
        print("   num_workers:", args.num_workers) 
        print("Linear probing")
        print("   cache size:", train_dataset_linprobe.max_cache_size/1E9,"(x1E9)")
        if args.balance_linprobe:
            print("   Class balancing")
        else:
            print("   Unbalanced w.r.t. class labels")
    train_loader_linprobe = DataLoader(train_dataset_linprobe, batch_size=64, shuffle=True,
                                       num_workers=0, sampler=sampler, generator=generator_linprobe)
    # Split validation set into consecutive 16 second blocks for quick validation
    # Note: Partial seizure/non-seizure segments are ignored
    expanded_val_segments=expand_segments(val_segments, config.getfloat('eeg', 'segment_duration'))
    val_dataset_full = TUHDataset(os.path.join(config['datasets']['path_tusz'], 'dev'), 'tusz',
                                  expanded_val_segments, config.getfloat('eeg', 'segment_duration'), 
                                  sampling_rate=config.getint('eeg', 'resampling_rate'), random_crop=False, cache=args.cache_size)
    val_loader_full = DataLoader(val_dataset_full, batch_size=args.batch_size, num_workers=0)
    print("Validation set caching:", val_dataset_full.max_cache_size/1e9, "(x1E9)")
    
    return train_loader_ssl, train_loader_linprobe, val_loader_full

def adjust_learning_rate(args, optimizer, loader, step):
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

def main(args, config):
    print(args)
    train_loader_ssl, train_loader_linprobe, val_loader_full, = get_dataloaders(args, config)
    model = EncoderProjector(args.conv_blocks, args.projector)
    if args.verbose > 0:
        print(model)
    model.to(args.device)

    opt = optim.AdamW(model.parameters(), lr=args.base_lr, weight_decay=args.wd)
    best_loss = float('inf')

    print(f'Number of parameters:, {get_param_count(model)/1E6:1.2f} M')
    print(f'Batch size: {args.batch_size:1.3f}')
    print(f'Lambda: 1/{1/args.lambd:1.3f}')
    print(f'Base learning rate: {args.base_lr:.3e}\n')

    if (args.checkpoint_dir / args.model_file).is_file():
        print("Warning:" + args.model_file + " already exists. The file will be overwritten")
    if (args.log_dir / args.log_file).is_file():
        print("Warning:" + args.log_file + " already exists. The file will be overwritten")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(args.log_dir / args.log_file, "w", buffering=1)
    print(" ".join(sys.argv), file=log_file)

    t_start = timer()
    for epoch in range(args.epochs):
        model.train()
        mean_loss = 0
        for step, (x_a, x_b, _, _) in enumerate(train_loader_ssl, start=epoch * len(train_loader_ssl)):
            # Barlow Twins
            y_a = x_a.to(args.device)
            y_b = x_b.to(args.device)
            lr = adjust_learning_rate(args, opt, train_loader_ssl, step)
            opt.zero_grad()
    
            # Compute D-dimensional embeddings
            z_a = model(y_a) # NxD
            z_b = model(y_b) # NxD
    
            # Normalize representation along the batch dimension
            z_a_norm = (z_a - z_a.mean(0)) / (torch.clamp(z_a.std(0), 1e-12)) # NxD
            z_b_norm = (z_b - z_b.mean(0)) / (torch.clamp(z_b.std(0), 1e-12)) # NxD
    
            # Cross-correlation matrix
            N, D = z_a.shape
            c = torch.mm(z_a_norm.T, z_b_norm) / N # DxD
    
            # Loss
            c_diff = (c - torch.eye(D).to(args.device)).pow(2) # DxD
            loss = args.lambd * c_diff.sum() + (1-args.lambd) * c_diff.diag().sum()
            mean_loss += loss.item()
            loss.backward()
            opt.step()
        t_end = timer()
        found_new_min = ' '
        if mean_loss < best_loss:
            best_loss = mean_loss
            found_new_min = ' (*)'
        print(f'''Epoch: {epoch + 1}, loss: {loss.item():.3f}. ''' +
              f'lr={lr:.5f}. ' +
              f'''Elapsed time: {(t_end - t_start):.3f}''' + found_new_min)

        stats = dict(
            epoch=epoch,
            lr=lr,
            loss=mean_loss,
            time=(timer() - t_start)
        )
        print(json.dumps(stats), file=log_file)

        if (epoch + 1) % args.eval_freq == 0:
            lin_clf = LinearClassifier(model.feat_ext.filters[-1])
            lin_clf.to(args.device)
            lin_clf, _ = train_linear_classifier(model.feat_ext, lin_clf, train_loader_linprobe, lin_epochs=10, lin_lr=0.3)
            model_with_linearprobe = torch.nn.Sequential(model.feat_ext, lin_clf)
            y_true, y_pred, val_loss = eval_classifier(model_with_linearprobe, torch.nn.BCEWithLogitsLoss(),
                                                       val_loader_full, args.device)
            sens, spec, prec, f1_score, ap_score = metrics(y_true, y_pred)
            stats = dict(sens=sens, spec=spec, prec=prec, f1_score=f1_score, ap_score=ap_score)
            print(json.dumps(stats), file=log_file)
            print(f'  Dev  ({100*args.label_frac:1.0f}% of labels): loss={val_loss:1.3f}, ' +
                  f'sens={sens:1.3f}, spec={spec:1.3f}, ' +
                  f'prec={prec:1.3f}, f1_score={f1_score:1.3f}, PR-AUC={ap_score:1.3f}')

        if (epoch + 1) % args.checkpoint_freq == 0:
            print("  Saving checkpoint")
            file_checkpoint = Path(args.model_file).stem + f"_epoch_{(epoch+1):d}" + Path(args.model_file).suffix
            torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'train_args': args
                    }, args.checkpoint_dir / file_checkpoint)
    torch.save({'model_state_dict': model.feat_ext.state_dict(), 'train_args' : args},
                args.checkpoint_dir / args.model_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser('EEG pre-training script', parents=[get_arguments()])
    args = parser.parse_args()
    config = get_config()
    main(args, config)