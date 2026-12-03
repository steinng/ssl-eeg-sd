import os
import math
import pathlib
import sys
import argparse
import configparser
from pathlib import Path
import json
from timeit import default_timer as timer
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from sklearn.metrics import confusion_matrix, average_precision_score
from datasets import TUHDataset, TUHEvalDataset, SienaEvalDataset, SeizeIT1EvalDataset, label2class
from models import EEGconvnet, EEGClassifier
from _vendor.timescoring.annotations import Annotation
from _vendor.timescoring import scoring
from _vendor.szcore_evaluation.evaluate import evaluate_dataset

# Map missing module for cross-platform compatibility (hack needed for torch.load)
sys.modules["pathlib._local"] = pathlib

def get_param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_arguments():
    parser = argparse.ArgumentParser(description="Evaluate supervised and self-supervised SDAs", add_help=False)

    parser.add_argument("--mode", type=str, default="linprobe",
                        choices=['linprobe','supervised'],
                        help='Evaluation mode')

    # Files
    parser.add_argument("--model-dir", type=Path, default="./checkpoints",
                        help='Path to folder where models are stored')
    parser.add_argument("--model-file", type=str, default="model.pt",
                        help='Name of model file')
    parser.add_argument("--results-file", type=Path, default="results.json",
                        help='Name of results file')

    # Dataset
    parser.add_argument("--dataset", type=str, default='tusz-test', required=True,
                        choices=['tusz-test', 'tusz-dev', 'siena', 'seizeit1'], help='Dataset used for evaluation')

    # SGD optimizer for linear probing
    parser.add_argument("--epochs", type=int, default=50,
                        help='Number of epochs')
    parser.add_argument("--lr", type=float, default=0.3,
                        help='SGD learning rate')
    parser.add_argument("--batch-size", type=int, default=64,
                        help='Batch size')
    parser.add_argument("--balance-linprobe", type=int, default=0,
                        help='Class balancing during linear probing')

    # Evaluation
    parser.add_argument("--label-frac", type=float, default=1.0,
                        help='Fraction of labels used in linear probing')
    parser.add_argument("--threshold", type=float, default=0.5,
                        help='Classification threshold')

    # Running
    parser.add_argument("--random-seed", type=int, default=42,
                        help='Random seed used for sampling training data')
    parser.add_argument('--linprobe-mode', type=str, default='train',
                        choices=['train','eval'],
                        help='train a linear probe from scratch or evaluate a pre-trained probe') # {train, eval}
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda','mps','cpu'],
                        help='device to use for training / evaluation')
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--cache-size", type=float, default=50E9,
                        help="Maximum number of cached EEG samples (default 50E9)")
    return parser

def get_config():
    config = configparser.ConfigParser()
    ini_path = os.path.join(os.getcwd(), 'config.ini')
    files_read = config.read(ini_path)
    assert(files_read is not None)
    return config

def train_linear_classifier(model, lin_clf, train_loader_linprobe, lin_epochs=100, lin_lr=0.3, verbose=False):
    # Based on https://github.com/facebookresearch/vicreg/blob/main/evaluate.py
    lin_optimizer = optim.SGD(lin_clf.parameters(), lr=lin_lr, momentum=0.9, weight_decay=1e-6)
    lin_scheduler = optim.lr_scheduler.CosineAnnealingLR(lin_optimizer, lin_epochs)
    lin_criterion = nn.BCEWithLogitsLoss()
    lin_history = []
    device = next(lin_clf.parameters()).device
    lin_clf.train()
    model.eval()
    for epoch in range(lin_epochs):
        n_examples, total_loss = 0, 0
        for data, labels, idx in train_loader_linprobe:
            data, labels = data.to(device), labels.to(device)
            with torch.no_grad():
                x = model(data)
            out = lin_clf(x)
            loss = lin_criterion(out.squeeze(), labels.to(torch.float32))
            loss.backward()
            lin_optimizer.step()
            lin_optimizer.zero_grad()
            total_loss += loss.item()
            n_examples += out.shape[0]
        epoch_loss = total_loss * train_loader_linprobe.batch_size / n_examples
        if verbose and (epoch + 1) % 5 == 0:
            print(f'Epoch {epoch+1:d}, loss={(epoch_loss):1.3f}')
        lin_history.append(epoch_loss)
        lin_scheduler.step()
    return lin_clf, lin_history

@torch.inference_mode()
def eval_classifier(model, criterion, dataloader, device):
    # Classify dataset, iterating over segments
    y_true, y_pred = [], []
    total_loss = 0
    model.eval()
    for data, target, _ in dataloader:
        data = data.to(device, non_blocking=True)
        out = model(data).squeeze() # (N_BATCH)
        loss = criterion(out, target.to(torch.float32).to(device, non_blocking=True))
        total_loss += loss.item()
        yh = torch.sigmoid(out).cpu().tolist()
        y_true += target.tolist()
        y_pred += yh
    return y_true, y_pred, total_loss*dataloader.batch_size / len(y_pred)

@torch.inference_mode()
def eval_classifier_over_recordings(model, dataloader, threshold, device):
    # Classify dataset and aggregate results over recordings
    recordings = {}
    model.eval()
    for data, target, segment in dataloader:
        data = data.to(device, non_blocking=True)
        out = model(data).squeeze()
        y_hat = torch.sigmoid(out).cpu()
        y_pred = 1*(y_hat >= threshold).tolist()
        y_true = target.tolist()
        assert(len(y_hat) == len(segment[0]))
        for i in range(len(segment[0])):
            if segment[4][i] in recordings:
                recordings[segment[4][i]].append((segment[0][i].item(), y_true[i], y_hat[i], y_pred[i]))
            else:
                recordings[segment[4][i]] = [(segment[0][i].item(), y_true[i], y_hat[i], y_pred[i])]
    # Segments should be in correct order timewise but make sure by explicitly sorting them
    for rec, val in recordings.items():
        recordings[rec] = sorted(val, key=lambda x: -x[0])
    return recordings

def adjust_threshold(recordings, threshold):
    for rec in recordings:
        recordings[rec] = [(a, b, yhat, 1 if yhat > threshold else 0) for a, b, yhat, ypred in recordings[rec]]
    return recordings

def metrics(y_true, y_hat, threshold=0.5):
    y_pred = 1*(torch.tensor(y_hat) >= threshold).tolist()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    if sum(y_true) > 0.1:
        # At least one seizure event is present (0.1 is an arbitrary positive number)
        ap_score = average_precision_score(y_true, y_hat) # PR-AUC
    else:
        ap_score = float('nan')
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
    precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    if not math.isnan(sensitivity) and not math.isnan(precision):
        f1 = 2*tp/(2*tp + fp + fn)
    else:
        f1 = float('nan')
    return sensitivity, specificity, precision, f1, ap_score

def create_sliding_segments(segments, eval_set, min_segment_duration, t_shift):
    # Create data structure for sliding window evaluation
    rec = {}
    for segment in segments:
        tstart, tend, _, label = [segment[j] for j in range(4)]
        if eval_set == 'tusz-test' or eval_set == 'tusz-dev':
            # Filename format: 2015_01_tcp_ar_aaaaaqbi_s003_t004
            patient_id = segment[4][-18:-10]
            test_id = segment[4][-4:]
            recording_id = segment[4][-18:]
            temp = segment[4].split('_')
            montage_id = "_".join(temp[1:-3]) # tcp_ar, tcp_ar_a, tcp_le
            session_id = temp[-2] + "_" + segment[4][0:4] + "_" + montage_id
        elif eval_set == 'siena':
            # Filename format: PN16-2
            patient_id = segment[4][:4]
            test_id = segment[4][5:]
            recording_id = segment[4]
            session_id = segment[4][5:]
        elif eval_set == 'seizeit1':
            # Filename format: P_ID59_r10
            patient_id = segment[4][:6]
            test_id = segment[4].split('_')[2]
            recording_id = None
            session_id = test_id
        else:
            assert False

        if patient_id in rec:
            # Session could be new, test could be new, chunk could be new (tusz)
            if session_id in rec[patient_id]:
                if test_id in rec[patient_id][session_id]:
                    rec[patient_id][session_id][test_id].append((tstart, tend, label))
                else:
                    rec[patient_id][session_id][test_id] = [(tstart, tend, label)]
            else:
                rec[patient_id][session_id] = {test_id:[(tstart, tend, label)]}
        else:
            rec[patient_id] = {session_id:{test_id:[(tstart, tend, label)]}}
    
    segments_sliding = []
    total_blocks = 0
    for patient_id in rec:
        for session_id in rec[patient_id]:
            for test_id in rec[patient_id][session_id]:
                test = rec[patient_id][session_id][test_id]
                for i in range(1, len(test)):
                    assert(test[i][1] > test[i][0])
                tstart = min([e[0] for e in test])
                tend = max([e[1] for e in test])
                assert(tend - tstart >= min_segment_duration)
                n_blocks = int(((tend - tstart) - min_segment_duration) / t_shift)
                segments_sliding.append((patient_id, session_id, test_id, 
                                        (total_blocks, total_blocks + n_blocks), test))
                total_blocks += n_blocks
    return segments_sliding

def main(args, config):
    print(args)
    checkpoint = torch.load(args.model_dir / args.model_file, weights_only=False)
    model = EEGClassifier(checkpoint["train_args"].conv_blocks, n_channels=20, kernel_size=3)
    model.to(args.device)
    try:
        if args.mode == 'linprobe':
            model.feat_ext.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint["model_state_dict"])
        print(model)
    except:
        assert False, "Failed to load " + str(args.model_dir / args.model_file)
    print(f'Number of parameters in feature extractor:, {get_param_count(model.feat_ext)/1E6:1.2f} M')

    t_shift = 1 # Shift EEG chunks by 1 second

    # Evaluation dataset    
    if args.dataset == 'tusz-test' or args.dataset == 'tusz-dev':
        EvalSet = TUHEvalDataset
        path_tusz = config['datasets']['path_tusz']
        if args.dataset == 'tusz-test':
            test_segments = torch.load(os.path.join(path_tusz, 'eval_segments_tusz.pt'))
            test_set_path = os.path.join(path_tusz , 'eval')
        else:
            test_segments = torch.load(os.path.join(path_tusz, 'dev_segments_tusz.pt'))
            test_set_path = os.path.join(path_tusz , 'dev')
        get_patient_name = lambda s : s[-18:-10]
    elif args.dataset == 'siena':
        path_siena = config['datasets']['path_siena']
        EvalSet = SienaEvalDataset
        test_segments = torch.load(os.path.join(path_siena, 'eval_segments_siena.pt'))
        test_set_path = os.path.join(path_siena, 'eval')
        get_patient_name = lambda s : s[:4]
    elif args.dataset == 'seizeit1':
        path_seizeit1 = config['datasets']['path_seizeit1']
        EvalSet = SeizeIT1EvalDataset
        test_segments = torch.load(os.path.join(path_seizeit1, 'eval_segments_seizeit1.pt'))
        test_set_path = os.path.join(path_seizeit1, 'eval')
        get_patient_name = lambda s : s[:6]
    else:
        assert False # Unknown dataset
    test_segments_sliding = create_sliding_segments(test_segments, args.dataset, 
                                                    config.getfloat('eeg', 'segment_duration'), t_shift)
    test_dataset_sliding = EvalSet(test_set_path, test_segments_sliding, config.getfloat('eeg', 'segment_duration'), 
                                   t_shift, sampling_rate=config.getint('eeg', 'resampling_rate'))
    test_loader_sliding = DataLoader(test_dataset_sliding, batch_size=256, num_workers=2, pin_memory=True)

    if args.mode == 'linprobe':
        fname = "linprobe_" + args.model_file
        if args.linprobe_mode == 'train':
            path_tusz = config['datasets']['path_tusz']
            train_segments_tusz = torch.load(os.path.join(path_tusz, 'train_segments_tusz.pt'))
            if args.verbose:
                print("Fraction of TUSZ used for linear probing: ", args.label_frac)
            if args.label_frac < 1:
                # Downsample
                generator_downsample = torch.Generator().manual_seed(args.random_seed)
                idx = torch.randperm(len(train_segments_tusz), generator=generator_downsample)
                train_segments_tusz = [train_segments_tusz[idx[i]] for i in range(0, int(args.label_frac*len(train_segments_tusz)))]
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
        
            train_dataset_linprobe = TUHDataset(os.path.join(config['datasets']['path_tusz'], 'train'), 'tusz', train_segments_tusz,
                                                segment_duration=config.getfloat('eeg', 'segment_duration'), 
                                                sampling_rate=config.getfloat('eeg', 'resampling_rate'),
                                                random_crop=True, cache=args.cache_size)
            train_loader_linprobe = DataLoader(train_dataset_linprobe, batch_size=args.batch_size, shuffle=True,
                                               num_workers=0, sampler=sampler, generator=generator_linprobe)

            t_start = timer()
            if args.verbose > 0:
                print("Training linear classifier...")
            model.linear, lin_history = train_linear_classifier(model.feat_ext, model.linear,
                                                                train_loader_linprobe, 
                                                                lin_epochs=args.epochs, 
                                                                lin_lr=args.lr, verbose=args.verbose)
            if args.verbose > 0:
                print(f'({(timer() - t_start):.2f} sec)')
            torch.save(model.linear.state_dict(), args.model_dir / fname)
        elif args.linprobe_mode == 'eval':
            if args.verbose > 0:
                print("Loading pre-trained linear classifier")
            linprobe = torch.load(args.model_dir / fname, weights_only=False)
            model.linear.load_state_dict(linprobe)
        else:
            assert False # Unknown mode

    # SZcore
    fs = 1
    t_start = timer()
    recordings = eval_classifier_over_recordings(model, test_loader_sliding,
                                                 args.threshold, args.device)
    subjects = {get_patient_name(rec) for rec in recordings}
    if args.verbose > 0:
        print(f'Classification took {(timer() - t_start):.2f} sec')
    results = {'patient' : {}, 'dataset' : {}}
    file = open(args.results_file, "w")
    for per_subject, field in [(True, "patient"), (False, "dataset")]:
        print("="*40)
        results[field] = evaluate_dataset(recordings, subjects, avg_per_subject=per_subject)
        print("Patient-based average" if per_subject else "Averaged over the whole dataset")
        print("# Sample scoring\n" +
              "- Sensitivity : {:.2f} \n".format(results[field]['sample_results']['sensitivity']) +
              "- Precision   : {:.2f} \n".format(results[field]['sample_results']['precision']) +
              "- F1-score    : {:.2f} \n".format(results[field]['sample_results']['f1']))
        print("# Event scoring\n" +
              "- Sensitivity : {:.2f} \n".format(results[field]['event_results']['sensitivity']) +
              "- Precision   : {:.2f} \n".format(results[field]['event_results']['precision']) +
              "- F1-score    : {:.2f} \n".format(results[field]['event_results']['f1']) +
              "- FP/24h      : {:.2f} ({:.2f} FP/h)\n".format(results[field]['event_results']['fpRate'], 
                                                              results[field]['event_results']['fpRate']/24))
    json.dump(results, file, indent=2, sort_keys=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser('EEG SSL evaluation script', parents=[get_arguments()])
    args = parser.parse_args()
    config = get_config()
    main(args, config)
