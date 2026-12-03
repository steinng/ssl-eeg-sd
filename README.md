# ssl-eeg-sd

This repository contains code for performing the experiments described in

S. Gudmundsson. [Self-supervised learning of EEG features for seizure detection.](https://isip.piconepress.com/conferences/ieee_spmb/2026/papers/07_spmb_l01_04.pdf)
IEEE Signal Processing in Medicine and Biology Symposium, 2026.

The experiments described in the paper were performed on a desktop with 128 GB of RAM and an NVIDIA 5090 GPU.

### Data pre-processing
Pre-processing EDF and annotation files with code in the Jupyter notebook ```preprocess_eeg.ipynb```

Modify path definitions in ```config.ini```

### Self-supervised training on TUEG 
```
python ssl_train.py --conv-blocks 64-128-1024 --epochs 100 --ssl-trainset tuh_eeg --checkpoint-freq 50 --eval-freq 25
```

### Evaluation on TUSZ using linear probing

A classification threshold of 0.6 was previously determined by maximizing the F1-score on the validation set (not shown).
```
python evaluate.py --dataset tusz-test --threshold 0.6
```

Results (patient averaging):

**Sample scoring**
* Sensitivity : 0.38
* Precision   : 0.68
* F1-score    : 0.40

**Event scoring**
* Sensitivity : 0.75
* Precision   : 0.69
* F1-score    : 0.63
* FP/24h      : 26.18 (1.09 FP/h)

### Supervised learning
Baseline supervised classifier trained on TUSZ.

```
python supervised_train.py --conv-blocks 64-128-256 --epochs 100 --class-balance 1
```
A classification threshold of 0.75 was determined previously by maximizing the F1-score on the validation set (not shown).
```
python evaluate.py --dataset tusz-test --mode supervised --model-dir sl_checkpoints --threshold 0.75
```

Results (patient-based average):

**Sample scoring**
* Sensitivity : 0.38
* Precision   : 0.61
* F1-score    : 0.40

**Event scoring**
* Sensitivity : 0.78
* Precision   : 0.60
* F1-score    : 0.60
* FP/24h      : 22.68 (0.95 FP/h)