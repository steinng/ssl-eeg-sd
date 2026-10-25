# ssl-eeg-sd

[UNDER CONSTRUCTION]

This repository contains code for performing experiments described in

S. Gudmundsson. Self-supervised learning of EEG features for seizure detection. SPMB 2026.

### Data pre-processing
Pre-processing EDF and annotation files with code in the Jupyter notebook ```preprocess_eeg.ipynb```

Modify path definitions in ```config.ini```

### Self-supervised training on TUSZ 
Note that default parameter settings may not be optimal for this scenario

```
python ssl_train.py --conv-blocks 64-128-1024 --epochs 100 --ssl-trainset tusz --num-workers 4 --checkpoint-freq 50 --eval-freq 50
```

### Evaluation on TUSZ using linear probing

```
python evaluate.py --dataset tusz-test
```

Results:

**Sample scoring**
* Sensitivity : ...
* Precision   : ...
* F1-score    : ...

**Event scoring**
* Sensitivity : ...
* Precision   : ...
* F1-score    : ...
* FP/24h      : ...

### Supervised learning
Baseline supervised classifier trained on TUSZ

```
python supervised_train.py --conv-blocks 64-128-256 --epochs 200 --class-balance 0
python evaluate.py --dataset tusz-test --mode supervised --model-dir sl_checkpoints
```

Results:

**Sample scoring**
* Sensitivity : ...
* Precision   : ...
* F1-score    : ...

**Event scoring**
* Sensitivity : ...
* Precision   : ...
* F1-score    : ...
* FP/24h      : ...
