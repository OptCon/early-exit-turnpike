# Towards an Optimal Control Foundation of Early Exits – Turnpikes and ResNets

**Authors:** Jens Püttschneider, Simon Heilig, Asja Fischer, Timm Faulwasser

[[Paper (OpenReview)]](https://openreview.net/pdf?id=anDvnfg9Dj)

Official code for the NeurIPS 2026 paper *Towards an Optimal Control Foundation of Early Exits – Turnpikes and ResNets*.

## Installation

```bash
conda env create -f environment.yml
conda activate resnet_turnpike
```

The environment installs PyTorch with CUDA 11.8. On a machine without an NVIDIA GPU (e.g. macOS), remove the `pytorch-cuda=11.8` line from `environment.yml` first; training then runs on the CPU.

## Data

All datasets are read from one data directory. By default this is `./data`, relative to the directory you start the scripts from (normally the repository root). To use a different location, set:

```bash
export RESNET_TURNPIKE_DATA_DIR=/path/to/data
```

Training logs and checkpoints are written to `tb_logs/` inside the same directory.

Expected layout:

```
data/
├── cifar10/
│   └── cifar-10-batches-py/
├── cifar100/
│   └── cifar-100-python/
└── tiny-imagenet/
    └── tiny-imagenet-200/
        ├── train/
        │   ├── n01443537/
        │   └── ...
        └── val/
            ├── n01443537/      # created by preprocess_tinyimagenet.py
            └── ...
```

### CIFAR-10 and CIFAR-100

No manual step is needed: torchvision downloads both datasets into `cifar10/` and `cifar100/` the first time they are used. On a machine without internet access, download the Python versions from the [CIFAR website](https://www.cs.toronto.edu/~kriz/cifar.html) and extract them like this:

```bash
mkdir -p data/cifar10 data/cifar100
wget -qO- https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz  | tar -xz -C data/cifar10
wget -qO- https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz | tar -xz -C data/cifar100
```

### TinyImageNet

TinyImageNet is not downloaded automatically. Download it from the [CS231n website](https://cs231n.stanford.edu/tiny-imagenet-200.zip), unzip it into `tiny-imagenet/`, and then sort the validation images into one folder per class:

```bash
mkdir -p data/tiny-imagenet
wget https://cs231n.stanford.edu/tiny-imagenet-200.zip
unzip -q tiny-imagenet-200.zip -d data/tiny-imagenet
python preprocess_tinyimagenet.py
```

`preprocess_tinyimagenet.py` reads `val/val_annotations.txt` and moves each image from `val/images/` into a folder named after its class, which is the layout `torchvision.datasets.ImageFolder` expects. Run it once; it uses the same data directory as the training code. The validation set is used for evaluation; the unlabeled `test/` folder is not used.

## Usage

Training is driven by JSON configuration files:

```bash
python turnpike_resnet.py configs/<config>.json
```

Logs and checkpoints are written to `data/tb_logs/`.

## Reproducing the results

Each config file contains a list of runs that are trained one after another. $N$ denotes the number of residual blocks and $M$ the early-exit spacing.

| Paper | Setting | Config |
|---|---|---|
| Fig. 2 | Linear-quadratic OCP example | `python scripts/basic_turnpike_ocp.py` |
| Figs. 1, 4, 5, 11, 12, 13 | CIFAR-10, standard ResNet, $N \in \{18, 36, 54\}$, $M = 1$, $\gamma = 0.02$ | `configs/cifar10_standard_every1.json` |
| | CIFAR-10, standard ResNet, $N \in \{18, 36, 54\}$, $M = 6$, $\gamma = 0.12$ | `configs/cifar10_standard_every6.json` |
| Fig. 8 | CIFAR-100, standard ResNet, $M = 1$ | `configs/cifar100_standard_every1.json` |
| | CIFAR-100, standard ResNet, $M = 6$ | `configs/cifar100_standard_every6.json` |
| Fig. 10 | TinyImageNet, standard ResNet, $M = 1$ | `configs/tinyimagenet_standard_every1.json` |
| | TinyImageNet, standard ResNet, $M = 6$ | `configs/tinyimagenet_standard_every6.json` |
| Fig. 7 | CIFAR-10, homogeneous ResNet, $M = 1$, $M = 6$ | `configs/cifar10_homogeneous_every1.json` `configs/cifar10_homogeneous_every6.json` |
| Fig. 9 | CIFAR-100, homogeneous ResNet, $M = 1$, $M = 6$ | `configs/cifar100_homogeneous_every1.json` `configs/cifar100_homogeneous_every6.json` |
| Fig. 14 | CIFAR-10, shared early-exit parameters | `configs/cifar10_standard_shared_every1.json` |
| Figs. 6, 15 | CIFAR-10, $\gamma$ ablation, $N = 54$, $\gamma \in \{0.002, 0.012, 0.02, 0.12, 0.2\}$, $M = 1$ and $M = 6$ | `configs/cifar10_standard_gamma_ablation.json` |

## Plotting

Each run is saved to `data/tb_logs/<dataset>_<experiment_name>_<timestamp>/`. After training, the best checkpoint's per-layer CSVs are in `plots_best/` and the last epoch's are in `version_0/plots/`. The scripts in `scripts/` read these CSVs and save figures to `plots_aggregated/`:

```bash
# Layer-wise accuracy and loss of several runs of one dataset (--last: use the last epoch)
python scripts/aggregate_results.py data/tb_logs/cifar10_resnet_{38,74,110}_stage_cost_002_seperate_parameters_*

# γ ablation: layer-wise curves per γ (Fig. 15) and the 1/γ bound (Fig. 6), one set of figures per M
python scripts/aggregate_results_gamma.py data/tb_logs
python scripts/validate_gamma_bound.py

# Loss, entropy and confusion split by correct/false final prediction (Figs. 5, 11; CIFAR-10, N = 54, M = 1 run)
python scripts/plot_nice_loss_by_classification.py data/tb_logs/<run>
```

## Citation

```bibtex
@inproceedings{
puettschneiderTowards,
title={Towards an Optimal Control Foundation of Early Exits {\textendash} Turnpikes and ResNets},
author={P{\"u}ttschneider, Jens and Heilig, Simon and Fischer, Asja and Faulwasser, Timm},
booktitle={Advances in Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=anDvnfg9Dj}
}
```

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE).
