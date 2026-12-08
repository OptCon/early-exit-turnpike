"""Aggregate and plot results for gamma-ablation studies (varying stage_cost_weights).

Usage (example):
    python scripts/aggregate_results_gamma.py ./data/tb_logs --figure-title "CIFAR-10 ResNet-110"

The script searches for gamma-ablation experiment folders matching:
    cifar10_resnet_110_gamma_ablation_every_<M>_stage_cost_<tag>_*

and, separately for each early-exit spacing M found, plots the train/test accuracy and
log-scale loss over the residual blocks (paper Fig. 15) with one line per gamma value.
Figures are written to `./plots_aggregated/<dataset>_<network>_M=<M>_gamma_ablation[_<postfix>]/`.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# Gamma ablation support: regex and mapping from validate_gamma_bound.py
GAMMA_RUN_RE = re.compile(
    r"cifar10_resnet_110_gamma_ablation_every_(?P<every>\d+)_stage_cost_(?P<tag>\d+)_"
)

# tag-to-gamma map: matches the experiment_name suffixes used in the configs.
GAMMA_FROM_TAG = {
    "0002": 0.0002,
    "002":  0.002,
    "012":  0.012,
    "02":   0.02,
    "12":   0.12,
    "2":    0.2,
    "4":    0.4,
    "6":    0.6,
    "8":    0.8,
    "1":   1.0,
}

mpl.rcParams.update({
    # Axis labels
    "axes.labelsize": 12,

    # Tick labels
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,

    # Legend
    "legend.fontsize": 12,

    # Optional but nice
    "axes.titlesize": 14,
    "legend.framealpha": 0.35,
})



def find_gamma_runs(search_dirs: List[str]) -> Dict[int, List[Tuple[float, Path]]]:
    """Find gamma-ablation runs in the provided directories.

    Returns {M: [(gamma_value, run_path), ...]}: the runs grouped by early-exit spacing M,
    each group sorted by gamma.
    """
    runs: Dict[int, List[Tuple[float, Path]]] = {}
    for d in search_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for child in d.iterdir():
            if not child.is_dir():
                continue
            m = GAMMA_RUN_RE.match(child.name)
            if not m:
                continue
            tag = m.group("tag")
            if tag not in GAMMA_FROM_TAG:
                continue
            runs.setdefault(int(m.group("every")), []).append((GAMMA_FROM_TAG[tag], child))
    for every_runs in runs.values():
        every_runs.sort(key=lambda x: x[0])
    return dict(sorted(runs.items()))
    


def find_metric_csv(experiment_dir: Path, metric: str = 'accuracy', last=True) -> Optional[Path]:
    """Return the CSV of `metric` ('accuracy', 'loss' or 'entropy') for one experiment, or None.

    With `last`: the CSV of the highest epoch in `version_0/plots/`. Otherwise: the first
    matching CSV in `plots_best/`, skipping the distribution and early-exit CSVs.
    """
    if last:
        # Look for the file with the highest x in version_0/plots/
        plots_dir = os.path.join(experiment_dir, "version_0", "plots")
        if not os.path.exists(plots_dir):
            raise FileNotFoundError(f"Plots directory not found: {plots_dir}")
        

        
        # Extract the x values and find the file with the highest x
        if metric == "loss":
            # Find all loss_trajectory_x_logarithmic.csv files
            files = [f for f in os.listdir(plots_dir) if f.startswith("loss_trajectory_") and f.endswith("_logarithmic.csv") and "distribution" not in f]
            if not files:
                raise FileNotFoundError(f"No loss trajectory files found in {plots_dir}")
            files_with_x = [(f, int(re.search(r"loss_trajectory_(\d+)_logarithmic\.csv", f).group(1))) for f in files]
        elif metric == "entropy":
            # entropy_trajectory_<epoch>.csv (no _logarithmic / _linear / _blocks_background suffix on the CSV)
            files = [
                f for f in os.listdir(plots_dir)
                if f.startswith("entropy_trajectory_") and f.endswith(".csv")
                and re.match(r"entropy_trajectory_\d+\.csv$", f)
            ]
            if not files:
                raise FileNotFoundError(f"No entropy trajectory files found in {plots_dir}")
            files_with_x = [(f, int(re.search(r"entropy_trajectory_(\d+)\.csv", f).group(1))) for f in files]
        else:
            # Find all accuracy_trajectory_x.csv files
            files = [f for f in os.listdir(plots_dir) if f.startswith("accuracy_trajectory_") and f.endswith(".csv")]
            if not files:
                raise FileNotFoundError(f"No accuracy trajectory files found in {plots_dir}")
            print(f"Foudn the files {files}")
            files_with_x = [(f, int(re.search(r"accuracy_trajectory_(\d+)(?:_blocks_background)?\.csv", f).group(1))) for f in files]
        highest_file = max(files_with_x, key=lambda x: x[1])[0]
        return os.path.join(plots_dir, highest_file)
    else:
        plots_dir = experiment_dir / 'plots_best'
        if not plots_dir.exists():
            return None
        metric = (metric or '').lower()

        # first pass: metric-specific filenames
        files = list(os.listdir(plots_dir))
        csv_files = [f for f in files if f.lower().endswith('.csv')]
        for fname in csv_files:
            lf = fname.lower()
            if "distribution" in lf:
                continue  # skip distribuction CSVs, and only load standard metrics files
            if "early_exits" in lf:
                continue # skip early exiting summary CSVs
            if metric == 'accuracy' and ("acc" in lf or "accuracy" in lf):
                return plots_dir / fname
            if metric == 'loss' and 'loss' in lf:
                return plots_dir / fname
            if metric == 'entropy' and 'entropy' in lf:
                return plots_dir / fname

    return None


def pick_series(experiment_dir, metric: str = 'accuracy', last=True) -> Tuple[Dict[str, pd.Series], Optional[pd.Series], Optional[str], Optional[int]]:
    """Load one experiment's `metric` CSV.

    Returns (series, x, nn_name, every_number): train/test columns as {'train', 'test'} Series,
    the residual block index of each exit, the network name and the early-exit spacing M.
    All four are None if no CSV is found.
    """

    #get the .csv file

    csv_path = find_metric_csv(experiment_dir, metric=metric, last=last)
    if not csv_path:
        print(f"no csv {csv_path} in {experiment_dir} {last=}")
        return None, None, None, None
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"failed to read {csv_path}: {e}")
        return None, None, None, None

    hyperparameter_dict = load_hyperparameter_dict(experiment_dir)
    nn_name = get_resnet_name(hyperparameter_dict)

    every_number = get_every_x_exits(hyperparameter_dict)


    cols = {c.lower(): c for c in df.columns}

    # determine x-axis series ('layers' in the per-layer CSVs)
    x = None
    for key in ('layers', 'step', 'iteration', 'iter'):
        if key in cols:
            x = df[cols[key]]

            if key == 'layers':
                # get the x values corresponding to residual block indices
                x = np.array(x)
                x = x * every_number  # scale x-axis according to every-x-exits

            break

    # prefer metric-specific column names first (e.g. 'loss_train')
    metric = (metric or '').lower()
    series: Dict[str, pd.Series] = {}
    if metric:
        train_key = f"{metric}_train"
        val_key = f"{metric}_val"
        test_key = f"{metric}_test"
        if train_key in cols:
            series['train'] = df[cols[train_key]]
        if val_key in cols:
            series['test'] = df[cols[val_key]]
        elif test_key in cols:
            series['test'] = df[cols[test_key]]

    # generic fallbacks: any column containing 'train' / ('val'|'test'|'validation')
    if 'train' not in series:
        for k in cols:
            if 'train' in k:
                series['train'] = df[cols[k]]
                break
    if 'test' not in series:
        for k in cols:
            if ('val' in k or 'test' in k or 'validation' in k):
                series['test'] = df[cols[k]]
                break

    return series, x, nn_name, every_number

def get_current_legend_handles_labels(ax):
    legend = ax.get_legend()

    if legend is None:
        return ax.get_legend_handles_labels()

    try:
        handles = legend.legend_handles   # newer matplotlib
    except AttributeError:
        handles = legend.legendHandles    # older matplotlib

    labels = [text.get_text() for text in legend.get_texts()]

    return handles, labels

def improve_legend(ax):
    handles, labels = get_current_legend_handles_labels(ax)
    train_handles = []
    test_handles = []
    # Split existing legend handles by linestyle
    for h, lab in zip(handles, labels):
        #get the color of the handle
        if hasattr(h, "get_color"):
            # regular line
            color = h.get_color()
        elif hasattr(h, "patches") and len(h.patches) > 0:
            # bar container
            color = h.patches[0].get_facecolor()
        else:
            raise ValueError("Unknown handle type, cannot extract color for legend improvement.")

        if (hasattr(h, "get_linestyle") and h.get_linestyle()) == '--' or lab=="\u200b":
            test_handles.append((h, lab, color))
        else:
            train_handles.append((h, lab, color))

    # Sanity check: same number of networks
    assert len(test_handles) == len(train_handles)

    # organize both train and test by colors
    train_handles.sort(key=lambda x: x[2])
    test_handles.sort(key=lambda x: x[2])

    labels_train = [lab for _, lab, _ in train_handles]

    # indices that would sort labels alphabetically
    sort_idx = sorted(range(len(labels_train)), key=lambda i: labels_train[i])
    train_handles = [train_handles[i] for i in sort_idx]
    test_handles  = [test_handles[i]  for i in sort_idx]

    # -------------------------------------------------
    # Build new legend handles (2 columns)
    # -------------------------------------------------
    legend_handles = []

    # Header row prepend
    legend_handles.append(matplotlib.lines.Line2D([], [], linestyle='none', label=r'$\bf{Test}$'))
    legend_handles.extend([h for h, _, _ in test_handles])
    legend_handles.append(matplotlib.lines.Line2D([], [], linestyle='none', label=r'$\bf{Train}$'))
    legend_handles.extend([h for h, _, _ in train_handles])

    leg = ax.legend(
        handles=legend_handles,
        ncol=2,
        frameon=True,
        handlelength=2.0,
        columnspacing=0.0,
        framealpha=0.35,
        labelspacing=0.2,
        handletextpad=0.5,
        borderpad=0.3
    )

    for vpack in leg._legend_handle_box.get_children():
        for hpack in vpack.get_children()[:1]:  # get the first row
            hpack.get_children()[0].set_width(0)

            # Remove the handle box
            handle_box = hpack.get_children()[0]
            handle_box.set_width(0)
            handle_box.set_visible(False)

            # Repack with centered alignment
            hpack.align = "center"



def load_hyperparameter_dict(experiment_directory: Path) -> Dict:
    # If the provided path already includes a `version_0` component, assume the
    # `hyperparameters.json` is directly inside it; otherwise look for it inside
    # a `version_0` subfolder.
    try:
        parts = experiment_directory.parts
    except Exception:
        parts = tuple(str(experiment_directory).split(os.sep))

    if "version_0" in parts:
        hyperparameters_json = experiment_directory / "hyperparameters.json"
    else:
        hyperparameters_json = experiment_directory / "version_0" / "hyperparameters.json"
    
    if not hyperparameters_json.exists():
        raise FileNotFoundError(f"Could not find hyperparameters.json in {experiment_directory}")
    
    with open(hyperparameters_json, 'r') as f:
        hyperparameter_dict = json.load(f)
    
    return hyperparameter_dict

def get_every_x_exits(hyperparameter_dict: Dict) -> int:
    return hyperparameter_dict.get("nn_options", {}).get("every_x_exits", 1)


def get_num_blocks(hyperparameter_dict: Dict) -> Optional[List[int]]:
    """Return num_blocks per stage if known, else None.

    For PreActResNet: read from nn_options.num_blocks.
    """
    nn_options = hyperparameter_dict.get("nn_options", {})
    if "num_blocks" in nn_options:
        return list(nn_options["num_blocks"])
    return None


def stage_boundary_indices(num_blocks: List[int]) -> List[int]:
    """Cumulative-sum indices marking the exit AFTER each stage's last block."""
    out = []
    total = 0
    for n in num_blocks:
        total += n
        out.append(total)
    return out

def get_dataset_name(hyperparameter_dict: Dict) -> str:
    return hyperparameter_dict.get("dataset_name", "unknown")

def get_resnet_name(hyperparameter_dict: Dict) -> Optional[str]:
    resnet_name = None

    if "nn_type" in hyperparameter_dict:
        resnet_name = hyperparameter_dict["nn_type"]

    num_blocks = None
    try:
        num_blocks = hyperparameter_dict["nn_options"]["num_blocks"]
    except KeyError:
        pass
                
    if "PreActResNetCifar110" in resnet_name:

        # get the number of blocks in the model config
        blocks = sum(num_blocks) if num_blocks else None

        if blocks is not None:
            num_layers = blocks * 2 + 2
            resnet_name = f"ResNet-{num_layers}"
            resnet_name = f"N={blocks}"
        else:
            resnet_name = "ResNet-110"
            resnet_name = "N=54"

        if "homogeneous" in hyperparameter_dict.get("model_name", "").lower():
            resnet_name = resnet_name + " h"

    if resnet_name is None:
        print("Could not determine resnet name from hyperparameters.")

    return resnet_name

def aggregate_plots_by_gamma(directories: List[str], out_dir_postfix: Optional[str] = None, last: bool = False, figure_title: Optional[str] = None) -> None:
    """Aggregate plots for varying gamma values (stage_cost_weights).
    
    Discovers gamma-ablation runs and creates plots with gamma on the legend
    instead of varying network depths, one set of plots per early-exit spacing M.
    """
    runs_by_every = find_gamma_runs(directories)

    if len(runs_by_every) == 0:
        raise ValueError(f"No gamma-ablation runs found in {directories}. Expecting format: "
                        f"cifar10_resnet_110_gamma_ablation_every_<M>_stage_cost_<tag>_")

    for every_x_exits, gamma_runs in runs_by_every.items():
        print(f"Found {len(gamma_runs)} gamma-ablation runs with M={every_x_exits} in {directories}.")

        # Extract experiment directories
        experiments = [run_dir for _, run_dir in gamma_runs]

        experiments_hyperparameters = [load_hyperparameter_dict(exp) for exp in experiments]

        # determine unique resnet names and dataset names
        resnet_names = [get_resnet_name(hp) for hp in experiments_hyperparameters]
        dataset_names = [get_dataset_name(hp) for hp in experiments_hyperparameters]

        unique_datasets = set(dataset_names)
        if len(unique_datasets) != 1:
            print(f"Warning: multiple datasets found in experiments: {unique_datasets}")
        dataset_name = unique_datasets.pop() if unique_datasets else "mixed"

        unique_resnets = set(resnet_names)
        if len(unique_resnets) != 1:
            print(f"Warning: multiple resnet architectures found in experiments: {unique_resnets}")
        resnet_name = unique_resnets.pop() if unique_resnets else "mixed"

        # Create output directory
        out_dir = Path(f'./plots_aggregated/{dataset_name}_{resnet_name}_M={every_x_exits}_gamma_ablation')
        if out_dir_postfix:
            out_dir = out_dir.with_name(out_dir.name + f"_{out_dir_postfix}")
        out_dir.mkdir(parents=True, exist_ok=True)

        title_prefix = f"{dataset_name} {resnet_name} M={every_x_exits} Gamma Ablation"

        # Save the experiments that are included
        with open(out_dir / 'included_experiments.txt', 'w') as f:
            for gamma_val, exp in gamma_runs:
                f.write(f"gamma={gamma_val}: {exp}\n")

        print("Figure title:", figure_title)

        # Accuracy and loss trajectories labeled by gamma (paper Fig. 15).
        plot_aggregated_by_gamma(gamma_runs, out_dir=out_dir, title_prefix=title_prefix, metric='accuracy', last=last, figure_title=figure_title)
        plot_aggregated_by_gamma(gamma_runs, loss_scale='logarithmic', out_dir=out_dir, title_prefix=title_prefix, metric='loss', last=last, figure_title=figure_title)


def plot_aggregated_by_gamma(gamma_runs: List[Tuple[float, Path]], out_dir: Path, title_prefix: str = '', metric: str = 'accuracy', loss_scale: Optional[str] = None, show=False, last=False, figure_title: Optional[str] = None, legend: bool=True, stage_boudary_marker: bool=False) -> None:
    """Plot aggregated results with lines labeled by gamma value."""
    out_dir.mkdir(parents=True, exist_ok=True)

    zoom_width = 1.1
    fig, ax = plt.subplots(figsize=(6.4 * zoom_width, 4.8*0.75))

    # assign a consistent color per gamma value
    prop_cycle = plt.rcParams.get('axes.prop_cycle')
    colors = prop_cycle.by_key().get('color', []) if prop_cycle is not None else []

    found_any = False
    x_min: Optional[int] = None
    x_max: Optional[int] = None

    for i, (gamma_val, exp) in enumerate(gamma_runs):
        # get the series
        series_map, x, nn_name, every_number = pick_series(exp, metric=metric, last=last)
        
        if series_map is None:
            print(f"  Could not load series for gamma={gamma_val} in {exp}")
            continue

        # label generation: show gamma value
        label = f"γ={gamma_val}"

        color = colors[i % len(colors)]

        if 'train' in series_map:
            ax.plot(x, series_map['train'].values, label=f"{label}", color=color, linestyle='-', marker='.', markersize=4)
            found_any = True

        if 'test' in series_map:
            ax.plot(x, series_map['test'].values, color=color, linestyle="--", marker='d', markersize=3, label="\u200b")
            found_any = True

        if stage_boudary_marker:
            # Overlay stage-boundary markers (max-pool / channel-doubling positions).
            hyperparams = load_hyperparameter_dict(exp)
            num_blocks = get_num_blocks(hyperparams)
            if num_blocks is not None and 'train' in series_map:
                x_arr = np.asarray(x)
                y_arr = np.asarray(series_map['train'].values)
                idx_to_xpos = {int(round(v)): j for j, v in enumerate(x_arr)}
                boundary_xs, boundary_ys = [], []
                for k in stage_boundary_indices(num_blocks):
                    if k in idx_to_xpos:
                        j = idx_to_xpos[k]
                        boundary_xs.append(x_arr[j])
                        boundary_ys.append(y_arr[j])
                if boundary_xs:
                    ax.scatter(boundary_xs, boundary_ys, marker='*', s=130, color=color,
                            edgecolors='black', linewidths=0.6, zorder=5)

        # update global x range
        try:
            cur_min = int(np.min(x))
            cur_max = int(np.max(x))
            x_min = cur_min if x_min is None else min(x_min, cur_min)
            x_max = cur_max if x_max is None else max(x_max, cur_max)
        except Exception:
            pass


    if not found_any:
        print('No train/test series found to plot.')
        plt.close(fig)
        return

    # title and ylabel depending on metric
    title_extra = metric.title()
    if metric == 'loss' and loss_scale:
        title_extra = f"Loss ({loss_scale})"
    ax.set_xlabel('k (residual block index)')
    if metric == 'loss':
        ax.set_ylabel(r'Loss $\mathcal{L}\left(\hat{\mathbf{y}}_k\right)$')
    elif metric == 'entropy':
        ax.set_ylabel(r'Entropy $\mathcal{H}\left(\hat{\mathbf{y}}_k\right)$')
    else:
        ax.set_ylabel(r'Accuracy $\mathcal{A}\left(\hat{\mathbf{y}}_k\right)$')
    ax.grid(True)
    
    # set x-axis ticks at integer steps of 1 when possible
    if x_min is not None and x_max is not None and x_max >= x_min:
        try:
            ticks = np.arange(x_min, x_max + 1, 6)
            ax.set_xticks(ticks)
            ax.set_xlim(x_min, x_max)
        except Exception:
            pass
    
    # if user requested logarithmic loss, set y-axis to log scale
    if metric == 'loss' and loss_scale and loss_scale.lower().startswith('log'):
        ax.set_yscale('log')
    
    if figure_title is not None:
        metric_nice_str = {'accuracy': 'Accuracy', 'loss': 'Loss', 'entropy': 'Entropy'}.get(metric, metric.title())
        figure_title_w_metric = f"{figure_title} - {metric_nice_str}"
        print(f"Adding figure title {figure_title_w_metric}")
        fig.suptitle(figure_title_w_metric, fontsize=16)
    
    if legend:
        improve_legend(ax)
    else:
        # legend in separate file
        handles, labels = ax.get_legend_handles_labels()
        legend_fig, legend_ax = plt.subplots(figsize=(3, len(handles)*0.4))
        legend_ax.legend(handles, labels, loc='center')
        improve_legend(legend_ax)
        legend_ax.axis('off')
        legend_out_path = out_dir / f"{title_prefix.replace(' ', '_')}_{metric}_legend"
        legend_fig.savefig(legend_out_path.with_suffix('.png'), dpi=300)
        legend_fig.savefig(legend_out_path.with_suffix('.pdf'))
        plt.close(legend_fig)

    fig.tight_layout()
    
    metric_token = metric if metric != 'loss' else f"loss_{loss_scale or 'linear'}"
    last_str = "last_" if last else ""
    out_path = out_dir / f"{title_prefix.replace(' ', '_')}_{metric_token}_{last_str}_combined_gamma"

    out_path2 = gamma_runs[0][1].parent / f"aggregated_{title_prefix.replace(' ', '_')}_{metric_token}_{last_str}_combined_gamma"

    # save as both png and pdf
    fig.savefig(out_path.with_suffix('.png'), dpi=300)
    fig.savefig(out_path2.with_suffix('.png'), dpi=300)
    fig.savefig(out_path.with_suffix('.pdf'))
    fig.savefig(out_path2.with_suffix('.pdf'))

    if show:
        plt.show()
    else:
        plt.close(fig)
        print(f"Saved plot: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Aggregate and plot results for gamma ablation studies')

    parser.add_argument("directories", type=str, nargs='+', help="Directories containing gamma-ablation experiment folders")
    parser.add_argument("--out_dir_postfix", type=str)
    parser.add_argument("--last", action='store_true', help="Use only the last available metric CSV (with highest x) per experiment")
    parser.add_argument("--figure-title", type=str, default=None, help="Optional title prefix for the aggregated plot")

    args = parser.parse_args()
    print(f"Figure title: {args.figure_title}")

    aggregate_plots_by_gamma(args.directories, out_dir_postfix=args.out_dir_postfix, last=args.last, figure_title=args.figure_title)


if __name__ == '__main__':
    main()
