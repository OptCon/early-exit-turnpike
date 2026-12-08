"""Aggregate per-run layer-wise metrics of several experiments into the paper's comparison plots.

Usage (example):
    python scripts/aggregate_results.py data/tb_logs/cifar10_resnet_{38,74,110}_stage_cost_002_seperate_parameters_* --last

Each positional argument is either an experiment directory (it contains `version_0/`) or a
directory whose subdirectories are experiments. Per experiment the script reads
`version_0/hyperparameters.json` and

  * with `--last`: the per-layer CSVs of the last plotted epoch in `version_0/plots/`,
  * without `--last`: the per-layer CSVs in `plots_best/` (written by turnpike_resnet.py
    for the best checkpoint after training), plus the early-exit threshold sweeps
    `plots_best/early_exit_similarity_thresholds_results_full_{standard,max_softmax}_untimed.json`.

It plots train/test accuracy and log-scale loss over the residual blocks and, if the
early-exit sweeps exist, early-exit accuracy and depth over the exit threshold. Figures are
written to `./plots_aggregated/<dataset>_every<M values>[_<postfix>]/`.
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



def find_experiment_dirs(directory: str) -> List[Path]:
    """Find experiment directories.

    If `directory` is itself an experiment directory (contains version_0/),
    treat it as a singleton. Otherwise list its subdirs.
    """
    base_path = Path(directory)
    if not base_path.exists() or not base_path.is_dir():
        return []
    if (base_path / "version_0").is_dir():
        return [base_path]
    exp_dirs = [p for p in base_path.iterdir() if p.is_dir()]
    return exp_dirs
    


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
    print(len(test_handles), len(train_handles))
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
        framealpha=0.35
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



def plot_aggregated(experiments: List[Path], out_dir: Path, title_prefix: str = '', metric: str = 'accuracy', loss_scale: Optional[str] = None, show=False, last=False, figure_title: Optional[str] = None, legend: bool=True, stage_boudary_marker: bool=False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    zoom_width = 1.1
    fig, ax = plt.subplots(figsize=(6.4 * zoom_width, 4.8*0.75))

    # assign a consistent color per resnet label
    prop_cycle = plt.rcParams.get('axes.prop_cycle')
    colors = prop_cycle.by_key().get('color', []) if prop_cycle is not None else []

    found_any = False
    x_min: Optional[int] = None
    x_max: Optional[int] = None
    # sort experiments by depth descending (resnet_NNN in dirname)
    def _resnet_num(p: Path) -> int:
        name = p.name.lower()
        m = re.search(r'resnet[_-]?(\d+)', name)
        return int(m.group(1)) if m else -1
    experiments = sorted(experiments, key=_resnet_num, reverse=True)


    # determine if there are varying every_x_exits values
    experiments_hyperparameters = [load_hyperparameter_dict(exp) for exp in experiments]
    # determine unique resnet names, dataset names, every_x_exits values
    resnet_names = [get_resnet_name(hp) for hp in experiments_hyperparameters]
    every_x_exits_values = [get_every_x_exits(hp) for hp in experiments_hyperparameters]

    varying_every_x_exits = len(set(every_x_exits_values)) > 1

    for i, exp in enumerate(experiments):

        # get the series
        series_map, x, nn_name, every_number = pick_series(exp, metric=metric, last=last)

        # label generation
        label = nn_name
        # label should contain only the resnet and every tokens, e.g. 'resnet_110 every6'
        if varying_every_x_exits:
            label += f", M={every_number}"

        color = colors[i % len(colors)]

        if 'train' in series_map:
            ax.plot(x, series_map['train'].values, label=f"{label}", color=color, linestyle='-', marker='.', markersize=4)
            found_any = True

        if 'test' in series_map:
            ax.plot(x, series_map['test'].values, color=color, linestyle="--", marker='d', markersize=3, label="\u200b")
            found_any = True

        if stage_boudary_marker:
            # Overlay stage-boundary markers (max-pool / channel-doubling positions).
            num_blocks = get_num_blocks(experiments_hyperparameters[i])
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

    fig.tight_layout()
    

    metric_token = metric if metric != 'loss' else f"loss_{loss_scale or 'linear'}"
    last_str = "last_" if last else ""
    out_path = out_dir / f"{title_prefix.replace(' ', '_')}_{metric_token}_{last_str}_combined"

    out_path2 = experiments[0].parent / f"aggregated_{title_prefix.replace(' ', '_')}_{metric_token}_{last_str}_combined" # also save in tb_logs parent dir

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
        if isinstance(nn_options["num_blocks"], list):
            return list(nn_options["num_blocks"])
        else:
            return [nn_options["num_blocks"]]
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

def pick_early_exit_data(experiment_dir: Path, full_early_exit: bool=True, criterion: str = 'standard', timed: bool = False) -> Tuple[Optional[List[float]], Optional[List[float]], Optional[List[float]], Optional[List[float]], Optional[List[float]]]:
    best_dir = experiment_dir / 'plots_best'
    if not best_dir.exists():
        print(f"No plots_best directory in {experiment_dir}, cannot pick early exit data.")
        return None, None, None, None, None, None, None
    results_file_name = f"early_exit_similarity_thresholds_results_" + ("partial" if not full_early_exit else "full")  + "_" + criterion + ("" if timed else "_untimed") + ".json"
    results_file = best_dir / results_file_name
    if not results_file.exists():
        print(f"No early exit results file {results_file_name} in {best_dir}, cannot pick early exit data.")
        return None, None, None, None, None, None, None
    json_data = json.load(open(results_file, 'r'))
    results_train = json_data.get("results_train", {})
    results_test = json_data.get("results_val", {})

    print(results_file_name)
    def extract_data(results):
        thresholds = []
        accuracy = []
        num_blocks = []
        histogram = []
        for threshold, results in results.items():
            thresholds.append(float(threshold))
            accuracy.append(results.get("accuracy", 0.0))
            num_blocks.append(results.get("num_rb", 0.0))
            histogram.append(results.get("num_rbs_histogram", []))

        return thresholds, accuracy, num_blocks, histogram

    thresholds, accuracy_train, num_blocks_train, histogram_train = extract_data(results_train)
    thresholds_test, accuracy_test, num_blocks_test, histogram_test = extract_data(results_test)
    assert thresholds_test == thresholds, "Train and test thresholds do not match"

    return thresholds, accuracy_train, num_blocks_train, histogram_train, accuracy_test, num_blocks_test, histogram_test

def plot_aggregated_early_exits(experiments: List[Path], out_dir: Path, title_prefix: str = '', metric: str = 'accuracy', loss_scale: Optional[str] = None, show=False, last=False, figure_title: Optional[str] = None, full_early_exit: bool = True, criterion: str = 'standard', timed: bool = False, legend: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    zoom_width = 1.1
    fig, ax = plt.subplots(figsize=(6.4 * zoom_width, 4.8*0.75))

    # assign a consistent color per resnet label
    prop_cycle = plt.rcParams.get('axes.prop_cycle')
    colors = prop_cycle.by_key().get('color', []) if prop_cycle is not None else []

    found_any = False
    x_min: Optional[int] = None
    x_max: Optional[int] = None
    # sort experiments by depth descending (resnet_NNN in dirname)
    def _resnet_num(p: Path) -> int:
        name = p.name.lower()
        m = re.search(r'resnet[_-]?(\d+)', name)
        return int(m.group(1)) if m else -1
    experiments = sorted(experiments, key=_resnet_num, reverse=True)


    # determine if there are varying every_x_exits values
    experiments_hyperparameters = [load_hyperparameter_dict(exp) for exp in experiments]
    # determine unique resnet names, dataset names, every_x_exits values
    resnet_names = [get_resnet_name(hp) for hp in experiments_hyperparameters]
    early_exit_data = [pick_early_exit_data(exp, full_early_exit, criterion, timed) for exp in experiments]

    every_x_exits_values = [get_every_x_exits(hp) for hp in experiments_hyperparameters]
    varying_every_x_exits = len(set(every_x_exits_values)) > 1

    for i, (nn_name, every_number, (thresholds, 
                                    accuracy_train, num_blocks_train, histogram_train, 
                                    accuracy_test, num_blocks_test, histogram_test)) in enumerate(zip(resnet_names, every_x_exits_values, early_exit_data)):
        if thresholds is None:
            continue
        # label generation
        label = nn_name
        # label should contain only the resnet and every tokens, e.g. 'resnet_110 every6'
        if varying_every_x_exits:
            label += f", M={every_number}"
        if metric == "accuracy":
            ax.plot(thresholds, accuracy_train, label=label, color=colors[i % len(colors)], linestyle='-', marker='.', markersize=4)
            ax.plot(thresholds, accuracy_test, label="\u200b", color=colors[i % len(colors)], linestyle="--", marker='d', markersize=3)
        elif metric == "num_blocks":
            ax.plot(thresholds, np.array(num_blocks_train) * every_number, label=label, color=colors[i % len(colors)], linestyle='-', marker='.', markersize=4)
            ax.plot(thresholds, np.array(num_blocks_test) * every_number, label="\u200b", color=colors[i % len(colors)], linestyle="--", marker='d', markersize=3) 

    criterion_nice_str = "Max softmax probability complement" if criterion == "max_softmax" else "Entropy"
    ax.set_xlabel(f'{criterion_nice_str} threshold $T$')
    ax.set_ylabel(r'Early-exit accuracy' if metric == 'accuracy' else r'Early-exit depth')
    if figure_title is not None:
        metric_nice_str = "Accuracy" if metric == 'accuracy' else f"Loss"
        figure_title_w_metric = f"{figure_title} - {metric_nice_str}"
        print(f"Adding figure title {figure_title_w_metric}")
        fig.suptitle(figure_title_w_metric, fontsize=16)

    if metric == 'num_blocks':   
        ax.set_yticks([0, 6, 12, 18, 24, 30, 36, 42, 48, 54])
    elif metric == 'accuracy':
        # set y-ticks every 0.1
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    ax.grid(True)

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
    
    fig.tight_layout()

    # get the save paths
    metric_token = metric if metric != 'loss' else f"loss_{loss_scale or 'linear'}"
    last_str = "last_" if last else ""

    full_early_exit_str = "full" if full_early_exit else "partial"

    out_filename = f"aggregated_{title_prefix.replace(' ', '_')}_{metric_token}_{last_str}_combined_{full_early_exit_str}_{criterion}" # also save in tb_logs parent dir

    out_path = out_dir / out_filename
    out_path2 = experiments[0].parent / out_filename # also save in tb_logs parent dir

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

def aggregate_plots(directories: List[str], out_dir_postfix: Optional[str] = None, last: bool = False, figure_title: Optional[str] = None, legend: bool = True) -> None:
    experiments = [find_experiment_dirs(directory) for directory in directories]
    experiments = [exp for sublist in experiments for exp in sublist]  # flatten list

    print(f"Found experiment {experiments} in {directories}.")
    if len(experiments) == 0:
        raise ValueError(f"No experiment directories found in {directories}.")

    experiments_plots_best_dirs = [exp / 'plots_best' for exp in experiments if (exp / 'plots_best').exists()]
    
    experiments_hyperparameters = [load_hyperparameter_dict(exp) for exp in experiments]

    # determine unique resnet names, dataset names, every_x_exits values
    resnet_names = [get_resnet_name(hp) for hp in experiments_hyperparameters]
    dataset_names = [get_dataset_name(hp) for hp in experiments_hyperparameters]
    every_x_exits_values = [get_every_x_exits(hp) for hp in experiments_hyperparameters]

    unique_datasets = set(dataset_names)
    if len(unique_datasets) != 1:
        raise ValueError(f"Warning: multiple datasets found in experiments: {unique_datasets}")
    dataset_name = unique_datasets.pop()

    # get the correct save path
    every_x_exits_values = set(every_x_exits_values)
    every_x_exits_str = "_".join([str(v) for v in every_x_exits_values])
    out_dir = Path(f'./plots_aggregated/{dataset_name}_every{every_x_exits_str}')
    if out_dir_postfix:
        out_dir = out_dir.with_name(out_dir.name + f"_{out_dir_postfix}")
    out_dir.mkdir(parents=True, exist_ok=True)
    title_prefix = f"{dataset_name} Early Exit Every-{every_x_exits_str}"
    # also save the experiments that are included
    with open(out_dir / 'included_experiments.txt', 'w') as f:
        for exp in experiments:
            f.write(f"{exp}\n")
    print("Figure title:", figure_title)
    # Layer-wise accuracy and loss trajectories (paper Figs. 1b, 4a, 7, 8, 9, 10, 14).
    plot_aggregated(experiments, out_dir=out_dir, title_prefix=title_prefix, metric='accuracy', last=last, figure_title=figure_title, legend=legend)
    plot_aggregated(experiments, loss_scale='logarithmic', out_dir=out_dir, title_prefix=title_prefix, metric='loss', last=last, figure_title=figure_title, legend=legend)

    # Early-exit accuracy and depth over exit thresholds (paper Figs. 4b, 12, 13).
    # criterion "standard" is the entropy criterion, "max_softmax" the max softmax probability complement.
    # Skipped if no experiment has the _full_standard_untimed json (the variant pick_early_exit_data reads by default).
    has_ee_json = any(
        (exp / 'plots_best' / 'early_exit_similarity_thresholds_results_full_standard_untimed.json').exists()
        for exp in experiments
    )
    if has_ee_json:
        plot_aggregated_early_exits(experiments, out_dir=out_dir, title_prefix=title_prefix, metric='accuracy', last=last, figure_title=figure_title, legend=legend)
        plot_aggregated_early_exits(experiments, out_dir=out_dir, title_prefix=title_prefix, metric='num_blocks', last=last, figure_title=figure_title, legend=legend)
        plot_aggregated_early_exits(experiments, out_dir=out_dir, title_prefix=title_prefix, metric='accuracy', last=last, figure_title=figure_title, criterion="max_softmax", legend=legend)
        plot_aggregated_early_exits(experiments, out_dir=out_dir, title_prefix=title_prefix, metric='num_blocks', last=last, figure_title=figure_title, criterion="max_softmax", legend=legend)
    else:
        print("Skipping early-exit threshold plots: no plots_best/early_exit_similarity_thresholds_results_*.json found.")

def main() -> None:
    parser = argparse.ArgumentParser(description='Aggregate CSVs and plot train/test curves for chosen metric')

    parser.add_argument("directories", type=str, nargs='+', help="Directories containing experiment subfolders with plots_best CSVs")
    parser.add_argument("--out_dir_postfix", type=str)
    parser.add_argument("--last", action='store_true', help="Use only the last available metric CSV (with highest x) per experiment")
    parser.add_argument("--figure-title", type=str, default=None, help="Optional title prefix for the aggregated plot")
    parser.add_argument("--no-legend", dest='legend', action='store_false', help="Whether to include legends in the plots")

    args = parser.parse_args()
    print(f"Figure title {args.figure_title}")

    aggregate_plots(args.directories, out_dir_postfix=args.out_dir_postfix, last=args.last, figure_title=args.figure_title, legend=args.legend)



if __name__ == '__main__':
    main()
