"""Validate the 1/gamma turnpike bound

This script:
  1. Discovers all gamma-ablation runs in the given search directories and groups them by
     the early-exit spacing M (`..._gamma_ablation_every_<M>_stage_cost_<tag>_...`).
  2. Reads the last-epoch per-layer training-loss CSV for each run.
  3. For eps in {0.1, ..., 0.5}, plots #Q_eps over gamma with a least-squares fit
     of A/gamma + B and reports R^2 (paper Fig. 6), one figure per M.
  4. Saves the figures to plots_aggregated/gamma_ablation_cifar10/counts_times_vs_gamma_epsilons_M=<M>.{pdf,png}.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "axes.titlesize": 13,
    "legend.framealpha": 0.4,
})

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


def find_gamma_runs(search_dirs):
    """Return {M: [(gamma, run_dir), ...]} with the runs of each early-exit spacing M sorted by gamma."""
    runs = {}
    for d in search_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for child in d.iterdir():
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


def load_last_epoch_loss(run_dir: Path):
    plots = run_dir / "version_0" / "plots"
    if not plots.exists():
        raise FileNotFoundError(f"No plots dir in {run_dir}")
    files = []
    for f in plots.iterdir():
        m = re.match(r"loss_trajectory_(\d+)_logarithmic\.csv$", f.name)
        if m:
            files.append((int(m.group(1)), f))
    if not files:
        raise FileNotFoundError(f"No loss_trajectory_*_logarithmic.csv in {plots}")
    files.sort()
    epoch, fpath = files[-1]
    df = pd.read_csv(fpath)
    return epoch, df["loss_train"].to_numpy(), df["loss_val"].to_numpy()


def linear_fit(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    A = np.column_stack([np.ones(len(x)), x]) # fit y = a + b*x
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = coef
    yhat = A @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(a), float(b), r2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dirs", nargs="+",
                        default=[os.path.join(os.environ.get("RESNET_TURNPIKE_DATA_DIR") or "./data", "tb_logs")],
                        help="Directories to search for gamma-ablation runs "
                             "(default: $RESNET_TURNPIKE_DATA_DIR/tb_logs, or ./data/tb_logs)")
    parser.add_argument("--out-dir",
                        default="./plots_aggregated/gamma_ablation_cifar10")
    args = parser.parse_args()

    runs_by_every = find_gamma_runs(args.search_dirs)
    if not runs_by_every:
        raise SystemExit(f"No gamma-ablation runs found in {args.search_dirs}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for every, runs in runs_by_every.items():
        print(f"\nFound {len(runs)} gamma-ablation runs with M={every}:")
        for gamma, run in runs:
            print(f"  gamma={gamma:<8g}  {run.name}")
        plot_counts_vs_gamma(runs, every, out_dir)
    print(f"\nWrote: {out_dir.resolve()}")


def plot_counts_vs_gamma(runs, every, out_dir: Path):
    """Plot #Q_eps over gamma for the runs of one early-exit spacing M."""
    per_run = []
    for gamma, run in runs:
        epoch, loss_train, loss_val = load_last_epoch_loss(run)
        per_run.append({
            "gamma": gamma,
            "loss_train": loss_train,
        })
    gamma_vals = np.array([float(r["gamma"]) for r in per_run])

    # ---------- #Q_ε vs γ with fitted A/γ + B, one line per ε (paper Fig. 6) ----------
    zoom_width = 1.1
    fig, ax = plt.subplots(figsize=(6.4 * zoom_width, 4.8*0.75))
    epsilon_targets = [0.1, 0.2, 0.3, 0.4, 0.5]
    colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(epsilon_targets)))
    for i, epsilon_target in enumerate(epsilon_targets):
        y_vals = np.array([
            int(np.sum(r["loss_train"] >= epsilon_target))
            for r in per_run
        ])
        
        fit_xs = np.linspace(gamma_vals.min(), gamma_vals.max(), 200)
        print(f"Fitting {gamma_vals} to {y_vals}")
        a_fit, b_fit, r2_fit = linear_fit(1/gamma_vals, y_vals)
        fit_ys = a_fit + b_fit/fit_xs
        print(f"Fit for #Q_ε={epsilon_target}:  A/γ + B  a={a_fit:.3g}, b={b_fit:.3g}, R²={r2_fit:.3f}")
        ax.plot(gamma_vals, y_vals, marker='o', linestyle='none', ms=6, color=colors[i],
                 label=rf'$\varepsilon$={epsilon_target:g}  ($R^2$={r2_fit:.3f})')
        ax.plot(fit_xs, fit_ys, linestyle='--', color=colors[i], linewidth=1.5)
        
    ax.set_xlabel(r'Stage cost loss weight $\gamma$')
    ax.set_ylabel(
        r'Cardinality non-turnpike set $\# \hat{{Q}}_{{\varepsilon}}$'
    )

    # Set y-axis ticks and limits: one less than the number of outputs (N/M + 1),
    # i.e. 0..54 in steps of 6 for N = 54, M = 1 and 0..9 in steps of 1 for M = 6.
    y_max = len(per_run[0]["loss_train"]) - 1
    ax.set_yticks(np.arange(0, y_max + 1, max(1, y_max // 9)))
    ax.set_ylim([0, y_max])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"counts_times_vs_gamma_epsilons_M={every}.pdf")
    fig.savefig(out_dir / f"counts_times_vs_gamma_epsilons_M={every}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
