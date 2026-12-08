"""Layer-wise loss, entropy and SDN confusion (L1 distance to the final prediction) of one
experiment, conditioned on whether the final prediction is correct (paper Figs. 5 and 11).

Reads the CSVs that turnpike_resnet.py writes to `<experiment>/plots_best/` after training (paper figures:
the CIFAR-10 N=54, M=1 run). With `--last`, reads the end-of-training CSVs in
`<experiment>/version_0/plots/` instead.

Usage:
    python scripts/plot_nice_loss_by_classification.py <experiment_dir> [--out-dir DIR]
    python scripts/plot_nice_loss_by_classification.py <experiment_dir> --last --epoch 165
"""
import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


def csv_file_names(epoch: int = 0) -> dict:
    """CSV file names per metric; `epoch` is the epoch number embedded in the file names."""
    return {
        "loss": f"loss_trajectory_early_exits_{epoch}_.csv",
        "loss_all": f"loss_trajectory_{epoch}_logarithmic.csv",
        "entropy": f"entropy_trajectory_early_exits_{epoch}_.csv",
        "entropy_all": f"entropy_trajectory_{epoch}.csv",
        "l1_distance": f"l1_distance_trajectory_{epoch}.csv",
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

def improve_legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    train_handles = []
    test_handles = []
    # Split existing legend handles by linestyle
    for h, lab in zip(handles, labels):
        if h.get_linestyle() == '--':
            test_handles.append((h, lab))
        else:
            train_handles.append((h, lab))

        #get the color of the handle
        color = h.get_color()



    # organize both train and test by colors
    train_handles.sort(key=lambda x: x[0].get_color())
    test_handles.sort(key=lambda x: x[0].get_color())

    labels_train = [lab for _, lab in train_handles]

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
    legend_handles.extend([h for h, _ in test_handles])
    legend_handles.append(matplotlib.lines.Line2D([], [], linestyle='none', label=r'$\bf{Train}$'))
    legend_handles.extend([h for h, _ in train_handles])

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

def extract_data_tuple(experiment_dir: Path, metric: str = "loss", epoch: int = 0):
    """
    Returns (columns, metric), where `columns` yields pandas Series ordered by layer:
    layers, train_correct, train_false, test_correct, test_false, train_all, test_all.
    """

    csv_files = csv_file_names(epoch)
    file_path = experiment_dir / csv_files[metric]

    df = pd.read_csv(file_path).sort_values("layers")



    print(df.columns)

    if metric == "l1_distance":
        # no trajectory in name
        column_names = [
            "layers",
            f"{metric}_train_correct",
            f"{metric}_train_false",
            f"{metric}_val_correct",
            f"{metric}_val_false",
            f"{metric}_train_all",
            f"{metric}_val_all",
        ]
    else:
        # rename the columns in the df 
        df = df.rename(columns={
            f"{metric}_trajectory_train": f"{metric}_trajectory_train_correct",
            f"{metric}_trajectory_val": f"{metric}_trajectory_val_correct",
        })

        column_names = [
            "layers",
            f"{metric}_trajectory_train_correct",
            f"{metric}_trajectory_train_false",
            f"{metric}_trajectory_val_correct",
            f"{metric}_trajectory_val_false",
            f"{metric}_train",
            f"{metric}_val",
        ]

    if metric != "l1_distance":
        file_path_all = experiment_dir / csv_files[f"{metric}_all"]
        df_all = pd.read_csv(file_path_all).sort_values("layers")

        # sanity check that layers are the same
        assert (df["layers"] == df_all["layers"]).all(), "Layer mismatch between main and all csv files"

        # merge the two dataframes on the layers column
        df = df.merge(df_all, on="layers")


    # extract the columns
    data = (df[col] for col in column_names)

    return data, metric



def plot_4_loss_trajectories(
    experiment_dir: Path,
    metric: str = "loss",
    out_path: Optional[Path] = None,
    title: str = "",
    loss_scale: Optional[str] = None,
    show: bool = False,
    figure_title: Optional[str] = None,
    include_all: bool = False,
    epoch: int = 0,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:

    (x, train_c, train_f, test_c, test_f, train, test), metric_in_file = extract_data_tuple(experiment_dir, metric=metric, epoch=epoch)

    zoom_width = 1.1
    fig, ax = plt.subplots(figsize=(6.4*zoom_width, 4.8 * 0.75))

    # --- IMPORTANT: linestyle encodes train/test ---
    # --- color encodes correct/false ---


    ax.plot(
        x, test_c.values,
        color="tab:blue", linestyle="--", marker="d",
        markersize=3, label="\u200b"
    )

    if include_all:
        ax.plot(
            x, train.values,
            color="tab:green", linestyle="-", marker="d",
            markersize=3, label="All"
        )

    else:
        ax.plot(
            x, train_c.values,
            color="tab:blue", linestyle="-", marker=".",
            markersize=4, label="Correct"
        )

        ax.plot(
            x, train_f.values,
            color="tab:red", linestyle="-", marker=".",
            markersize=4, label="False"
        )

    ax.plot(
        x, test_f.values,
        color="tab:red", linestyle="--", marker="d",
        markersize=3, label="\u200b"
    )

    if title:
        ax.set_title(title)

    ax.set_xlabel("k (residual block index)")

    y_label_dict = {
        "l1_distance": r"Confusion $D_k = \|  \hat{p}(\mathbf{y}_N)  -\hat{p}(\mathbf{y}_k) \|$",
        "loss": r"Loss $\mathcal{L}\left(\hat{\mathbf{y}}_k\right)$",
        "accuracy": r"Accuracy $Acc\left(\hat{\mathbf{y}}_k\right)$",
        "entropy": r"Entropy $\mathcal{H}\left(\hat{\mathbf{y}}_k\right)$",
    }
    ax.set_ylabel(y_label_dict.get(metric_in_file, metric_in_file))

    ax.grid(True)

    if len(x) > 0:
        x_min, x_max = int(x.min()), int(x.max())
        ax.set_xticks(range(x_min, x_max + 1, 6))
        ax.set_xlim(x_min, x_max)

    if loss_scale and loss_scale.lower().startswith("log"):
        ax.set_yscale("log")
        
    improve_legend(ax)

    if figure_title is not None:
        metric_dict = {
            "loss": "Loss",
            "accuracy": "Accuracy",
            "entropy": "Entropy",
            "l1_distance": "L1 Distance"
        }
        metric_nice_str = metric_dict.get(metric_in_file, metric_in_file)
        figure_title_w_metric = f"{figure_title} - {metric_nice_str}"
        print(f"Adding figure title {figure_title_w_metric}")
        fig.suptitle(figure_title, fontsize=16)

    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path.with_suffix(".png"), dpi=300)
        fig.savefig(out_path.with_suffix(".pdf"))

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot layer-wise loss, entropy and L1 distance of one experiment, "
                    "conditioned on whether the final prediction is correct.")
    parser.add_argument("experiment_dir", type=Path,
                        help="Experiment directory containing plots_best/ (or version_0/plots/ with --last)")
    parser.add_argument("--last", action="store_true",
                        help="Read the end-of-training CSVs in version_0/plots/ instead of plots_best/")
    parser.add_argument("--epoch", type=int, default=None,
                        help="Epoch number in the CSV file names (default: 0; required with --last, e.g. 165)")
    parser.add_argument("--out-dir", type=Path, default=Path("plots_aggregated/conditioned_by_classification"),
                        help="Output directory for the PNG/PDF figures (default: %(default)s)")
    args = parser.parse_args()

    if args.last and args.epoch is None:
        parser.error("--epoch is required with --last (the final epoch, e.g. 165)")
    epoch = args.epoch if args.epoch is not None else 0

    plots_dir = args.experiment_dir / ("version_0/plots" if args.last else "plots_best")
    if not plots_dir.is_dir():
        parser.error(f"{plots_dir} does not exist")

    for metric in ("loss", "entropy", "l1_distance"):
        plot_4_loss_trajectories(
            plots_dir,
            metric,
            args.out_dir / f"{metric}_trajectories_by_classification.png",
            loss_scale="log",
            epoch=epoch,
        )


if __name__ == "__main__":
    main()
