#!/usr/bin/env python3
"""
Finite-horizon LQ OCP with CasADi and turnpike visualization.

System:
  x_{k+1} = 2 x_k + u_k

Stage cost:
  (x_k - 2)^2 + u_k^2

Includes:
  - optimal steady-state computation
  - overlay plots for varying horizon lengths
  - LaTeX-formatted labels and annotations
  - PDF + PNG export (paper quality)
"""

import os
import casadi as ca
from matplotlib.ticker import MultipleLocator
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import MultipleLocator


def solve_lq_ocp(N=20, x0=0.0, u_min=None, u_max=None, x_min=None, x_max=None):
    opti = ca.Opti()

    x = opti.variable(N + 1)
    u = opti.variable(N)

    J = 0
    for k in range(N):
        J += (x[k] - 2.0) ** 2 + u[k] ** 2
    opti.minimize(J)

    opti.subject_to(x[0] == x0)
    for k in range(N):
        opti.subject_to(x[k + 1] == 2.0 * x[k] + u[k])

    if u_min is not None:
        opti.subject_to(u >= u_min)
    if u_max is not None:
        opti.subject_to(u <= u_max)
    if x_min is not None:
        opti.subject_to(x >= x_min)
    if x_max is not None:
        opti.subject_to(x <= x_max)

    opti.set_initial(x, np.linspace(x0, 1.0, N + 1))
    opti.set_initial(u, 0.0)

    opti.solver("ipopt", {"print_time": False}, {"print_level": 0})
    sol = opti.solve()

    return (
        np.array(sol.value(x)).reshape(-1),
        np.array(sol.value(u)).reshape(-1),
        float(sol.value(J)),
    )


def solve_optimal_steady_state():
    """
    min (x_s - 2)^2 + u_s^2
    s.t. x_s = 2 x_s + u_s
    """
    opti = ca.Opti()
    xs = opti.variable()
    us = opti.variable()

    opti.minimize((xs - 2.0) ** 2 + us ** 2)
    opti.subject_to(xs == 2.0 * xs + us)

    opti.set_initial(xs, 0.5)
    opti.set_initial(us, -0.5)

    opti.solver("ipopt", {"print_time": False}, {"print_level": 0})
    sol = opti.solve()

    return float(sol.value(xs)), float(sol.value(us))


def plot_varying_horizons(
    N_list,
    x0=0.0,
    u_min=None,
    u_max=None,
    show_legend=False,
    same_color=True,
    color="C0",
    alpha=0.35,
    figsize=(5.0, 3.,),
    save=True,
    save_dir="basic_turnpike_ocp",
    filename="lq_ocp_varying_horizons",
    dpi=300,
):
    # LaTeX-style plotting defaults
    plt.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
    })

    xs_star, us_star = solve_optimal_steady_state()
    print(
        rf"Optimal steady state: "
        rf"$x_s^\star = {xs_star:.6f}$, "
        rf"$u_s^\star = {us_star:.6f}$"
    )

    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True)

    axs[0].axhline(xs_star, linestyle="--", linewidth=2.6, label=r"$x_s^\star$", color="tab:red")
    axs[1].axhline(us_star, linestyle="--", linewidth=2.6, label=r"$u_s^\star$", color="tab:red")

    for i, N in enumerate(N_list):
        x_opt, u_opt, _ = solve_lq_ocp(N=N, x0=x0, u_min=u_min, u_max=u_max)

        kx = np.arange(N + 1)
        ku = np.arange(N)

        c = color if same_color else f"C{i % 10}"
        label = rf"$N={N}$" if show_legend else None

        axs[0].plot(kx, x_opt, color=c, alpha=alpha, linewidth=1.6, label=label)
        axs[1].step(ku, u_opt, where="post", color=c, alpha=alpha, linewidth=1.6, label=label)

    axs[0].set_ylabel(r"$x_k$")
    axs[0].grid(True)
    axs[0].yaxis.set_major_locator(MultipleLocator(1))

    axs[1].set_ylabel(r"$w_k$")
    axs[1].set_xlabel(r"Time step $k$")
    axs[1].set_xlim([0, max(N_list)])
    axs[1].grid(True)
    axs[1].yaxis.set_major_locator(MultipleLocator(1))
    if show_legend:
        axs[0].legend(loc="best", frameon=True)
    else:
        # Force draw so limits are available
        fig.canvas.draw()

        # State subplot
        xlim = axs[0].get_xlim()
        ylim = axs[0].get_ylim()
        y_offset = 0.02 * (ylim[1] - ylim[0])

        axs[0].text(
            xlim[1],
            xs_star + y_offset,
            r"$x_s^\star$",
            ha="right",
            va="bottom",
        )

        # Control subplot
        xlim = axs[1].get_xlim()
        ylim = axs[1].get_ylim()
        y_offset = 0.02 * (ylim[1] - ylim[0])

        axs[1].text(
            xlim[1],
            us_star + y_offset,
            r"$u_s^\star$",
            ha="right",
            va="bottom",
        )

        # N labels
        for N in N_list:
            axs[0].text(
                N - 1.0,
                4.5,
                rf"$N={N}$",
                ha="right",
                va="center",
                fontsize=7,
            )

    fig.align_ylabels(axs)
    fig.tight_layout()

    if save:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{filename}.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(save_dir, f"{filename}.png"),
                    dpi=dpi, bbox_inches="tight")

    plt.show()
    return fig, axs


def main():
    plot_varying_horizons(
        N_list=[5, 10, 15, 20, 25, 30, 35, 40],
        x0=0.0,
        u_min=-10,
        u_max=10,
        show_legend=False,
    )


if __name__ == "__main__":
    main()


""""
Other ideas state constraint, 
"""