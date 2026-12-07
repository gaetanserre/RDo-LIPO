"""Figure presenting LIPO, run from Python through the Lean module `lipo`.

`lipo.lipo(f, kappa, a, b, n)` maximizes the Python function `f`, assumed `kappa`-Lipschitz, on
`[a, b)`, until `n` evaluations of `f`. It returns the evaluated points `(x, f(x))` in order. With
an infinite Lipschitz constant, every candidate is accepted and LIPO is pure random search, so the
same function gives the baseline. Each call uses the global generator of Variates, so the figure
changes slightly from one run to the next. The panel on the idea shows, among a few runs, the one
whose evaluated points are the most spread out.

Usage: uv run python figure_lipo.py
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

import lipo

# Objective: the negation of problem 02 of Gavana's 1D benchmark, on [2.7, 7.5).
A, B = 2.7, 7.5
KAPPA = 1 + 10 / 3  # sup |f'|
X_GRID = np.linspace(A, B, 2000)


def f(x):
    return -(math.sin(x) + math.sin(10 * x / 3))


F_GRID = -(np.sin(X_GRID) + np.sin(10 * X_GRID / 3))


def maximizer():
    """The maximizer of `f`, from the grid, refined by Newton's method on `f'`."""
    x = X_GRID[np.argmax(F_GRID)]
    for _ in range(20):
        d1 = -(math.cos(x) + 10 / 3 * math.cos(10 * x / 3))
        d2 = math.sin(x) + 100 / 9 * math.sin(10 * x / 3)
        x -= d1 / d2
    return x


X_STAR = maximizer()
F_STAR = f(X_STAR)

T_IDEA = 6  # evaluations in the panel on the idea
IDEA_RUNS = 50  # runs among which the panel on the idea is chosen
N_PATH = 30  # evaluations in the panel on the evaluated points
N_CONV = 60  # evaluations in the panel on convergence
RUNS = 200  # independent runs per algorithm

# Palette (validated: blue/orange pass the CVD and normal-vision checks, orange needs labels).
BLUE, BLUE_FILL = "#257de0", "#cce3fd"
ORANGE = "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = Path(__file__).parent / "assets"


def style():
    plt.rcParams.update(
        {
            "font.family": ["Fira Sans", "Adwaita Sans", "DejaVu Sans"],
            "mathtext.fontset": "cm",
            "font.size": 10.5,
            "text.color": INK,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 12.5,
            "axes.titleweight": "medium",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "legend.frameon": True,
            "legend.framealpha": 1,
            "legend.facecolor": "white",
            "legend.edgecolor": "none",
            "legend.fontsize": 9.5,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "savefig.facecolor": "white",
        }
    )


def run_lipo(n, kappa=KAPPA):
    """Run LIPO from Lean, checking that `f` is called once per returned point."""
    calls = 0

    def counted(x):
        nonlocal calls
        calls += 1
        return f(x)

    points = np.array(lipo.lipo(counted, kappa, A, B, n))
    assert calls == len(points) == n
    return points


def upper_bound(points, x):
    """The Lipschitz upper bound min_i f(X_i) + kappa |x - X_i| of LIPO."""
    return np.min(
        points[:, 1][:, None] + KAPPA * np.abs(x[None, :] - points[:, 0][:, None]),
        axis=0,
    )


def spans(mask, x):
    """The intervals of `x` where `mask` holds."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(x[i], x[j - 1]) for i, j in zip(edges[::2], edges[1::2])]


def panel_idea(ax, points):
    bound = upper_bound(points, X_GRID)
    best = points[:, 1].max()
    for lo, hi in spans(bound >= best, X_GRID):
        ax.axvspan(lo, hi, color=GRID, alpha=0.7, lw=0)
    ax.fill_between(X_GRID, F_GRID, bound, color=BLUE_FILL, alpha=0.55, lw=0)
    ax.plot(X_GRID, F_GRID, color=INK_2)
    ax.plot(X_GRID, bound, color=BLUE)
    ax.axhline(best, color=INK_2, lw=1, ls=(0, (3, 3)))
    ax.plot(
        points[:, 0],
        points[:, 1],
        "o",
        color=BLUE,
        ms=7,
        mec="white",
        mew=2,
        zorder=4,
        clip_on=False,
    )
    ax.text(
        1.01,
        best,
        "best\nvalue",
        transform=ax.get_yaxis_transform(),
        color=INK_2,
        fontsize=9,
        va="center",
        linespacing=1.2,
    )
    # The top of the axes is kept free above the bound for this label.
    ax.text(
        0.02,
        0.98,
        "upper bound  " r"$\mathrm{min}_i\, f(X_i) + \kappa\,|x - X_i|$",
        transform=ax.transAxes,
        color=INK,
        fontsize=9.5,
        va="top",
    )
    ax.text(6.2, -1.5, r"$f$", color=INK_2, fontsize=11, ha="center")
    ax.text(
        0,
        -0.2,
        "Gray: the potential maximizers,\nthe only candidates whose value is computed.",
        transform=ax.transAxes,
        color=INK_2,
        fontsize=9.5,
        va="top",
        linespacing=1.4,
    )
    ax.set(
        xlim=(A, B),
        ylim=(-2.2, max(5.6, bound.max() + 1.2)),
        xlabel=r"$x$",
        ylabel=r"$f(x)$",
        title=rf"The idea, after $t = {T_IDEA}$ evaluations",
    )
    ax.grid(axis="x", visible=False)


def panel_path(ax, lipo_points, prs_points):
    t = np.arange(1, N_PATH + 1)
    ax.axvline(X_STAR, color=INK_2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(X_STAR + 0.06, N_PATH + 1.2, r"$x^\star$", color=INK_2, fontsize=10)
    ax.plot(
        prs_points[:, 0],
        t,
        "o",
        color=ORANGE,
        ms=6.5,
        mec="white",
        mew=1.5,
        zorder=3,
        label="pure random search",
    )
    ax.plot(
        lipo_points[:, 0],
        t,
        "o",
        color=BLUE,
        ms=6.5,
        mec="white",
        mew=1.5,
        zorder=4,
        label=rf"LIPO  ($\kappa = {KAPPA:.2f}$)",
    )
    ax.set(
        xlim=(A - 0.1, B + 0.1),
        ylim=(0, N_PATH + 3),
        xlabel=r"evaluated point $X_t$",
        ylabel=r"evaluation $t$",
        title="Where the evaluations go",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.17), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)


def regrets(kappa):
    """Regrets f* - max_{i <= t} f(X_i), one row per run."""
    return np.array(
        [
            F_STAR - np.maximum.accumulate(run_lipo(N_CONV, kappa)[:, 1])
            for _ in range(RUNS)
        ]
    )


def panel_convergence(ax, reg_lipo, reg_prs):
    t = np.arange(1, N_CONV + 1)
    floor = 1e-12  # a regret of 0 stays on the log scale
    for reg, color, label in (
        (reg_prs, ORANGE, "pure random search"),
        (reg_lipo, BLUE, "LIPO"),
    ):
        reg = np.maximum(reg, floor)
        lo, hi = np.quantile(reg, [0.1, 0.9], axis=0)
        med = np.median(reg, axis=0)
        ax.fill_between(t, lo, hi, color=color, alpha=0.14, lw=0)
        ax.plot(t, med, color=color)
        ax.plot(t[-1], med[-1], "o", color=color, ms=6.5, mec="white", mew=2)
        ax.text(t[-1] + 1.5, med[-1], label, color=INK, fontsize=9.5, va="center")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set(
        xlim=(0, N_CONV + 22),
        xlabel=r"number of evaluations $t$",
        ylabel=r"regret  $f^\star - \mathrm{max}_{i \leq t}\, f(X_i)$",
        title=f"Convergence: median and 10–90% over {RUNS} runs",
    )


def main():
    style()
    OUT.mkdir(exist_ok=True)
    idea = min(
        (run_lipo(T_IDEA) for _ in range(IDEA_RUNS)),
        key=lambda p: upper_bound(p, X_GRID).max(),
    )
    path_lipo, path_prs = run_lipo(N_PATH), run_lipo(N_PATH, math.inf)
    reg_lipo, reg_prs = regrets(KAPPA), regrets(math.inf)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"wspace": 0.28})
    panel_idea(axes[0], idea)
    panel_path(axes[1], path_lipo, path_prs)
    panel_convergence(axes[2], reg_lipo, reg_prs)
    fig.text(
        0.07,
        1.04,
        "LIPO, written in Lean, run from Python",
        fontsize=17,
        weight="semibold",
        color=INK,
    )
    fig.text(
        0.07,
        0.975,
        r"Maximizing $f(x) = -\sin x - \sin(10x/3)$ on $[2.7, 7.5)$, "
        rf"which is $\kappa$-Lipschitz with $\kappa = 1 + 10/3$.  "
        r"The candidates are uniform. A candidate is evaluated only if the Lipschitz "
        r"upper bound reaches the best value.",
        fontsize=11,
        color=INK_2,
    )
    fig.savefig(OUT / f"lipo.svg", bbox_inches="tight", pad_inches=0.3)
    print(f"x* = {X_STAR:.4f}, f* = {F_STAR:.4f}, figures written to {OUT}")


if __name__ == "__main__":
    main()
