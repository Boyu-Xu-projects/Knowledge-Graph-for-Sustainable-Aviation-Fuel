"""Plot averaged out-of-fold predictions, residuals and publication bootstrap CIs."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

INK, GRID = "#152D3C", "#DDE5E9"
COLORS = ("#006D68", "#454C9C")
RANGE = "#B5571B"


def _scatter(ax, data, color, lower):
    limits = (lower, 104)
    ax.set(xlim=limits, ylim=limits, xlabel="Recorded value used for evaluation (%)",
           ylabel="Predicted value (%)")
    ticks = np.arange(0, 101, 25 if lower < 0 else 10)
    ax.set_xticks(ticks[ticks >= lower])
    ax.set_yticks(ticks[ticks >= lower])
    ax.grid(color=GRID, linewidth=0.6)
    ax.plot(limits, limits, ls="--", c="#627882", lw=1.1, zorder=1)
    for kind, marker in [("single", "o"), ("range", "^"), ("upper", "D")]:
        rows = data.loc[data.kind == kind]
        if kind == "range":
            ax.hlines(rows.predicted, rows.low, rows.high, color=RANGE, lw=1, zorder=2)
            ax.scatter(rows.high, rows.predicted, marker="|", color=RANGE, s=22)
        ax.scatter(rows.actual, rows.predicted, marker=marker,
                   s=24 if kind == "single" else 32, zorder=3, alpha=0.9,
                   facecolor=color if kind == "single" else "white",
                   edgecolor={"single": "white", "upper": color, "range": RANGE}[kind],
                   linewidth=0.5 if kind == "single" else 1.2)


def _residuals(ax, errors, color, step):
    left = min(-40 if step == 5 else -60, np.floor(errors.min() / step) * step)
    right = max(20 if step == 5 else 60, np.ceil(errors.max() / step) * step)
    bins = np.arange(left, right + step, step)
    counts, _, _ = ax.hist(errors, bins=bins, color=color, edgecolor="white", alpha=0.9)
    ax.set(xlim=(left, right), ylim=(0, counts.max() * 1.25),
           xlabel="Residual (percentage points)", ylabel="Number of records")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.axvline(0, ymax=0.85, color=INK, ls="--", lw=1)
    for align, pos, label in [("left", 0.02, "Overprediction"), ("right", 0.98, "Underprediction")]:
        ax.text(pos, 0.92, label, transform=ax.transAxes, fontsize=8.5, ha=align)


def _intervals(ax, metrics):
    ax.set_title("e    Prediction errors and 95% confidence intervals", loc="left", pad=11)
    labels, xmax = [], 0
    for i, (target, label) in enumerate([("conversion", "Conversion"),
                                      ("selectivity", "Product selectivity")]):
        row = metrics.loc[("with_product", target)]
        for j, name in enumerate(["MAE", "RMSE"]):
            y = 3 - 2 * i - j
            value, lo, hi = row[name], row[name + "_low"], row[name + "_high"]
            labels.append(f"{label}   {name}")
            ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], color=COLORS[i],
                        fmt=("o", "s")[j], markersize=5, capsize=3, lw=1.4)
            ax.text(1.03, y, f"{value:.2f}  ({lo:.2f}–{hi:.2f})",
                    va="center", fontsize=9.2, transform=ax.get_yaxis_transform())
            xmax = max(xmax, hi)
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.set(xlim=(0, 5 * np.ceil(xmax / 5)), ylim=(-0.55, 3.55), xlabel="Error (percentage points)")
    ax.grid(axis="x", color=GRID)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.axhline(1.5, color=GRID, lw=0.7)


def plot_validation(averages, metrics, output):
    data = averages[averages.model == "with_product"]
    with plt.rc_context({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                         "axes.titleweight": "bold", "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(9, 9.1))
        for i, (target, title) in enumerate([("conversion", "Conversion"),
                                              ("selectivity", "Product selectivity")]):
            subset = data[data.target == target]
            bottom = [0.67, 0.356][i]
            ax = fig.add_axes([0.086, bottom, 0.375, 0.217])
            ax.set_title(f"{'ac'[i]}    {title} (n = {len(subset)})", loc="left", pad=9)
            lower = min([53, -4][i], subset[["actual", "predicted"]].min().min() - 2)
            _scatter(ax, subset, COLORS[i], lower)
            ax = fig.add_axes([0.565, bottom, 0.401, 0.217])
            ax.set_title(f"{'bd'[i]}    {title} residuals", loc="left", pad=9)
            _residuals(ax, subset.residual, COLORS[i], [5, 10][i])
        _intervals(fig.add_axes([0.31, 0.075, 0.455, 0.147]), metrics)
        handles = [
            Line2D([], [], ls="", marker="o", color=INK, label="Reported single value"),
            Line2D([], [], color=RANGE, lw=1, marker="^", mfc="white", label="Range and lower endpoint"),
            Line2D([], [], color=COLORS[1], ls="", marker="D", mfc="white", label="Reported upper bound"),
            Line2D([], [], color="#627882", ls="--", lw=1, label="Exact agreement"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.983),
                   ncol=4, frameon=False, fontsize=9, columnspacing=1.6, handletextpad=0.5)
        for ext in ("pdf", "png"):
            fig.savefig(output / f"Figure_S2.{ext}", dpi=300)
        plt.close(fig)
