"""Grouped bar plot of MPI measure/predict counts per message-size bin.

Usage:
    python plot_bins.py input.csv [-o msg_size_bins.png]

Expected CSV columns: category,predictions,measurements
Rows are plotted in file order; the 'category' column provides the x-axis labels.
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["hatch.linewidth"] = 2  # default is 1.0


def load_csv(path):
    """Read the bin labels, measurement counts, and prediction counts from a CSV file."""
    labels, measure, predict = [], [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(row["category"].strip())
            measure.append(float(row["measurements"] or 0))
            predict.append(float(row["predictions"] or 0))
    return labels, np.array(measure), np.array(predict)


def fmt(v):
    """Compact value label: 2, 19.4, 509, 1.8K, 1.00M; empty for zero bins."""
    if v <= 0:
        return ""
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    if v >= 1e3:
        return f"{v / 1e3:.1f}K"
    if v >= 100 or float(v).is_integer():
        return f"{v:.0f}"
    return f"{v:.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_file", help="Input CSV (category,predictions,measurements)")
    parser.add_argument("-o", "--output", default="mpi_msg_dist.png", help="Output image path")
    args = parser.parse_args()

    bin_labels, measure_vals, predict_vals = load_csv(args.csv_file)

    x = np.arange(len(bin_labels))
    width = 0.3

    measure_color = "royalblue"
    predict_color = "darkorange"

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars_measure = ax.bar(
        x - width / 2 - 0.01,
        measure_vals,
        width,
        label="IPM-Reported",
        color="white",
        edgecolor=measure_color,
        hatch="///",
        linewidth=2,
    )
    bars_predict = ax.bar(
        x + width / 2 + 0.01,
        predict_vals,
        width,
        label="Reconstruction",
        color="white",
        edgecolor=predict_color,
        hatch="\\\\\\",
        linewidth=2,
    )

    # Value labels on top of each bar
    for bars, vals, color in (
        (bars_measure, measure_vals, measure_color),
        (bars_predict, predict_vals, predict_color),
    ):
        ax.bar_label(
            bars,
            labels=[fmt(v) for v in vals],
            padding=2,
            rotation=0,
            fontsize=11,
            fontweight="bold",
            color=color,
        )

    # Colored "0" markers at the baseline for empty bins (no bar on a log axis)
    for offset, vals, color in (
        (-width / 2 - 0.01, measure_vals, measure_color),
        (width / 2 + 0.01, predict_vals, predict_color),
    ):
        for xi, v in zip(x, vals, strict=False):
            if v <= 0:
                ax.text(
                    xi + offset,
                    0.01,
                    "0",
                    color=color,
                    fontsize=12,
                    fontweight="bold",
                    ha="center",
                    va="bottom",
                    transform=ax.get_xaxis_transform(),
                )

    # Log y-axis since counts can span several orders of magnitude
    ax.set_yscale("log")
    # Headroom so the labels on the tallest bars stay inside the axes
    ymax = max(measure_vals.max(), predict_vals.max(), 1)
    ax.set_ylim(bottom=1, top=ymax * 20)
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("Message Size Bin", fontsize=14)
    ax.set_ylabel("Count (log scale)", fontsize=14)
    ax.legend(framealpha=1, facecolor="white")

    # Recessive grid and spines
    ax.grid(axis="y", which="major", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)

    # X ticks: no tick marks, just labels
    ax.tick_params(axis="x", direction="in", length=4, width=2, labelsize=12)

    # Y ticks: keep log major/minor ticks, pointing inward
    ax.tick_params(axis="y", which="major", direction="in", length=6, width=1.3, labelsize=12)
    ax.tick_params(axis="y", which="minor", direction="in", length=3, width=1)

    # Set frame (spines) linewidth
    frame_linewidth = 2
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_linewidth(frame_linewidth)

    fig.tight_layout()
    fig.savefig(args.output, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
