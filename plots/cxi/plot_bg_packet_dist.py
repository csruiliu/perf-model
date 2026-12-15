#!/usr/bin/env python3
"""
Box plots of CXI counters across OMB calibration jobs.

Reads <base>/OMB_calib_<job_id>/idle/nid<node_id>/cxi0/counters.csv.
In each job, the node with the smaller ID is the sender and the node with
the larger ID is the receiver. Produces one box plot for the sender and one
for the receiver. Each plot includes all counters, regardless of direction.
Each box is labeled with the mean and sample standard deviation.
"""

import argparse
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Allows running without a display, e.g. on a cluster
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

JOB_RE = re.compile(r"^OMB_calib_(\d+)$")
NID_RE = re.compile(r"^nid(\d+)$")
COUNTERS_REL = Path("cxi0") / "counters.csv"
LABEL_PREFIXES = ("hni_", "lpe_net_")


def short_label(name):
    """Strip a known prefix from a counter name for display."""
    for prefix in LABEL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def warn(msg):
    print(f"WARNING: {msg}", file=sys.stderr)


def find_job_dirs(base):
    jobs = []
    for d in base.iterdir():
        if not d.is_dir():
            continue
        m = JOB_RE.match(d.name)
        if m:
            jobs.append((int(m.group(1)), d))
    return sorted(jobs)


def find_node_dirs(idle_dir):
    nodes = []
    for d in idle_dir.iterdir():
        if not d.is_dir():
            continue
        m = NID_RE.match(d.name)
        if m:
            nodes.append((int(m.group(1)), d))
    return sorted(nodes)  # Numeric sort: smaller node ID first


def read_counters(path):
    df = pd.read_csv(path)
    required = {"counter_name", "direction", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df[["counter_name", "direction", "value"]]


def collect(base):
    frames = []
    for job_id, job_dir in find_job_dirs(base):
        idle_dir = job_dir / "idle"
        if not idle_dir.is_dir():
            warn(f"job {job_id}: no 'idle' folder, skipping")
            continue

        nodes = find_node_dirs(idle_dir)
        if len(nodes) != 2:
            warn(f"job {job_id}: expected 2 nid* folders, found {len(nodes)}, skipping")
            continue

        roles = {"sender": nodes[0], "receiver": nodes[1]}
        job_frames = []
        ok = True
        for role, (node_id, node_dir) in roles.items():
            csv_path = node_dir / COUNTERS_REL
            if not csv_path.is_file():
                warn(f"job {job_id}: missing {csv_path}, skipping job")
                ok = False
                break
            try:
                df = read_counters(csv_path)
            except Exception as e:
                warn(f"job {job_id}: could not read {csv_path} ({e}), skipping job")
                ok = False
                break
            df["job_id"] = job_id
            df["role"] = role
            df["node_id"] = node_id
            job_frames.append(df)

        if ok:
            frames.extend(job_frames)

    if not frames:
        return pd.DataFrame(
            columns=["counter_name", "direction", "value", "job_id", "role", "node_id"]
        )
    return pd.concat(frames, ignore_index=True)


def plot_role(df, role, out_path):
    sub = df[df["role"] == role].dropna(subset=["value"])
    if sub.empty:
        warn(f"no data for {role}, plot not created")
        return

    # Keep counters in the order they appear in the files
    counters = list(dict.fromkeys(sub["counter_name"]))
    data = [sub.loc[sub["counter_name"] == c, "value"].to_numpy() for c in counters]
    n_jobs = sub["job_id"].nunique()
    positions = np.arange(1, len(counters) + 1)

    fig, ax = plt.subplots(figsize=(max(10, 0.55 * len(counters)), 7))
    ax.boxplot(data, positions=positions, widths=0.6, showfliers=False)

    # Overlay individual job values with small horizontal jitter
    rng = np.random.default_rng(0)
    for pos, values in zip(positions, data):
        jitter = rng.uniform(-0.15, 0.15, size=len(values))
        ax.scatter(pos + jitter, values, s=12, alpha=0.6, zorder=3)

    # Print the average and standard deviation above each box
    for pos, values in zip(positions, data):
        if len(values) == 0:
            continue
        mean = values.mean()
        sd = values.std(ddof=1) if len(values) > 1 else 0.0  # Sample SD
        ax.annotate(
            f"{mean:.0f}\n {sd:.0f}",  # No thousands separator
            xy=(pos, values.max()),  # Anchor at the highest point in the column
            xytext=(0, 4),  # 4 points above the anchor
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,  # Small horizontal text
            annotation_clip=False,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        [short_label(c) for c in counters],
        rotation=60,
        ha="right",
        rotation_mode="anchor",
        fontsize=12,
    )
    ax.set_yscale("symlog", linthresh=1)  # Linear between -1 and 1, log above

    # Y-axis runs from -10^0 to one power of ten above the max value
    ymax = max((v.max() for v in data if len(v)), default=1)
    top_exp = math.floor(math.log10(ymax)) + 1 if ymax > 0 else 1
    ax.set_ylim(bottom=-1, top=10**top_exp)

    ticks = [-1, 0] + [10**k for k in range(0, top_exp + 1)]
    labels = ["$-10^{0}$", "0"] + [f"$10^{{{k}}}$" for k in range(0, top_exp + 1)]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=12)

    ax.set_ylabel("Counter value (symlog scale)", fontsize=16)
    ax.set_title(
        f"{role.capitalize()} CXI counters over {n_jobs} measurements of 15 mins each, "
        f"with mean and SD shown above each box."
    )
    ax.grid(axis="y", which="major", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "base_dir",
        default="/home/ruiliu/Develop/perf-model/eval/cxi/omb/results/calibration",
        help="Directory containing OMB_calib_* folders",
    )
    args = parser.parse_args()

    base = Path(args.base_dir).expanduser().resolve()
    if not base.is_dir():
        sys.exit(f"ERROR: base directory not found: {base}")
    out_dir = Path(__file__).resolve().parent  # Plots are saved next to this script

    df = collect(base)
    if df.empty:
        sys.exit("ERROR: no valid job data found")

    print(f"Loaded {df['job_id'].nunique()} jobs")

    plot_role(df, "sender", out_dir / "pm_bg_packet_sender.png")
    plot_role(df, "receiver", out_dir / "pm_bg_packet_receiver.png")


if __name__ == "__main__":
    main()
