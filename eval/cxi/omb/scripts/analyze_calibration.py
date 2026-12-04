"""
analyze_calibration.py

Turns the output of omb_calibration.sbatch into per-message packet overheads
and fitted curves for the packet-signature model.

For every message size it computes, per counter and per NIC (sender/receiver):

    extra per message = (observed delta - background - base-model prediction) / data messages

where the base model is matrix_builder WITHOUT calibration corrections
(no extra eager request packet, LARGE_MSG_PKT_FACTOR = 1). It then fits

    extra(s) = a + b * s

separately for eager (s <= RDZV_THRESHOLD) and rendezvous (s > RDZV_THRESHOLD)
sizes, and reports the full-size packet ratio and matches per message.

Usage (from the directory that contains the cxi_model package):
    python analyze_calibration.py ../results/OMB_calib_<jobid>

Writes per_message_extras.csv and fits.csv into the results directory.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import cxi_model.matrix_builder as mb
from cxi_model.constants import ALL_CNTRS, MTU, RDZV_THRESHOLD

ACK_MSG_SIZE = 4  # osu_bw: rank 1 acknowledges each window with a 4 B message
SETTLE_SECONDS = 4.0  # two 2 s pauses around each benchmark in the sbatch script
IDLE_SECONDS = 60.0  # length of the idle step in the sbatch script
MATCH_CNTRS = ["lpe_net_match_priority_0", "lpe_net_match_overflow_0"]
EXTRA_CNTRS = ["lpe_rndzv_puts_0", "cq_dma_cmd_counts_1", "cq_dma_cmd_counts_7"]


# =============================================================
# Loading
# =============================================================
def load_step(step_dir: Path) -> dict[str, dict[str, float]]:
    """Return {node_name: {counter_name: delta}} for one step directory."""
    out = {}
    for csv in sorted(step_dir.glob("*/cxi*/counters.csv")):
        df = pd.read_csv(csv)
        out[csv.parent.parent.name] = dict(zip(df["counter_name"], df["value"], strict=True))
    if len(out) != 2:
        raise ValueError(f"{step_dir}: expected counters for 2 nodes, found {len(out)}")
    return out


def benchmark_seconds(step_dir: Path, size: int, data_msgs: int) -> float | None:
    """Estimate benchmark duration from the osu_bw bandwidth (MB/s) line for `size`."""
    out_file = step_dir / "osu_bw.out"
    if not out_file.exists():
        return None
    for line in out_file.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and re.fullmatch(r"\d+", parts[0]) and int(parts[0]) == size:
            mbps = float(parts[1])
            return size * data_msgs / (mbps * 1e6) if mbps > 0 else None
    return None


def identify_sender(steps: dict[str, dict], manifest: pd.DataFrame) -> str:
    """The sender is the node with more full-size TX packets in the largest-size step."""
    largest = manifest.loc[manifest["size_bytes"].idxmax(), "step"]
    nodes = steps[largest]
    return max(nodes, key=lambda n: nodes[n]["hni_tx_ok_2048_to_4095"])


# =============================================================
# Base-model prediction
# =============================================================
def base_columns(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Send/recv columns of the UNCALIBRATED model for `size` and for the 4 B ack.
    Calibration constants are switched off if this matrix_builder has them.
    """
    saved = {}
    for name, neutral in (("EAGER_EXTRA_REQ_PKTS", 0), ("LARGE_MSG_PKT_FACTOR", 1.0)):
        if hasattr(mb, name):
            saved[name] = getattr(mb, name)
            setattr(mb, name, neutral)
    try:
        a = mb.build_matrix_a(np.array([size, ACK_MSG_SIZE], dtype=np.float64))
    finally:
        for name, value in saved.items():
            setattr(mb, name, value)
    # columns: [send size, send ack, recv size, recv ack]
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


# =============================================================
# Analysis
# =============================================================
def analyze(base_dir: Path) -> None:
    manifest = pd.read_csv(base_dir / "manifest.csv")
    steps = {row.step: load_step(base_dir / row.step) for row in manifest.itertuples()}
    sender = identify_sender(steps, manifest)
    receiver = next(n for n in steps[manifest.loc[0, "step"]] if n != sender)
    print(f"sender (rank 0): {sender}   receiver (rank 1): {receiver}")

    # Background rate per second from the idle step
    idle_rate = None
    if "idle" in steps:
        idle_rate = {
            node: {c: v / IDLE_SECONDS for c, v in vals.items()} for node, vals in steps["idle"].items()
        }
        print("idle background (counts per second):")
        for node in (sender, receiver):
            busy = {c: round(v, 2) for c, v in idle_rate[node].items() if v > 0.01}
            print(f"  {node}: {busy}")

    rows = []
    for row in manifest.itertuples():
        if row.step == "idle":
            continue
        size, n_data, n_ack = int(row.size_bytes), int(row.data_msgs_0to1), int(row.ack_msgs_1to0)
        send_s, send_ack, recv_s, recv_ack = base_columns(size)
        predicted = {
            sender: n_data * send_s + n_ack * recv_ack,  # sends data, receives acks
            receiver: n_data * recv_s + n_ack * send_ack,  # receives data, sends acks
        }
        secs = benchmark_seconds(base_dir / row.step, size, n_data)
        duration = (secs or 0.0) + SETTLE_SECONDS

        for side, node in (("sender", sender), ("receiver", receiver)):
            obs = steps[row.step][node]
            for h, cntr in enumerate(ALL_CNTRS):
                background = idle_rate[node].get(cntr, 0.0) * duration if idle_rate else 0.0
                extra = (obs[cntr] - background - predicted[node][h]) / n_data
                rows.append(
                    dict(
                        size=size,
                        side=side,
                        counter=cntr,
                        observed_per_msg=obs[cntr] / n_data,
                        model_per_msg=predicted[node][h] / n_data,
                        extra_per_msg=extra,
                    )
                )
            for cntr in MATCH_CNTRS + EXTRA_CNTRS:
                if cntr in obs:
                    rows.append(
                        dict(
                            size=size,
                            side=side,
                            counter=cntr,
                            observed_per_msg=obs[cntr] / n_data,
                            model_per_msg=np.nan,
                            extra_per_msg=np.nan,
                        )
                    )

    table = pd.DataFrame(rows)
    table.to_csv(base_dir / "per_message_extras.csv", index=False)

    # ---- readable summary: extras that matter (|extra| >= 0.05 per message) ----
    print("\nExtra packets per data message (observed - background - base model), |extra| >= 0.05:")
    hist_tc = table[table["counter"].isin(ALL_CNTRS)]
    for size, grp in hist_tc.groupby("size"):
        big = grp[grp["extra_per_msg"].abs() >= 0.05]
        items = ", ".join(
            f"{r.side[:4]}:{r.counter.replace('hni_', '')} {r.extra_per_msg:+.2f}" for r in big.itertuples()
        )
        print(f"  {size:>9} B  {items or '(none)'}")

    # ---- full-size packet ratio for above-MTU sizes (sender TX) ----
    print("\nFull-size packets per message, sender TX (observed / base model):")
    full = table[
        (table["counter"] == "hni_tx_ok_2048_to_4095") & (table["side"] == "sender") & (table["size"] > MTU)
    ]
    for r in full.itertuples():
        ratio = r.observed_per_msg / r.model_per_msg if r.model_per_msg else np.nan
        print(f"  {r.size:>9} B  {r.observed_per_msg:9.1f} vs {r.model_per_msg:9.1f}  ratio {ratio:.3f}")

    # ---- matches / rendezvous puts / commands per message ----
    print("\nPer data message: receiver matches, receiver rendezvous puts, sender put / small-msg commands")
    for size in sorted(table["size"].unique()):
        t = table[table["size"] == size]

        def per(side, cntr, t=t):
            v = t[(t["side"] == side) & (t["counter"] == cntr)]["observed_per_msg"]
            return v.iloc[0] if len(v) else np.nan

        matches = per("receiver", MATCH_CNTRS[0]) + per("receiver", MATCH_CNTRS[1])
        print(
            f"  {size:>9} B  matches {matches:7.3f}   rndzv_puts {per('receiver', 'lpe_rndzv_puts_0'):6.3f}"
            f"   cq_1 {per('sender', 'cq_dma_cmd_counts_1'):6.3f}"
            f"   cq_7 {per('sender', 'cq_dma_cmd_counts_7'):6.3f}"
        )

    # ---- fit extra(s) = a + b*s per counter/side, eager and rendezvous separately ----
    fits = []
    for (cntr, side), grp in hist_tc.groupby(["counter", "side"]):
        for regime, sel in (
            ("eager", grp["size"] <= RDZV_THRESHOLD),
            ("rendezvous", grp["size"] > RDZV_THRESHOLD),
        ):
            g = grp[sel]
            if len(g) < 2:
                continue
            b, a = np.polyfit(g["size"].to_numpy(float), g["extra_per_msg"].to_numpy(float), 1)
            max_abs = g["extra_per_msg"].abs().max()
            fits.append(
                dict(
                    counter=cntr,
                    side=side,
                    regime=regime,
                    a_per_msg=a,
                    b_per_MiB=b * 2**20,
                    max_abs_extra=max_abs,
                    points=len(g),
                )
            )
    fit_df = pd.DataFrame(fits)
    fit_df.to_csv(base_dir / "fits.csv", index=False)

    print("\nFitted extra(s) = a + b*s  (shown where max |extra| >= 0.05 per message):")
    show = fit_df[fit_df["max_abs_extra"] >= 0.05]
    for r in show.itertuples():
        print(
            f"  {r.regime:<10} {r.side:<8} {r.counter:<26} a = {r.a_per_msg:+8.3f}/msg"
            f"   b = {r.b_per_MiB:+9.2f}/MiB"
        )
    print(f"\nWrote {base_dir / 'per_message_extras.csv'} and {base_dir / 'fits.csv'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python analyze_calibration.py <results/OMB_calib_jobid>")
    analyze(Path(sys.argv[1]))