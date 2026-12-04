"""
constants.py

Single source of truth for all constants used across the MPI model.

All other modules import from here — never define constants elsewhere.

Sections:
    1. Counter name lists      — four base lists, edit here only
    2. Derived counter layout  — aggregated lists, dimensions, slices
    3. Network parameters      — MTU, header size, payload limits
    4. Histogram bucket bounds — parsed from counter names
    5. Traffic class config    — TC index assignments
    6. Message size bins       — predefined MPI message sizes
"""

import numpy as np

# =============================================================
# Counter name lists
#
# Histogram counters : packet size distribution buckets
# TC counters        : traffic class packet counts
# =============================================================

# Ruff won't format this code
# fmt: off


TX_HIST_CNTRS: list[str] = [
    "hni_tx_ok_64",
    "hni_tx_ok_65_to_127",
    "hni_tx_ok_128_to_255",
    "hni_tx_ok_256_to_511",
    "hni_tx_ok_512_to_1023",
    "hni_tx_ok_1024_to_2047",
    "hni_tx_ok_2048_to_4095"
]

TX_TC_CNTRS: list[str] = ["hni_pkts_sent_by_tc_0", "hni_pkts_sent_by_tc_1"]

RX_HIST_CNTRS: list[str] = [
    "hni_rx_ok_64",
    "hni_rx_ok_65_to_127",
    "hni_rx_ok_128_to_255",
    "hni_rx_ok_256_to_511",
    "hni_rx_ok_512_to_1023",
    "hni_rx_ok_1024_to_2047",
    "hni_rx_ok_2048_to_4095",
]

RX_TC_CNTRS: list[str] = ["hni_pkts_recv_by_tc_0", "hni_pkts_recv_by_tc_1"]

LPE_CNTRS = ["lpe_net_match_priority_0", "lpe_net_match_overflow_0"]

# Validate symmetry before deriving anything
assert len(TX_HIST_CNTRS) == len(RX_HIST_CNTRS), "TX and RX histogram counter lists must have the same length"
assert len(TX_TC_CNTRS) == len(RX_TC_CNTRS), "TX and RX TC counter lists must have the same length"

# =============================================================
# Derived counter layout
#
# All derived from the four lists above — do not edit directly.
# =============================================================

# Aggregated per-direction lists
TX_CNTRS: list[str] = TX_HIST_CNTRS + TX_TC_CNTRS
RX_CNTRS: list[str] = RX_HIST_CNTRS + RX_TC_CNTRS

# Full ordered counter vector:
#   y = [TX_HIST | TX_TC | RX_HIST | RX_TC]
ALL_CNTRS: list[str] = TX_CNTRS + RX_CNTRS

# Dimensions
NUM_HIST_CNTRS: int = len(TX_HIST_CNTRS)
NUM_TC_CNTRS: int = len(TX_TC_CNTRS)
NUM_ALL_CNTRS: int = NUM_HIST_CNTRS + NUM_TC_CNTRS

# Named index slices into a counter vector of length 2 * N_ALL_CNTRS
TX_HIST_SLICE: slice = slice(0, NUM_HIST_CNTRS)
TX_TC_SLICE: slice = slice(NUM_HIST_CNTRS, NUM_ALL_CNTRS)
RX_HIST_SLICE: slice = slice(NUM_ALL_CNTRS, NUM_ALL_CNTRS + NUM_HIST_CNTRS)
RX_TC_SLICE: slice = slice(NUM_ALL_CNTRS + NUM_HIST_CNTRS, 2 * NUM_ALL_CNTRS)

# =============================================================
# Message size bins
#
# Bucket assignments per empirically confirmed Cassini NIC mapping:
#   single-packet ranges:
#     bucket 0 [64B]        :   1 –  11 B
#     bucket 1 [65–127B]    :  12 –  74 B
#     bucket 2 [128–255B]   :  75 – 192 B
#   two-packet ranges (64B control + data, TC/ACK count):
#     bucket 0 + bucket 2   : 193 – 202 B
#     bucket 0 + bucket 3   : 203 – 458 B
#     bucket 0 + bucket 4   : 459 – 970 B
#     bucket 0 + bucket 5   : 971 – 1994 B
#     bucket 0 + bucket 6   : 1995 – 2048 B
#   super-MTU (fragmentation):
#     > 2048 B
# =============================================================
MSG_SIZES_PM: np.ndarray = np.array([
    11, 74, 192, 458, 970, 2048,
    4 * 1024, 8 * 1024, 16 * 1024, 32 * 1024, 128 * 1024, 512 * 1024,
    2048 * 1024, 4096 * 1024, 8192 * 1024,
], dtype=np.float64)

MSG_SIZES_FINE: np.ndarray = np.array([
    4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56,
    64, 80, 96, 112, 128, 160,
    192, 224, 256, 320, 384, 448,
    512, 640, 768, 896,
    1024, 1280, 1536, 1792,
    2048,
    4  * 1024,  8  * 1024,  16 * 1024,  32 * 1024,
    64 * 1024,  128 * 1024, 256 * 1024, 512 * 1024,
    1024 * 1024, 2048 * 1024, 4096 * 1024, 8192 * 1024,
], dtype=np.float64)

MSG_SIZES_COARSE: np.ndarray = np.array([
    8, 64, 128, 256, 512, 1024, 2048,
    4  * 1024,  8  * 1024,  16 * 1024,  32 * 1024,
    64 * 1024,  128 * 1024, 256 * 1024, 512 * 1024,
    1024 * 1024, 2048 * 1024, 4096 * 1024, 8192 * 1024,
], dtype=np.float64)

# dict of msg size sets
MSG_SIZE_SETS: dict = {
    "pm" : MSG_SIZES_PM,
    "fine" : MSG_SIZES_FINE,
    "coarse" : MSG_SIZES_COARSE,
}

# Groups all four counter slices with their human-readable names and counter name lists.
# Used by validate_solution to report per-group breakdowns consistently.
COUNTER_GROUPS = [
    ("TX Histogram",     TX_HIST_SLICE, TX_HIST_CNTRS),
    ("TX Traffic Class", TX_TC_SLICE,   TX_TC_CNTRS),
    ("RX Histogram",     RX_HIST_SLICE, RX_HIST_CNTRS),
    ("RX Traffic Class", RX_TC_SLICE,   RX_TC_CNTRS),
]

# =============================================================
# Network parameters
# =============================================================
MTU: int = 2048  # max packet size including header (bytes)
# HEADER_SIZE: int = 64     # Cassini packet header size (bytes)
# PAYLOAD_MAX: int = MTU - HEADER_SIZE

# =============================================================
# Protocol threshold
#
# Messages >  RENDEZVOUS_THRESHOLD bytes --> rendezvous protocol
# Messages <= RENDEZVOUS_THRESHOLD bytes --> eager protocol
#
# Observed sender-side TC flip in rendezvous:
#   eager      : tc_DATA is the request class (TX), tc_ACK is the response class (RX)
#   rendezvous : tc0 = response (RX),  tc1 = request (TX) <-- swapped
# =============================================================
RDZV_THRESHOLD: int = 16384  # bytes

# =============================================================
# Traffic class config
# =============================================================
TC_DATA: int = 0  # request packets routed to TC0
TC_ACK: int = 1  # response packets routed to TC1

# =============================================================
# Empirically confirmed sub-MTU fragmentation map
# Each tuple is (upper msg_size, [histogram data bucket indices])
# =============================================================
SUB_MTU_MAP: list[tuple[int, list[int]]] = [
    (11, [0]),
    (74, [1]),
    (192, [2]),
    (202, [0, 2]),
    (458, [0, 3]),
    (970, [0, 4]),
    (1994, [0, 5]),
    (2048, [0, 6]),
]


# Solvers tried in order for the convex fit
QP_SOLVER_LIST = ["CLARABEL", "SCS", "OSQP"]

# Stage 2 treats a fitted counter as equal to y_hat* when
#   |(A x_k)_h - y_hat*_{k,h}| <= max(FIT_ABS_TOL, rel_tol * y_hat*_{k,h}).
# rel_tol is tried from loose to tight; the first support that passes the
# objective check below is kept (looser tolerances can only give fewer bins).
FIT_ABS_TOL: float = 0.5  # half a counter increment
FIT_REL_TOL_LADDER: tuple[float, ...] = (1e-4, 1e-5, 1e-6, 1e-7)

# A support is accepted if refitting Eq. (8) on it reaches the stage-1 optimum
# within OBJ_ABS_TOL + OBJ_REL_TOL * f*. Because y_hat* is unique, such a refit
# reproduces A x_k = y_hat*_k up to solver precision.
OBJ_ABS_TOL: float = 1e-2
OBJ_REL_TOL: float = 1e-3

# =============================================================
# Packet-signature calibration
#
# Measured corrections to the packet signature of one message, applied by
# matrix_builder.build_matrix_a. Each default below states its evidence.
# =============================================================

# Extra 64 B request-class (TC_DATA) packets per eager message.
# OMB ping-pong runs at 8 B and 64 B show 3 packets per message
# (data + ACK + one extra 64 B request), while the base model has 2.
EAGER_EXTRA_REQ_PKTS: int = 1

# NIC that sends the extra packet: "sender" (same direction as the data)
# or "receiver" (opposite direction). Ping-pong runs cannot tell the two
# apart; confirm with a one-direction osu_bw run.
EAGER_EXTRA_REQ_SIDE: str = "sender"

# Largest message size (bytes) the extra packet applies to.
# Confirmed at 8 B and 64 B; assumed for all eager sizes until measured.
EAGER_EXTRA_MAX_SIZE: int = RDZV_THRESHOLD

# Full-size (MTU) packets per above-MTU message, relative to msg_size // MTU.
# 1.0 = uncalibrated. Set from a single-size run as
#   observed full-size packets per message / (msg_size // MTU).
# Multi-MiB runs suggest about 1.15, which must be confirmed before use.
LARGE_MSG_PKT_FACTOR: float = 1.0

assert EAGER_EXTRA_REQ_SIDE in ("sender", "receiver"), "EAGER_EXTRA_REQ_SIDE must be 'sender' or 'receiver'"
assert EAGER_EXTRA_REQ_PKTS >= 0, "EAGER_EXTRA_REQ_PKTS must be non-negative"
assert LARGE_MSG_PKT_FACTOR > 0, "LARGE_MSG_PKT_FACTOR must be positive"

# A solver answer is accepted only if it meets the constraints to within
# max(FEAS_ABS_TOL, FEAS_REL_TOL * job message total) messages. Fallback
# solvers (SCS, OSQP) can report "optimal" while violating them.
FEAS_ABS_TOL: float = 0.5
FEAS_REL_TOL: float = 1e-6

# =============================================================
# Background traffic
#
# Counter increments on an idle NIC (no job traffic), subtracted from every
# job before fitting: y_corrected = max(y - rate * window_s, 0).
# Source: idle step of omb_calibration.sbatch, mean of the two NICs.
# Set BACKGROUND_IDLE_COUNTS = {} to disable the correction.
# =============================================================

# Length of the idle measurement window (seconds)
BACKGROUND_IDLE_WINDOW_S: float = 60.0

# Counter increments per NIC during the idle window
BACKGROUND_IDLE_COUNTS: dict[str, float] = {
    # TX histogram
    "hni_tx_ok_64":             1332.5,
    "hni_tx_ok_65_to_127":      6248.5,
    "hni_tx_ok_128_to_255":      415.0,
    "hni_tx_ok_256_to_511":      325.0,
    "hni_tx_ok_512_to_1023":      14.0,
    "hni_tx_ok_1024_to_2047":    464.0,
    "hni_tx_ok_2048_to_4095":      3.0,
    # TX traffic class
    "hni_pkts_sent_by_tc_0":       0.0,
    "hni_pkts_sent_by_tc_1":     665.0,
    # RX histogram
    "hni_rx_ok_64":             4896.0,
    "hni_rx_ok_65_to_127":      6592.5,
    "hni_rx_ok_128_to_255":      429.5,
    "hni_rx_ok_256_to_511":      444.5,
    "hni_rx_ok_512_to_1023":      10.0,
    "hni_rx_ok_1024_to_2047":    343.5,
    "hni_rx_ok_2048_to_4095":     11.5,
    # RX traffic class
    "hni_pkts_recv_by_tc_0":     997.5,
    "hni_pkts_recv_by_tc_1":       0.0,
    # receive matching (L_k)
    "lpe_net_match_priority_0":  992.5,
    "lpe_net_match_overflow_0":    0.0,
}

# Background rate per NIC (counts per second)
BACKGROUND_RATES: dict[str, float] = {
    name: count / BACKGROUND_IDLE_WINDOW_S for name, count in BACKGROUND_IDLE_COUNTS.items()
}

assert BACKGROUND_IDLE_WINDOW_S > 0, "BACKGROUND_IDLE_WINDOW_S must be positive"
assert all(v >= 0 for v in BACKGROUND_IDLE_COUNTS.values()), "Idle counts must be non-negative"
