#!/bin/bash
#SBATCH -J OMB_calib
#SBATCH -o ../results/OMB_calib_%j/OMB_calib-%j.out
#SBATCH -N 2
#SBATCH -C cpu
#SBATCH -q sow
#SBATCH -t 01:00:00
#SBATCH -A nstaff
##SBATCH --exclusive
##SBATCH -w nid[004074,004138]
#
# Calibration runs for the packet-signature model.
# Each message size runs ALONE, one direction (osu_bw: rank 0 -> rank 1),
# with its own before/after counter snapshot, so every counter delta can be
# divided by a known message count. An idle step measures background traffic.
#
# Output layout (one sub-directory per step, readable by job_parser.py):
#   ../results/OMB_calib_<jobid>/
#       manifest.csv                     # step, size, iterations, window, expected messages
#       idle/<node>/...                  # no MPI traffic, same duration
#       size_00000008/<node>/...         # 8 B messages
#       size_00000064/<node>/...
#       ...
#       ipm-logs/<step>/                 # IPM log per step (exact MPI call counts)
#
# ASSUMPTION: cxi_snapshot.sh writes into ${RESULTS_DIR}/<node>/ using the
# exported RESULTS_DIR. If it uses a hard-coded path, adapt it to read RESULTS_DIR.

# IPM Setting
export IPM_HOME=/pscratch/sd/r/ruiliu/IPM/install
export IPM_LOG=full
export IPM_REPORT=full
IPM_LIB=${IPM_HOME}/lib/libipm.so

# OMB paths
OMB_DIR=/pscratch/sd/r/ruiliu/osu-micro-benchmarks-7.1-1/libexec/osu-micro-benchmarks
OMB_PT2PT=${OMB_DIR}/mpi/pt2pt

BASE_DIR=../results/OMB_calib_${SLURM_JOB_ID}
mkdir -p ${BASE_DIR}
NODES=$(scontrol show hostnames ${SLURM_NODELIST})

# =============================================================
# Counter lists (same as the production script)
# =============================================================
export TX_COUNTERS_STR="\
hni_tx_ok_64 \
hni_tx_ok_65_to_127 \
hni_tx_ok_128_to_255 \
hni_tx_ok_256_to_511 \
hni_tx_ok_512_to_1023 \
hni_tx_ok_1024_to_2047 \
hni_tx_ok_2048_to_4095 \
hni_tx_ok_4096_to_8191 \
hni_pkts_sent_by_tc_0 \
hni_pkts_sent_by_tc_1 \
cq_dma_cmd_counts_1 \
cq_dma_cmd_counts_7"

export RX_COUNTERS_STR="\
hni_rx_ok_64 \
hni_rx_ok_65_to_127 \
hni_rx_ok_128_to_255 \
hni_rx_ok_256_to_511 \
hni_rx_ok_512_to_1023 \
hni_rx_ok_1024_to_2047 \
hni_rx_ok_2048_to_4095 \
hni_rx_ok_4096_to_8191 \
hni_pkts_recv_by_tc_0 \
hni_pkts_recv_by_tc_1 \
lpe_net_match_overflow_0 \
lpe_net_match_priority_0 \
lpe_rndzv_puts_0"

# =============================================================
# osu_bw parameters
#
# osu_bw sends WINDOW_SIZE messages per iteration from rank 0 to rank 1,
# then rank 1 replies with one small (4 B) ack message. So per step:
#   data messages (rank 0 -> 1) = (ITER + WARMUP_ITER) * WINDOW_SIZE
#   ack messages  (rank 1 -> 0) = (ITER + WARMUP_ITER)
# IPM records the exact counts, including MPI_Init/Finalize traffic.
# =============================================================
WINDOW_SIZE=64
WARMUP_ITER=0

# "size_in_bytes:data_messages" -- small sizes use 1,000,000 messages;
# large sizes are capped at ~20 GB of data per step to bound runtime.
STEPS=(
    "8:1000000"
    "64:1000000"
    "256:1000000"
    "1024:1000000"
    "2048:1000000"
    "8192:1000000"
    "16384:1000000"
    "65536:300000"
    "1048576:20000"
    "4194304:5000"
    "8388608:2500"
)

# Pause between snapshot and benchmark so counters settle (seconds)
SETTLE=2

# =============================================================
# Helpers
# =============================================================
make_step_dirs () {   # $1 = step directory
    mkdir -p "$1"
    for node in ${NODES}; do
        mkdir -p "$1/${node}"
    done
}

echo "step,size_bytes,iterations,window,data_msgs_0to1,ack_msgs_1to0" > ${BASE_DIR}/manifest.csv

# =============================================================
# Step 0: idle baseline (background traffic only)
# =============================================================
IDLE_SECONDS=60
export RESULTS_DIR=${BASE_DIR}/idle
make_step_dirs ${RESULTS_DIR}
echo "=== idle baseline (${IDLE_SECONDS} s) ==="
srun -N 2 --ntasks-per-node=1 ./cxi_snapshot.sh before
sleep ${IDLE_SECONDS}
srun -N 2 --ntasks-per-node=1 ./cxi_snapshot.sh after
echo "idle,0,0,0,0,0" >> ${BASE_DIR}/manifest.csv

# =============================================================
# Steps 1..N: one message size per step
# =============================================================
for step in "${STEPS[@]}"; do
    SIZE=${step%%:*}
    MSGS=${step##*:}
    ITER=$(( MSGS / WINDOW_SIZE ))
    STEP_NAME=$(printf "size_%08d" ${SIZE})

    export RESULTS_DIR=${BASE_DIR}/${STEP_NAME}
    make_step_dirs ${RESULTS_DIR}
    export IPM_LOGDIR=${BASE_DIR}/ipm-logs/${STEP_NAME}
    mkdir -p ${IPM_LOGDIR}

    echo "=== ${STEP_NAME}: ${SIZE} B x $(( ITER * WINDOW_SIZE )) messages ==="
    srun -N 2 --ntasks-per-node=1 ./cxi_snapshot.sh before
    sleep ${SETTLE}

    # IPM is preloaded only for the benchmark, not for the snapshot steps
    srun -N 2 -n 2 --ntasks-per-node=1 --export=ALL,LD_PRELOAD=${IPM_LIB} \
        ${OMB_PT2PT}/osu_bw -m ${SIZE}:${SIZE} -i ${ITER} -x ${WARMUP_ITER} -W ${WINDOW_SIZE} H H \
        > ${RESULTS_DIR}/osu_bw.out 2>&1

    sleep ${SETTLE}
    srun -N 2 --ntasks-per-node=1 ./cxi_snapshot.sh after

    echo "${STEP_NAME},${SIZE},${ITER},${WINDOW_SIZE},$(( (ITER + WARMUP_ITER) * WINDOW_SIZE )),$(( ITER + WARMUP_ITER ))" \
        >> ${BASE_DIR}/manifest.csv
done

echo "Done. Results in ${BASE_DIR}"

