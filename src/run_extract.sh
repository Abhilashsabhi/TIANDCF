#!/bin/bash
# Stage 1: run detection + tracking + LiDAR depth extraction on every bag (one .npz per bag).
# Usage:  TIAND_RAW=/path/to/CF_scenarios TIAND_OUT=/path/to/output  bash src/run_extract.sh [n_parallel_workers]
# Needs ROS 2 Humble sourced (rosbag2_py, rclpy, novatel_oem7_msgs) and YOLO weights (TIAND_MODEL, default weights/yolo26m.pt).
: "${TIAND_RAW:?set TIAND_RAW to the folder holding the session folders (Bangalore_Kurnool, Kurnool_IITH, salem, Dindigul)}"
: "${TIAND_OUT:?set TIAND_OUT to the output folder}"
SRC=$TIAND_RAW
OUT=$TIAND_OUT/raw_extract
MODEL=${TIAND_MODEL:-weights/yolo26m.pt}
LOG=$OUT/logs; mkdir -p "$LOG"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
job() {
  bag=$1; city=$(basename "$(dirname "$bag")"); name=$(basename "$bag")
  out=$OUT/$city/$name.npz
  [ -f "$out" ] && exit 0          # resumable: finished bags are skipped
  mkdir -p "$OUT/$city"
  python3 src/extract.py "$bag" "$out.tmp.npz" --model "$MODEL" > "$LOG/$name.log" 2>&1 \
    && mv "$out.tmp.npz" "$out" && tail -1 "$LOG/$name.log" || echo "FAILED $city/$name"
}
export -f job; export OUT LOG MODEL
ls -d "$SRC"/*/rosbag2_* | xargs -P "${1:-2}" -I{} bash -c 'job {}'
echo ALL_DONE
