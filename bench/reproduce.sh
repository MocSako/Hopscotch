#!/usr/bin/env bash
# Runs the whole SIFT1M benchmark and writes every number to results/.
#
# Needs sift_base.fvecs, sift_query.fvecs and sift_groundtruth.ivecs in
# data/sift, and Python with bench/requirements.txt installed. Set PYTHON to
# use a virtual environment. Leave the machine idle while it runs.
set -euo pipefail
cd "$(dirname "$0")/.."

data=data/sift
export RUSTFLAGS="-C target-cpu=native"
# A separate directory, so that everyday builds keep their cache.
cargo build --release --locked --target-dir target/native
vf=target/native/release/vf

mkdir -p results
"$vf" build --metric l2 --m 16 --ef-construction 200 \
    --data "$data/sift_base.fvecs" --out sift1m.vfx --report results/build.json
"$vf" bench --index sift1m.vfx --data "$data/sift_base.fvecs" \
    --queries "$data/sift_query.fvecs" --truth "$data/sift_groundtruth.ivecs"
"${PYTHON:-python3}" bench/hnswlib_compare.py --m 16 --ef-construction 200 \
    --data "$data/sift_base.fvecs" --queries "$data/sift_query.fvecs" \
    --truth "$data/sift_groundtruth.ivecs"
"$vf" report
