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
hopscotch=target/native/release/hopscotch

mkdir -p results
"$hopscotch" build --metric l2 --m 16 --ef-construction 200 \
    --data "$data/sift_base.fvecs" --out sift1m.hop --report results/build.json
"$hopscotch" bench --index sift1m.hop --data "$data/sift_base.fvecs" \
    --queries "$data/sift_query.fvecs" --truth "$data/sift_groundtruth.ivecs"
"${PYTHON:-python3}" bench/hnswlib_compare.py --m 16 --ef-construction 200 \
    --data "$data/sift_base.fvecs" --queries "$data/sift_query.fvecs" \
    --truth "$data/sift_groundtruth.ivecs"
"$hopscotch" report
