"""Runs hnswlib on the same data and parameters as `hopscotch build` and `bench`.

Writes `hnswlib.csv` and `hnswlib_build.json`. Everything runs on one thread;
hnswlib uses every core unless told otherwise.
"""

import argparse
import json
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import hnswlib
import numpy as np


def read_vecs(path, dtype):
    """Reads an .fvecs or .ivecs file: each row is its length, then its values."""
    raw = np.fromfile(path, dtype="<i4")
    rows = raw.reshape(-1, raw[0] + 1)[:, 1:]
    return np.ascontiguousarray(rows).view(dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--sweep", default="10,20,40,80,160,320,640")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = read_vecs(args.data, "<f4")
    queries = read_vecs(args.queries, "<f4")
    truth = read_vecs(args.truth, "<i4")
    # A hit counts if it is as close as the k-th true neighbor, as in hopscotch bench.
    farthest = data[truth[:, args.k - 1]]
    limits = ((queries - farthest) ** 2).sum(axis=1)

    index = hnswlib.Index(space="l2", dim=data.shape[1])
    index.init_index(
        max_elements=len(data),
        M=args.m,
        ef_construction=args.ef_construction,
        random_seed=args.seed,
    )
    start = time.perf_counter()
    index.add_items(data, num_threads=1)
    build_seconds = time.perf_counter() - start
    print(f"hnswlib indexed {len(data)} vectors in {build_seconds:.1f} s")
    report = {"version": version("hnswlib"), "build_seconds": build_seconds}
    (args.out / "hnswlib_build.json").write_text(json.dumps(report, indent=2) + "\n")

    with open(args.out / "hnswlib.csv", "w") as csv:
        csv.write("ef,recall,qps\n")
        for ef in map(int, args.sweep.split(",")):
            index.set_ef(ef)
            # One call per pass keeps Python out of the timing. The first pass
            # is a warmup.
            seconds = []
            for _ in range(4):
                start = time.perf_counter()
                _, distances = index.knn_query(queries, k=args.k, num_threads=1)
                seconds.append(time.perf_counter() - start)
            qps = len(queries) / statistics.median(seconds[1:])
            recall = (distances <= limits[:, None]).mean()
            print(f"ef {ef:>4}  recall {recall:.4f}  {qps:>7.0f} QPS")
            csv.write(f"{ef},{recall:.5f},{qps:.1f}\n")


if __name__ == "__main__":
    main()
