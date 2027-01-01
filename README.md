# Hopscotch

A vector search engine in Rust. Given a query vector, it finds the nearest
stored vectors using an HNSW graph index built from scratch, without wrapping
FAISS or hnswlib.

On 1,000,000 SIFT vectors it finds 97.9% of the true 10 nearest neighbors in
0.39 ms (median). That is 116 times faster than exact search, comparing means.

## Demo

**Try it: <https://mocsako.github.io/Hopscotch/>**

The demo searches 100,000 sentences from [Tatoeba](https://tatoeba.org) by
meaning. Its best result for "music that makes me cry" shares no words with the
search:

![The demo's search page, with results for "music that makes me cry"](demo/search-page.png)

It needs no server. The same Rust code, compiled to WebAssembly, runs
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and the HNSW index inside the browser, from a 44 MB download. There is also a
server version, which keeps full-size vectors. To run it on
<http://localhost:8080>:

```sh
cargo run --release -p hopscotch-demo -- build   # about 5 minutes on 4 cores
cargo run --release -p hopscotch-demo -- serve
```

A right answer was in the top 3 for 19 of 50 test searches (38%), and in the top
10 for 28. The searches and their answers were written before any search was run,
and most avoid the words of their answer. The misses come from the language
model: a near-exhaustive search scores the same. Each one is in
[`results/demo_eval.json`](results/demo_eval.json).

[`demo/README.md`](demo/README.md) covers the data, the test and how to build and
publish the browser version.

## Results

SIFT1M has 1,000,000 base vectors and 10,000 queries of 128 dimensions. The
index uses M 16 and efConstruction 200, and everything runs on one thread. `ef`
is how many candidates a search keeps: higher is slower and more accurate.

| ef | Recall@10 | p50 | p99 | Queries per second | hnswlib recall@10 | hnswlib queries per second |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.741 | 0.08 ms | 0.16 ms | 11,577 | 0.710 | 20,276 |
| 20 | 0.857 | 0.13 ms | 0.21 ms | 7,819 | 0.840 | 13,872 |
| 40 | 0.937 | 0.23 ms | 0.32 ms | 4,397 | 0.928 | 8,368 |
| **80** | **0.979** | **0.39 ms** | **0.50 ms** | **2,632** | 0.975 | 4,603 |
| 160 | 0.995 | 0.71 ms | 0.89 ms | 1,462 | 0.994 | 2,401 |
| 320 | 0.999 | 1.31 ms | 1.66 ms | 795 | 0.999 | 1,442 |
| 640 | 0.9999 | 2.38 ms | 3.12 ms | 433 | 0.9999 | 734 |

![Recall against queries per second for Hopscotch and hnswlib](results/recall_qps.svg)

| | Hopscotch | hnswlib |
|---|---:|---:|
| Build time | 843 s | 487 s |
| Memory after the build | 729 MB | not measured |

Exact search takes 43.95 ms per query, averaged over 1,000 queries.

At the same `ef`, Hopscotch finds slightly more of the true neighbors and
answers 53% to 61% as many queries per second. Two known differences: hnswlib
uses hand-written SIMD for distances, and Hopscotch fills every free link slot
with a skipped neighbor. Filling keeps repeated vectors reachable, but each step
of a search then has more links to check.

Measured on an Intel Xeon at 2.10 GHz (a cloud virtual machine) with 16 GB of
memory and Rust 1.97.0. Every number comes from the files in
[`results`](results).

### What each change did

On the first 10,000 SIFT vectors and 1,000 queries, at ef 20. The p50 is the
median of seven runs.

| Change | Recall@10 | p50 | Vectors and links |
|---|---:|---:|---:|
| First HNSW, linking the closest neighbors | 0.933 | 27 µs | 6.9 MB |
| Diverse neighbors, with free slots filled | 0.975 | 30 µs | 6.9 MB |

## Use it

```sh
cargo build --release
target/release/hopscotch build --data base.fvecs --out base.hop
target/release/hopscotch search --index base.hop --query queries.fvecs --k 10 --ef 80
```

## Reproduce the benchmark

Download SIFT1M from <http://corpus-texmex.irisa.fr> and put `sift_base.fvecs`,
`sift_query.fvecs` and `sift_groundtruth.ivecs` in `data/sift`. Then, on Linux:

```sh
pip install -r bench/requirements.txt
bench/reproduce.sh
```

It takes about 30 minutes and rewrites `results`. The numbers above used the
copy of SIFT1M from [ann-benchmarks.com](https://ann-benchmarks.com), converted
to these formats.
