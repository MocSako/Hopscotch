# VectorForge

A vector search engine in Rust. Given a query vector, it finds the nearest
stored vectors using an HNSW graph index built from scratch, without wrapping
FAISS or hnswlib.

VectorForge is a working name.

## Status

In progress. The plan is:

1. Exact brute force search, then HNSW insert and search, checked against each
   other.
2. The neighbor selection heuristic, saving and loading an index, and a
   benchmark on SIFT1M with hnswlib as a reference.
3. A web demo that searches 100,000 sentences by meaning.

Benchmark numbers will appear here once the benchmark has produced them.
