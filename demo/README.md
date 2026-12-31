# Demo

## Data

- `sentences.tsv`: 100,000 English sentences from [Tatoeba](https://tatoeba.org),
  as `id<TAB>text`. They are licensed under
  [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). The authors of
  each one are on its page, `https://tatoeba.org/en/sentences/show/<id>`.
- `queries.tsv`: 50 test searches, each with the ids of the sentences that answer
  it. They were written by reading the sentences, before any search was run.

The sentences are a random sample of Tatoeba's
[English export](https://downloads.tatoeba.org/exports/per_language/eng/) from
December 2026. Sentences that are very short or long, repeated, vulgar or about
Tatoeba's stock characters (Tom, Mary and eight more) were left out first. To
draw a new sample, unpack the export and run:

```sh
cargo run --release -p hopscotch-demo -- pick --tatoeba eng_sentences.tsv
```

## Score

`hopscotch-demo eval` runs the test searches and writes `results/demo_eval.json`:

```sh
cargo run --release -p hopscotch-demo -- eval
```

`results/browser_eval.json` has the same scores for the browser version, made
with `eval --site data/site --out results/browser_eval.json`. It answers as many
searches in the top 3, and shows 94% of the results the server shows.

## Browser version

The browser version is a folder of files with no program behind them, so any web
host can serve it. To build and try it on <http://localhost:8000>:

```sh
rustup target add wasm32-unknown-unknown
demo/pack.sh
python3 -m http.server --directory data/site
```

A first visit downloads 44 MB, and later ones use the browser's copy:

| File | Holds | MB |
|---|---|---:|
| `model.bin.gz` | all-MiniLM-L6-v2 with 8 bits per weight | 20.9 |
| `index.bin.gz` | the HNSW graph, and vectors with 4 bits per value | 21.1 |
| `sentences.tsv.gz` | the sentences | 2.0 |
| `vocab.txt.gz`, `engine.wasm.gz` | the model's word list and the compiled Rust code | 0.2 |

To publish it, turn on GitHub Pages in the repo's settings with GitHub Actions as
the source, then run the "Publish demo" workflow.

## Server version

The `Dockerfile` at the top of the repo builds one image that holds the server,
the model and the index. It uses about 320 MB of memory.

```sh
docker build -t hopscotch-demo .
docker run --init --rm -p 8080:8080 hopscotch-demo
```
