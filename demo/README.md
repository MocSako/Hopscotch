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

## Put it online

The `Dockerfile` at the top of the repo builds one image that holds the server,
the model and the index. To try it:

```sh
docker build -t hopscotch-demo .
docker run --init --rm -p 8080:8080 hopscotch-demo
```

On Google Cloud Run, connect the repo and choose:

| Setting | Value |
|---|---|
| Branch | `^main$` |
| Build type | Dockerfile, at `/Dockerfile` |
| Authentication | Allow public access |
| Billing | Request-based |
| Minimum and maximum instances | 0 and 1 |
| Memory and CPU | 1 GiB and 1 |

The server uses about 320 MB. With no minimum it stops when idle, so the first
visit after a break is slower. The maximum caps the cost.
