# Demo data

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
cargo run --release -p vectorforge-demo -- pick --tatoeba eng_sentences.tsv
```
