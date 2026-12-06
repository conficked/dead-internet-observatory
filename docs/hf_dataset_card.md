---
license: mit
language:
- en
task_categories:
- text-classification
- text-generation
- fill-mask
pretty_name: Dead Internet Observatory
size_categories:
- 1M<n<10M
tags:
- web-text
- common-crawl
- diachronic
- temporal
- machine-generated-text-detection
- corpus
configs:
- config_name: corpus
  default: true
  data_files:
  - split: train
    path: gold/scored.parquet
- config_name: registry
  data_files:
  - split: train
    path: gold/doc_registry.parquet
---

# Dead Internet Observatory

A continuously collected, dated, multi-source corpus of public web text. Autonomous
collectors sample public text from ~18 sources every day; a bronze → silver → gold
pipeline normalises each document to one schema, deduplicates it, stamps it with the
date it was captured (2013–2026 and growing), and scores it with a fixed set of CPU-only
linguistic features.

Built and published from
[github.com/conficked/dead-internet-observatory](https://github.com/conficked/dead-internet-observatory).

## Configs

- **`corpus`** (default): the scored documents — `text`, provenance, `created_dt`, and a
  per-document feature vector.
- **`registry`**: `doc_id` only, the full deduplication ledger.

Per-source normalised tables are in `silver/`.

## Columns

One row per document: `doc_id`, `source`, `category`, `domain`, `url`, `title`, `text`,
`text_length`, `author`, `created_dt`, `crawl_partition`, plus `aliveness_score`, the
`feat_*` feature family, and `scoring_version`. Full schema and the meaning of the score
are documented in the
[repo](https://github.com/conficked/dead-internet-observatory/blob/master/docs/schema.md).

## The machine-text signal

`aliveness_score` is an **observational signal, not a calibrated probability** of machine
authorship. It tracks genre and source mix as much as authorship, so it is provided as a
labelled feature to study and calibrate against, not as a verdict. `scoring_version` lets
you hold the feature regime fixed.

## Uses

A general dated web-text corpus, and a labelled resource for diachronic study of how web
writing has changed, including the arrival of machine-generated text. English-dominant.
Coverage reflects what each collector sampled, not a random sample of the whole web.

## Removal

To request removal of a record, open an issue on the repo containing only its `doc_id`.

## License

MIT for the code and the compiled metadata. Collected web content remains subject to its
original terms.
