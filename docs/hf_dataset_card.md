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

A dated, multi-source corpus of public web text. Collectors sample ~18 public sources
daily; a pipeline normalises, deduplicates and scores each document and publishes it here.
Built from [github.com/conficked/dead-internet-observatory](https://github.com/conficked/dead-internet-observatory).

## Corpus

- one row per document, one schema across all sources
- 2013 to 2026 by capture date, growing
- text, provenance, and a per-document feature vector

Columns: `doc_id`, `source`, `category`, `domain`, `url`, `title`, `text`, `text_length`,
`author`, `created_dt`, `crawl_partition`, `aliveness_score`, the `feat_*` family,
`scoring_version`. Full schema: [docs/schema.md](https://github.com/conficked/dead-internet-observatory/blob/master/docs/schema.md).

Sources: common_crawl, reddit, hackernews, news, wikipedia, youtube, stackoverflow, steam,
substack, mastodon, bluesky, fourchan, github, wayback, twitter, linkedin.

## Configs

- `corpus` (default): scored documents, `gold/scored.parquet`
- `registry`: `doc_id` only, `gold/doc_registry.parquet`

Per-source normalised tables are in `silver/`.

## Removal

Open an issue on the repo with only the record's `doc_id`.

## License

MIT (code and compiled metadata). Collected content keeps its original terms.
