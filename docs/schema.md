# Corpus schema

One row per document. The columns below are written by the pipeline
(`pipeline/bronze_ingestion.py` for the normalised fields, `pipeline/silver_processing.py`
for the scored fields) and carried through to `gold/scored.parquet` on Hugging Face.

## Normalised fields (every source)

| Column | Type | Notes |
|---|---|---|
| `doc_id` | string | sha256 of `source + url/id + text[:64]`; the dedup key |
| `source` | string | `common_crawl`, `reddit`, `news`, `wikipedia`, `hackernews`, `youtube`, `stackoverflow`, `steam`, `substack`, `mastodon`, `bluesky`, `fourchan`, `github`, `wayback`, `twitter`, `linkedin` |
| `category` | string | `web`, `social`, `news`, `wiki`, `blog` |
| `domain` | string | host of `url`, where applicable |
| `url` | string | source URL or permalink (nullable) |
| `title` | string | document title (nullable) |
| `text` | string | the captured text |
| `text_length` | int | character length of `text` |
| `author` | string | author/handle where the source exposes one (nullable) |
| `created_dt` | string | ISO-8601 authored/captured timestamp (nullable); the time axis |
| `crawl_partition` | string | `YYYY/MM` or `YYYY/WW` for Common Crawl |
| `ingested_at` | string | when this project collected it |
| `content_hash` | string | hash of the text, used for deduplication |

## Scored fields (added by the gold step)

| Column | Type | Notes |
|---|---|---|
| `aliveness_score` | float | per-document machine-text signal, 0–100; observational, not calibrated (see methods.md) |
| `feat_*` | float/int | the fixed CPU feature family: `feat_token_count` and the lexical-diversity, entropy, compression, repetition and Zipf-alignment measures the scorer extracts |
| `scoring_version` | string | the feature regime that produced the score; travels with every row so regimes never mix |

## Configs on Hugging Face

- `corpus` (default): `gold/scored.parquet` — the scored documents, text and features.
- `registry`: `gold/doc_registry.parquet` — `doc_id` only, the full dedup ledger.
- `silver/*.parquet` — per-source normalised tables, before scoring.

Aggregate/analytics tables (`observatory.db`, `dashboard.db`, `data/timeline/*.csv`) are
derived views over the corpus, not the corpus itself.
