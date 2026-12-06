# Dead Internet Observatory

**A continuously collected, dated, multi-source corpus of public web text.**

Autonomous collectors ("minions") sample public text from ~18 sources every day. A
bronze → silver → gold pipeline normalises each document to one schema, deduplicates it,
stamps it with the date it was captured, and scores it with a fixed set of CPU-only
linguistic features. The result is published as a single versioned dataset on Hugging Face.

**Dataset: [huggingface.co/datasets/conficked/dead-internet-observatory](https://huggingface.co/datasets/conficked/dead-internet-observatory)**

The corpus is built to be used, not just looked at: every document carries its source, its
capture date (2013–2026 and growing), and a per-document feature vector, so it serves both
as a general web-text corpus and as a labelled resource for studying how web writing has
changed over time, including the arrival of machine-generated text.

---

## What's in it

One row per document, one schema across every source. Full column list in
[docs/schema.md](docs/schema.md).

| Field | What it is |
|---|---|
| `doc_id` | Stable sha256 identity, deduplicated across sources |
| `source`, `category` | Where it came from (`common_crawl`, `reddit`, `news`, `wikipedia`, …) and its kind (`web`, `social`, `news`, `wiki`, `blog`) |
| `url`, `domain`, `title`, `author` | Provenance, where available |
| `text`, `text_length` | The captured text and its length |
| `created_dt`, `crawl_partition` | When the document was authored or captured (the time axis) |
| `aliveness_score`, feature columns, `scoring_version` | Per-document linguistic features and a machine-text signal (see [the signal, honestly](#the-signal-honestly)) |

Sources currently collected: Common Crawl, Reddit, Hacker News, news RSS, Wikipedia,
YouTube, Stack Overflow, Steam, Substack, Mastodon, Bluesky, 4chan, GitHub, Wayback,
Twitter/X, LinkedIn.

## How it's built

```
minions/*                   daily collectors, one per source  → bronze (raw JSONL)
pipeline.bronze_ingestion   normalise + dedup by content_hash → silver (parquet, per source)
pipeline.silver_processing  score + append to gold            → gold/scored.parquet
scripts/push_to_hf.py       publish the corpus + card         → Hugging Face
```

Everything runs in GitHub Actions on free runners: each `minion_*.yml` on its own schedule,
`daily_sweep.yml` for the fast sources every morning, and `pipeline_and_index.yml` to score
and publish several times a day. Persistent state (the gold table and the document registry)
lives on Hugging Face and is restored at the start of each run, so nothing large passes
through git. Collection and scoring use only CPU; no paid APIs, no GPU.

### The signal, honestly

Each document is scored by a fixed, CPU-only feature regime (lexical diversity, sentence-length
variance, bigram repetition, Zipf alignment, compression ratio, character entropy, and
related measures; see [docs/methods.md](docs/methods.md)). This `aliveness_score` is an
**observational signal, not a calibrated probability** that a document was machine-written:
earlier analysis found it tracks genre and source mix as much as authorship. It is kept in the
corpus as one more labelled feature to study and calibrate against, not as a verdict. The
scoring version travels with every row so regimes never silently mix.

## Use it

```python
from datasets import load_dataset

# the full scored corpus (text + features + capture date)
ds = load_dataset("conficked/dead-internet-observatory", "corpus", split="train", streaming=True)
for doc in ds:
    print(doc["created_dt"], doc["source"], doc["text"][:200])
```

Configs: `corpus` (the scored documents, default), `registry` (document ids only).
See the [dataset card](docs/hf_dataset_card.md) and [datasheet](docs/DATASHEET.md).

## Run a collector locally

```bash
pip install -r requirements-minions.txt
python -m minions.hackernews_bot      # writes raw JSONL under data/bronze/
pip install -r requirements-pipeline.txt
python -m pipeline.bronze_ingestion   # bronze → silver
python -m pipeline.silver_processing  # silver → gold/scored.parquet
```

Tests: `pytest tests/`.

## Limits

- The corpus is what each collector sampled, not a random sample of the whole web. Coverage
  varies by source and by date; English-dominant.
- Every Common Crawl visit comes from one cloud network, so sites that block data-center
  traffic are under-represented.
- The machine-text signal is observational and uncalibrated; see above.

To request removal of a record, open an issue containing only its `doc_id`.

## License

Code is MIT licensed. Collected web content remains subject to its original terms.
