# Dead Internet Observatory

A dated, multi-source corpus of public web text. ~18 collectors sample public text daily;
a bronze/silver/gold pipeline normalises, deduplicates and scores each document, and
publishes it to Hugging Face.

Dataset: https://huggingface.co/datasets/conficked/dead-internet-observatory

## Corpus

- one row per document, one schema across all sources
- 2013 to 2026 by capture date, growing
- text, provenance, and a per-document feature vector
- schema: [docs/schema.md](docs/schema.md)

Sources: common_crawl, reddit, hackernews, news, wikipedia, youtube, stackoverflow, steam,
substack, mastodon, bluesky, fourchan, github, wayback, twitter, linkedin.

## Pipeline

```
minions/                    -> bronze  (raw jsonl, per source)
pipeline.bronze_ingestion   -> silver  (parquet, deduped by content hash)
pipeline.silver_processing  -> gold/scored.parquet
scripts/push_to_hf.py       -> Hugging Face
```

Runs in GitHub Actions. CPU only, no paid APIs. State lives on Hugging Face and is restored
at the start of each run.

## Load

```python
from datasets import load_dataset
ds = load_dataset("conficked/dead-internet-observatory", "corpus", split="train", streaming=True)
```

Configs: `corpus` (default), `registry` (doc ids only).

## Local

```bash
pip install -r requirements-minions.txt
python -m minions.hackernews_bot
pip install -r requirements-pipeline.txt
python -m pipeline.bronze_ingestion
python -m pipeline.silver_processing
pytest tests/
```

## Removal

Open an issue with only the record's `doc_id`.

## License

MIT (code). Collected content keeps its original terms.
