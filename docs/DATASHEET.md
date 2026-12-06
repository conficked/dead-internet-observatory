# Datasheet: Dead Internet Observatory corpus

Following the "Datasheets for Datasets" prompts, briefly.

## Motivation
Built to study how public web text changes over time across many sources, and to provide a
dated, labelled corpus for that study and for general web-text use. Maintained by
[conficked](https://github.com/conficked) as a personal research project; no external funding.

## Composition
One row per document. Sources: Common Crawl, Reddit, Hacker News, news RSS, Wikipedia,
YouTube, Stack Overflow, Steam, Substack, Mastodon, Bluesky, 4chan, GitHub, Wayback,
Twitter/X, LinkedIn. Each row carries text, provenance, a capture/authored date, and a
CPU-feature vector with a machine-text signal. Documents under ~50 tokens are not scored.
English-dominant. The corpus is a sample, not a census of any source or of the web.

## Collection
Autonomous collectors run on free GitHub Actions runners on fixed schedules, using public
APIs, RSS, and Common Crawl. Raw captures (bronze) are normalised and deduplicated by
content hash (silver), then scored and appended to the gold table. Persistent state lives on
Hugging Face. Collection is polite and CPU-only; no paid APIs, no GPU.

## Preprocessing / labelling
Normalisation to a single schema, dedup by `content_hash` and `doc_id`, and a fixed
linguistic feature regime (`scoring_version`). The `aliveness_score` is observational and
uncalibrated; see docs/methods.md.

## Uses and limits
Suitable as a general dated web-text corpus and for diachronic / machine-text-detection
research. Not a random sample of the web; coverage varies by source and date; one cloud
network makes every Common Crawl visit, so sites that block data-center traffic are
under-represented. The machine-text signal must not be read as a probability of authorship.

## Distribution and maintenance
Published on Hugging Face, updated several times a day by the pipeline. Code is MIT;
collected web content keeps its original terms. Removal requests: open a repo issue with
only the record's `doc_id`.
