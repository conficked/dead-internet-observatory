"""Summarise the gold corpus into a compact stats file.

Reports corpus size and freshness per source and per capture year, plus the machine-text
signal distribution, so the health of collection (which sources are growing or stalled)
and the shape of the corpus are visible at a glance. Reads gold/scored.parquet in batches,
so it never loads the whole table into memory.

    python scripts/corpus_report.py --input data/gold/scored.parquet --out data/stats.json
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


def _year(value) -> str:
    if not value:
        return "unknown"
    s = str(value)
    return s[:4] if len(s) >= 4 and s[:4].isdigit() else "unknown"


def summarise(input_path: Path) -> dict:
    by_source = Counter()
    by_year = Counter()
    by_source_year = defaultdict(Counter)
    score_hist = Counter()  # 0-9, 10-19, ... bucketed aliveness_score
    total = 0

    parquet = pq.ParquetFile(str(input_path))
    names = set(parquet.schema_arrow.names)
    cols = [c for c in ("source", "created_dt", "crawl_partition", "aliveness_score") if c in names]

    for batch in parquet.iter_batches(columns=cols, batch_size=50_000):
        d = batch.to_pydict()
        n = len(next(iter(d.values()))) if d else 0
        total += n
        sources = d.get("source", [None] * n)
        dates = d.get("created_dt", [None] * n)
        parts = d.get("crawl_partition", [None] * n)
        scores = d.get("aliveness_score", [None] * n)
        for i in range(n):
            src = sources[i] or "unknown"
            yr = _year(dates[i] or parts[i])
            by_source[src] += 1
            by_year[yr] += 1
            by_source_year[src][yr] += 1
            sc = scores[i]
            if sc is not None:
                try:
                    score_hist[min(9, int(float(sc) // 10))] += 1
                except (ValueError, TypeError):
                    pass

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": total,
        "by_source": dict(by_source.most_common()),
        "by_year": dict(sorted(by_year.items())),
        "by_source_year": {s: dict(sorted(y.items())) for s, y in by_source_year.items()},
        "aliveness_score_histogram": {f"{b*10}-{b*10+9}": score_hist.get(b, 0) for b in range(10)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/gold/scored.parquet")
    parser.add_argument("--out", default="data/stats.json")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[stats] No corpus at {input_path}; nothing to summarise")
        return

    stats = summarise(input_path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))
    print(f"[stats] {stats['total_documents']:,} docs across {len(stats['by_source'])} sources → {out}")


if __name__ == "__main__":
    main()
