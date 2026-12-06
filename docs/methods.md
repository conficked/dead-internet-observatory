# Scoring

Each document gets an `aliveness_score` (0-100) and a `feat_*` feature vector from a fixed,
CPU-only regime. `scoring_version` records the regime so versions never mix.

Headline features and weights (`config/config.yaml`):

| Feature | Weight | Measures |
|---|---|---|
| MTLD | 25% | lexical diversity |
| Sentence-length variance | 18% | variation in sentence lengths |
| Bigram repetition | 17% | repeated adjacent word pairs |
| Zipf alignment | 12% | fit to a ranked word-frequency distribution |
| Compression ratio | 14% | repetition / predictability in encoded text |
| Character entropy | 14% | character-distribution diversity |

Also extracted and stored, kept out of the headline: hapax ratio, Yule's K, windowed
lexical diversity, type-token ratio, and (optionally) perplexity.

`scripts/feature_ablation.py`, `scripts/calibrate_detector.py` and
`scripts/weight_sensitivity.py` probe the features and weights. The score correlates with
genre and source mix, so use it comparatively and calibrate against labelled data.
