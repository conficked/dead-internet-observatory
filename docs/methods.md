# The machine-text signal: methods and caveats

Every document gets an `aliveness_score` from a fixed, CPU-only feature regime. It is an
**observational signal, not a calibrated probability** of machine authorship, and not an
estimate of how much of the web is synthetic. It is kept in the corpus as a labelled
feature to study and calibrate against.

## Features

The headline score combines a fixed set of signals (provisional weights, not measured
optima):

| Signal | Interpretation |
|---|---|
| MTLD | lexical diversity |
| Sentence-length variance | variation in sentence lengths |
| Bigram repetition | repeated adjacent word pairs |
| Zipf alignment | fit to a ranked word-frequency distribution |
| Compression ratio | repetition / predictability in encoded text |
| Character entropy | character-distribution diversity |

Hapax ratio, Yule's K, windowed lexical diversity, type-token ratio and (optionally)
perplexity are also extracted and stored, but kept out of the headline so vocabulary
richness is not double-counted. All features are CPU-only so every source uses the same
regime. `config/config.yaml` holds the weights and scaling; `scripts/feature_ablation.py`,
`scripts/calibrate_detector.py` and `scripts/weight_sensitivity.py` probe them.

## Why it is only a signal

Earlier work on this corpus (the "Internet Aliveness Index") found the score tracked genre
and source mix more than authorship. That is why the number is not presented as a verdict:
a forum post and a news article differ on these features regardless of who or what wrote
them. The honest use is comparative and longitudinal — how the distribution of these
features shifts across sources and across capture dates — alongside proper calibration
against labelled data. The `scoring_version` column lets any such analysis hold the regime
fixed.
