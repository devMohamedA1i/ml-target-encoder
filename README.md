# ml-target-encoder

Out-of-fold smoothed target encoder and frequency encoder for high-cardinality categorical features. Written in Python for classical ML, feature engineering, and model evaluation, it runs locally and its test suite is fully testable offline.

## Problem

Raw target means overfit rare categories and leak when fit on the same rows. Out-of-fold encoding computes each row's value from other folds, with Bayesian smoothing toward the global mean.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Encode a JSONL dataset:

```bash
ml-target-encoder data.jsonl --format json
```

3. Stronger smoothing:

```bash
ml-target-encoder data.jsonl --smoothing 50
```

## Architecture

Smoothing is `(sum + m*global_mean) / (count + m)`. OOF folds are deterministic by index modulo; unseen categories at transform time fall back to the global mean. Frequency encoding maps categories to occurrence rates (0 for unseen).

## Usage

```python
from ml_target_encoder import TargetEncoder

encoder = TargetEncoder(smoothing=10)
oof = encoder.fit_transform_oof(cats, y)
print(oof[:3])
```

CLI flags: positional `data` (or `-`), `--category`, `--target`, `--smoothing`, and `--format {text,json}`.

## License

Apache-2.0. See [LICENSE](LICENSE).
