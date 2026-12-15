"""Out-of-fold smoothed target encoding and frequency encoding."""

from __future__ import annotations

from collections import Counter, defaultdict


class TargetEncoder:
    def __init__(self, smoothing=10.0, n_splits=5):
        if smoothing < 0 or n_splits < 2:
            raise ValueError("smoothing must be >= 0 and n_splits >= 2")
        self.smoothing = float(smoothing)
        self.n_splits = int(n_splits)
        self.global_mean_ = 0.0
        self.encoding_ = {}

    def _smoothed(self, sums, counts, key):
        global_mean = self.global_mean_
        return (sums.get(key, 0.0) + global_mean * self.smoothing) / (
            counts.get(key, 0) + self.smoothing
        )

    def fit(self, categories, targets):
        if len(categories) != len(targets):
            raise ValueError("categories/targets length mismatch")
        self.global_mean_ = sum(targets) / len(targets) if targets else 0.0
        sums, counts = defaultdict(float), Counter()
        for cat, target in zip(categories, targets, strict=True):
            sums[str(cat)] += float(target)
            counts[str(cat)] += 1
        self.encoding_ = {k: round(self._smoothed(sums, counts, k), 10) for k in counts}
        self.counts_ = dict(counts)
        return self

    def transform(self, categories):
        return [self.encoding_.get(str(c), self.global_mean_) for c in categories or []]

    def fit_transform_oof(self, categories, targets):
        if len(categories) != len(targets):
            raise ValueError("categories/targets length mismatch")
        self.global_mean_ = sum(targets) / len(targets) if targets else 0.0
        sums, counts = defaultdict(float), Counter()
        for cat, target in zip(categories, targets, strict=True):
            sums[str(cat)] += float(target)
            counts[str(cat)] += 1
        self.encoding_ = {k: round(self._smoothed(sums, counts, k), 10) for k in counts}
        self.counts_ = dict(counts)
        out = [0.0] * len(categories)
        for fold in range(self.n_splits):
            fold_sums, fold_counts = defaultdict(float), Counter()
            for i, (cat, target) in enumerate(zip(categories, targets, strict=True)):
                if i % self.n_splits == fold:
                    continue
                fold_sums[str(cat)] += float(target)
                fold_counts[str(cat)] += 1
            fold_total = sum(targets[i] for i in range(len(targets)) if i % self.n_splits != fold)
            fold_n = sum(1 for i in range(len(targets)) if i % self.n_splits != fold)
            fold_mean = fold_total / fold_n if fold_n else self.global_mean_
            for i, cat in enumerate(categories):
                if i % self.n_splits != fold:
                    continue
                key = str(cat)
                out[i] = (fold_sums.get(key, 0.0) + fold_mean * self.smoothing) / (
                    fold_counts.get(key, 0) + self.smoothing
                )
        return out


class FrequencyEncoder:
    def __init__(self):
        self.frequencies_ = {}

    def fit(self, categories):
        counts = Counter(str(c) for c in categories or [])
        total = sum(counts.values()) or 1
        self.frequencies_ = {k: v / total for k, v in counts.items()}
        self.counts_ = dict(counts)
        return self

    def transform(self, categories):
        return [self.frequencies_.get(str(c), 0.0) for c in categories or []]
