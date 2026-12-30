"""Paired source-cluster inference, with scorer-owned aggregation.

The caller supplies the frozen official aggregation function. HOTA, mAP, pooled
pixel metrics, queries and repeated episodes must not be averaged indiscriminately.
"""

from __future__ import annotations

from collections import Counter
from numbers import Real
import numpy as np

from .common import Invalid, finite, integer


def _score(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise Invalid("Scorer must return a real scalar")
    return finite(float(value), label)


def holm(p_values):
    names = list(p_values)
    values = np.asarray([finite(p_values[n], "p value") for n in names])
    if np.any((values < 0) | (values > 1)):
        raise Invalid("p values must be in [0,1]")
    order = np.argsort(values, kind="stable")
    adjusted, previous = {}, 0.0
    for rank, index in enumerate(order):
        value = min(1.0, max(previous, float(values[index]) * (len(values) - rank)))
        adjusted[names[index]] = value
        previous = value
    return adjusted


def paired_cluster_interval(pairs, aggregate, *, seed, draws=10000):
    """pairs = [{id, source_family, left, right}]; aggregate(records, weights).

    Each source/scene is resampled once, keeping all related videos, renderings
    and queries together. Only predesignated primary repeat=0 enters this input.
    Returned signs use the caller's common metric orientation.
    """
    integer(seed, "bootstrap seed")
    integer(draws, "bootstrap draws", 100)
    if not pairs or len({p["id"] for p in pairs}) != len(pairs):
        raise Invalid("Unique paired primary inputs required")
    families = sorted({p["source_family"] for p in pairs})
    if len(families) < 2:
        raise Invalid("At least two independent source families are needed")
    left, right = [p["left"] for p in pairs], [p["right"] for p in pairs]

    def difference(weights):
        a = _score(aggregate(left, weights), "left aggregate")
        b = _score(aggregate(right, weights), "right aggregate")
        return a - b

    estimate = difference([1] * len(pairs))
    rng = np.random.default_rng(seed)
    differences = np.empty(draws)
    for i in range(draws):
        selected = Counter(rng.choice(families, len(families), replace=True))
        differences[i] = difference([selected[p["source_family"]] for p in pairs])
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "difference": estimate,
        "ci95": [float(low), float(high)],
        "source_families": len(families),
        "paired_inputs": len(pairs),
        "draws": draws,
        "seed": seed,
        "method": "paired source-cluster percentile bootstrap",
        "aggregation": "caller-supplied frozen official scorer",
    }


def paired_cluster_randomization(pairs, aggregate, *, seed, draws=10000):
    """Two-sided cluster label-swap test; no frame/query pseudo-replication."""
    integer(seed, "randomization seed")
    integer(draws, "randomization draws", 100)
    families = sorted({p["source_family"] for p in pairs})
    if len(families) < 2 or len({p["id"] for p in pairs}) != len(pairs):
        raise Invalid("Unique pairs and at least two independent sources required")
    weights = [1] * len(pairs)
    observed = abs(
        _score(aggregate([p["left"] for p in pairs], weights), "left aggregate")
        - _score(aggregate([p["right"] for p in pairs], weights), "right aggregate")
    )
    rng, exceed = np.random.default_rng(seed), 0
    for _ in range(draws):
        flip = dict(zip(families, rng.integers(0, 2, len(families)), strict=True))
        left = [p["right"] if flip[p["source_family"]] else p["left"] for p in pairs]
        right = [p["left"] if flip[p["source_family"]] else p["right"] for p in pairs]
        effect = abs(
            _score(aggregate(left, weights), "left permutation")
            - _score(aggregate(right, weights), "right permutation")
        )
        exceed += effect >= observed - 1e-15
    return {
        "p_value": (exceed + 1) / (draws + 1),
        "seed": seed,
        "draws": draws,
        "source_families": len(families),
        "method": "paired source-cluster label randomization",
    }
