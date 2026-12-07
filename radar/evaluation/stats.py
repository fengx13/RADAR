"""Shared statistics for the unified scorer: Wilson intervals and stratified patient-level bootstrap.

Bootstrap design (approved 2026-10-21): resample patients with replacement within each sampling
stratum (S1-S4), 2,000 replicates, fixed seed, percentile 95% interval. A replicate where the
statistic is undefined (e.g. no positives) is skipped and the count of skipped replicates is reported.
"""
from __future__ import annotations

import math
import random

from radar.common.seeding import stable_seed

B_DEFAULT = 2000


def wilson(k, n, z=1.96):
    if not n:
        return None, None, None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(p, 4), round(centre - half, 4), round(centre + half, 4)


def bootstrap(records, stat, *, strata_key="stratum", B=B_DEFAULT, seed_text="radar-bootstrap"):
    """Point estimate and stratified percentile 95% CI of stat(records)."""
    point = stat(records)
    if point is None:
        return {"value": None, "ci95": [None, None], "B": B, "skipped": None}
    groups = {}
    for r in records:
        groups.setdefault(r.get(strata_key), []).append(r)
    rng = random.Random(stable_seed(seed_text))
    values, skipped = [], 0
    for _ in range(B):
        sample = [g[rng.randrange(len(g))] for g in groups.values() for _ in range(len(g))]
        v = stat(sample)
        if v is None:
            skipped += 1
        else:
            values.append(v)
    if not values:
        return {"value": round(point, 4), "ci95": [None, None], "B": B, "skipped": skipped}
    values.sort()
    lo = values[int(0.025 * (len(values) - 1))]
    hi = values[int(math.ceil(0.975 * (len(values) - 1)))]
    return {"value": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "B": B, "skipped": skipped}


def proportion(records, num, den):
    """stat(records) helper: share of records passing den() that also pass num(); None if none qualify."""
    sel = [r for r in records if den(r)]
    return (sum(1 for r in sel if num(r)) / len(sel)) if sel else None


def auroc(scores_pos, scores_neg):
    if not scores_pos or not scores_neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in scores_pos for n in scores_neg)
    return wins / (len(scores_pos) * len(scores_neg))


def ece_brier(pairs, bins=10):
    """pairs = [(predicted probability 0-1, outcome 0/1)] -> (ECE, Brier); None if empty."""
    if not pairs:
        return None, None
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(p, y) for p, y in pairs if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if sel:
            total += len(sel) / len(pairs) * abs(sum(p for p, _ in sel) / len(sel) - sum(y for _, y in sel) / len(sel))
    return total, brier
