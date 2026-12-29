"""Experimental Conditional Gittins for aligned, finite response matrices."""

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from gittins_shrinking_posterior import compute_finite_population_batch_roots_lookup_table


@dataclass(frozen=True)
class Step:
    arm: int
    columns: tuple[int, ...]
    cost: float  # cumulative, including pilot observations
    recommendation: int | None  # unavailable until the pilot is paid for


def pilot_prior(mean: float) -> tuple[float, float]:
    """F4 (0.20) buckets, expressed as (mean, variance)."""
    if mean < 0.20:
        return 0.20, 0.01
    if mean < 0.50:
        return 0.40, 0.02
    if mean < 0.675:
        return 0.60, 0.02
    return 0.75, 0.01


_COST_SCALE = 1e-4
_NOISE_VARIANCE = 0.25


def _dp_surcharge(n: int, variance: float, mean_price: float) -> float:
    """Minimum common per-item penalty for the full-arm commitment benchmark."""
    expected_gain = math.sqrt((variance + _NOISE_VARIANCE / n) / (2 * math.pi))
    return max(0.0, expected_gain / n - _COST_SCALE * mean_price)


def _index_table(n, variance, prices, index_rule):
    costs = prices
    cost_scale = _COST_SCALE
    if index_rule == "dp_shift":
        scale = 1.0
        shift = _dp_surcharge(n, variance, prices.mean())
        if shift > 0:
            # Deduplicate at the precision used by the DP. At zero shift,
            # keep the original pricing order to preserve float32 roots.
            costs = (_COST_SCALE * prices + shift).astype(np.float32)
            cost_scale = 1.0
    else:
        scale = min(1.0, 1.1 * math.sqrt(n / (n + 220)))

    unique, price_id = np.unique(costs, return_inverse=True)
    roots = np.asarray(compute_finite_population_batch_roots_lookup_table(
        prior_variance=variance, tau_sq_cell=_NOISE_VARIANCE, n_examples=n,
        batch_size=1, costs_per_arm=unique, cost_scaling_factor=cost_scale,
    ), dtype=np.float32)
    return roots, price_id, scale


def conditional_trace(
    matrix, prices, *, pilot_batch: int, budget: float, seed: int = 0,
    pilot_arms=None, item_order=None,
    index_rule: Literal["conditional", "dp_shift"] = "conditional",
) -> list[Step]:
    """Simulate a paid pilot followed by index decisions and LCB recommendations.

    Each column must represent the same item across arms. Optional pilot arms
    and per-arm permutations support paired replays. A batch is atomic. Raise
    if the pilot cannot fit, and stop before the first unaffordable later batch.

    Use "conditional" for the empirical root multiplier or "dp_shift" for
    the common Bellman surcharge. Both debit the original item prices.
    """
    if index_rule not in ("conditional", "dp_shift"):
        raise ValueError("unknown index_rule")
    raw = np.asarray(matrix)
    prices = np.asarray(prices, dtype=float)
    if raw.ndim != 2 or not raw.size:
        raise ValueError("expected a nonempty arm-by-item matrix")
    k, n = raw.shape
    if prices.shape != (k,) or not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError("expected one finite positive price per arm")
    if not isinstance(pilot_batch, (int, np.integer)) or not 1 <= pilot_batch <= n:
        raise ValueError("pilot_batch must be between 1 and the number of items")
    if not math.isfinite(budget) or budget < 0:
        raise ValueError("invalid budget")

    rng = np.random.default_rng(seed)
    m = min(16, k)
    if pilot_arms is None:
        pilot_arms = rng.choice(k, m, replace=False)
    arms = np.asarray(pilot_arms)
    if (arms.shape != (m,) or arms.dtype.kind not in "iu" or len(np.unique(arms)) != m
            or arms.min() < 0 or arms.max() >= k):
        raise ValueError("invalid pilot arm selection")
    if item_order is None:
        item_order = rng.permuted(np.broadcast_to(np.arange(n), (k, n)), axis=1)
    order = np.asarray(item_order)
    if (order.shape != raw.shape or order.dtype.kind not in "iu"
            or not np.all(np.sort(order, axis=1) == np.arange(n))):
        raise ValueError("each arm needs a permutation of the item indices")

    counts = np.zeros(k, dtype=int)
    totals = np.zeros(k)
    corrections = np.zeros(k)
    reference_sum = np.zeros(n)
    reference_count = 0
    spent = 0.0
    limit = budget + 32 * np.spacing(float(budget))
    steps = []

    def observe(a, size):
        nonlocal spent, reference_count
        cols = order[a, counts[a]:counts[a] + size]
        values = np.asarray(raw[a, cols], dtype=np.float32)
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("observed scores must be in [0, 1]")
        spent += size * prices[a]
        totals[a] += values.sum(dtype=float)
        counts[a] += size
        steps.append(Step(int(a), tuple(map(int, cols)), float(spent), None))
        if counts[a] == n and reference_count < 8:
            # Only fully observed rows can contribute to the item baseline.
            reference_sum[:] += np.asarray(raw[a], dtype=np.float32)
            reference_count += 1
            centered = (reference_sum - reference_sum.mean()) / reference_count
            corrections.fill(0)
            for i in np.flatnonzero((counts > 0) & (counts < n)):
                corrections[i] = centered[order[i, :counts[i]]].sum()
        elif reference_count and counts[a] < n:
            corrections[a] += (reference_sum[cols].sum() - size * reference_sum.mean()) / reference_count
        else:
            corrections[a] = 0
        return bool(np.any((values > 0) & (values < 1)))

    continuous = False
    for a in arms:
        if spent + pilot_batch * prices[a] > limit:
            raise ValueError("budget does not cover the pilot")
        continuous |= observe(a, pilot_batch)
    mu, variance = pilot_prior(totals.sum() / (m * pilot_batch))
    roots, price_id, scale = _index_table(n, variance, prices, index_rule)
    stages = np.arange(n + 1, dtype=float)
    latent = 1 / (1 / variance + 4 * stages)
    gain = (1 + 4 * (n - stages) * latent) / n
    sd = np.sqrt(((n - stages)**2 * latent + (n - stages) * 0.25) / n**2)
    while True:
        residual = totals - 0.5 * corrections - counts * mu
        mean = (mu + gain[counts] * residual).astype(np.float32).astype(float)
        best = int(np.argmax(mean - sd[counts]))
        last = steps[-1]
        steps[-1] = Step(last.arm, last.columns, last.cost, best)
        if np.all(counts == n):
            return steps
        index = mean - scale * roots[price_id, counts].astype(float)
        index[counts == n] = -np.inf
        a = int(np.argmax(index))
        size = min(n, 4) if continuous and counts[a] == 0 else 1
        if spent + size * prices[a] > limit:
            return steps
        observe(a, size)
