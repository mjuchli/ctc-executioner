"""Summary statistics for evaluation results.

The main question is whether a strategy executes better than simply sending
a market order at the start, and whether the agent beats the best simple
strategy. Strategies are evaluated on identical episodes, so they are
compared pairwise per episode, which removes most of the market noise.

Episodes are not independent: they are rolling windows, and two episodes
whose start times are less than one horizon apart overlap in time and see
the same market moves. The confidence intervals account for this with a
kernel (Newey-West style) estimator over time: every pair of episodes is
weighted by the share of their windows that overlaps, 1 at the same start,
falling linearly to 0 at one horizon apart (episodes in different files do
not overlap). The degrees of freedom are the number of independent windows,
i.e. the covered time span divided by the horizon. With ~25 windows per
hour of data, intervals are much wider than the episode count suggests.
"""

import math

import numpy as np
from scipy import stats as scipy_stats


def independent_windows(records):
    """Effective number of independent episodes: per file, the time span the
    episodes start in divided by the horizon, plus one; at most the number of
    episodes."""
    spans = {}
    for r in records:
        lo, hi = spans.get(r["file"], (math.inf, -math.inf))
        spans[r["file"]] = (min(lo, r["start_ts"]), max(hi, r["start_ts"]))
    if not records:
        return 0.0
    horizon = records[0]["horizon"]
    # Never more independent observations than episodes (sparse sampling of
    # a long period).
    return min(float(len(records)), sum((hi - lo) / horizon + 1 for lo, hi in spans.values()))


def _overlap_variance(e, files, ts, horizon):
    """(1/n²) Σ_i Σ_j w_ij e_i e_j with w_ij = max(0, 1 − |t_i − t_j| / horizon)
    for episodes of the same file. The triangular kernel keeps it ≥ 0."""
    n = e.size
    order = sorted(range(n), key=lambda i: (files[i], ts[i]))
    total = float(np.dot(e, e))
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            if files[j] != files[i]:
                break
            dt = ts[j] - ts[i]
            if dt >= horizon:
                break
            total += 2.0 * (1.0 - dt / horizon) * e[i] * e[j]
    return max(total, 0.0) / n**2


def mean_ci(values, records=None):
    """(mean, half width of the 95% confidence interval).

    Without records, episodes are treated as independent. With records (one
    per value, for start times, files and horizon), overlapping episodes are
    accounted for as described in the module docstring.
    """
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return math.nan, math.nan
    mean = float(a.mean())
    if records is None:
        if a.size == 1:
            return mean, math.nan
        return mean, float(scipy_stats.t.ppf(0.975, a.size - 1) * a.std(ddof=1) / math.sqrt(a.size))
    g = independent_windows(records)
    if a.size < 2 or g < 2:
        return mean, math.nan
    var = _overlap_variance(
        a - mean, [r["file"] for r in records], [r["start_ts"] for r in records], records[0]["horizon"]
    )
    return mean, float(scipy_stats.t.ppf(0.975, g - 1) * math.sqrt(var))


def summarize(records):
    """Per strategy summary of a list of episode records."""
    q = [r["quality"] for r in records]
    mean, ci = mean_ci(q, records)
    mean_bps, ci_bps = mean_ci([r["quality_bps"] for r in records], records)
    n = len(records)
    return {
        "episodes": n,
        "windows": int(round(independent_windows(records))),
        "quality_mean": mean,
        "quality_ci": ci,
        "quality_median": float(np.median(q)) if n else math.nan,
        "quality_std": float(np.std(q, ddof=1)) if n > 1 else math.nan,
        "quality_bps_mean": mean_bps,
        "quality_bps_ci": ci_bps,
        "env_return_mean": float(np.mean([r["env_return"] for r in records])) if n else math.nan,
        "market_share": float(np.mean([r["qty_market"] / r["inventory"] for r in records])) if n else math.nan,
        "unexecuted_mean": float(np.mean([r["qty_unexecuted"] for r in records])) if n else math.nan,
        "steps_mean": float(np.mean([len(r["steps"]) for r in records])) if n else math.nan,
    }


def compare(records, baseline_records):
    """Paired comparison of a strategy with a baseline on the same episodes.

    Positive differences mean the strategy executed at a better price.
    """
    assert len(records) == len(baseline_records)
    for r, b in zip(records, baseline_records):
        assert (r["file"], r["start_index"]) == (b["file"], b["start_index"]), "episodes differ"
    d = np.array([r["quality"] - b["quality"] for r, b in zip(records, baseline_records)])
    mean, ci = mean_ci(d, records)
    return {
        "diff_mean": mean,
        "diff_ci": ci,
        "windows": int(round(independent_windows(records))),
        # The difference is significant at 95% if the interval excludes 0.
        "significant": bool(not math.isnan(ci) and abs(mean) > ci),
        "win_rate": float(np.mean(d > 1e-12)) if d.size else math.nan,
        "loss_rate": float(np.mean(d < -1e-12)) if d.size else math.nan,
    }
