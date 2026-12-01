"""Observation features of the order book: representation and filters.

Pipeline: raw data -> order book states -> features (this module) -> filters.

Representations (how prices are expressed):
    "state":  every state relative to its own best ask, in bps. Shows the
              shape of each book snapshot, but no price movement between
              states (every snapshot's best ask is 0).
    "window": every state relative to the best ask of the *current* state,
              in bps. Earlier states show where the price came from.
Sizes are always divided by the inventory.

Filters run along time and are causal: a state's value only depends on that
state and earlier ones, so no information from after the decision leaks in.
    "none", "moving average" (mean of the last `window` states),
    "exponential" (exponentially weighted, span `window`).
Missing book levels (size 0) are left out of averages and stay 0.

Output layout as Orderbook.getBidAskFeatures: (2 * lookback, levels, 2),
oldest state first, a bids row and an asks row per state, [price, size].
"""

import numpy as np

REPRESENTATIONS = ("window", "state")
SMOOTHING = ("none", "moving average", "exponential")


def warmup(smoothing, window):
    """Extra past states a filter needs before the first state it outputs."""
    if smoothing == "moving average":
        return max(0, window - 1)
    if smoothing == "exponential":
        return 3 * max(1, window)  # weights beyond this are < 5 %
    return 0


def history(lookback, smoothing="none", window=1):
    """States the features of one decision read: lookback plus warm-up."""
    return lookback + warmup(smoothing, window)


def _smooth(values, present, smoothing, window):
    """Causal filter along axis 0 of values (n, ...), ignoring entries where
    present is False."""
    if smoothing == "none":
        return values
    v = np.where(present, values, 0.0)
    w = present.astype(float)
    if smoothing == "moving average":
        cv = np.cumsum(v, axis=0)
        cw = np.cumsum(w, axis=0)
        cv = np.concatenate([np.zeros_like(cv[:1]), cv])
        cw = np.concatenate([np.zeros_like(cw[:1]), cw])
        hi = np.arange(1, len(values) + 1)
        lo = np.maximum(0, hi - window)
        num = cv[hi] - cv[lo]
        den = cw[hi] - cw[lo]
    else:
        alpha = 2.0 / (window + 1.0)
        num = np.empty_like(v)
        den = np.empty_like(w)
        num[0], den[0] = v[0], w[0]
        for k in range(1, len(v)):
            num[k] = (1 - alpha) * num[k - 1] + alpha * v[k]
            den[k] = (1 - alpha) * den[k - 1] + alpha * w[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return np.where(present, out, 0.0)


def book_features(orderbook, state_index, lookback, qty, levels,
                  representation="window", smoothing="none", window=1):
    n = history(lookback, smoothing, window)
    raw = orderbook.getBidAskFeatures(state_index, n, qty=qty, normalize=False, levels=levels)
    # (2n, levels, 2) -> (n, 2 sides, levels)
    prices = raw[..., 0].reshape(n, 2, levels).astype(np.float64)
    sizes = raw[..., 1].reshape(n, 2, levels).astype(np.float64)
    present = sizes > 0
    if representation == "window":
        anchor = prices[-1, 1, 0]  # best ask of the current state
    elif representation == "state":
        anchor = prices[:, 1:2, 0:1]  # best ask of each state
    else:
        raise ValueError("Unknown feature representation: %s" % representation)
    with np.errstate(invalid="ignore", divide="ignore"):
        bps = np.where(present, (prices / anchor - 1.0) * 1e4, 0.0)
    sizes = sizes / qty
    bps = _smooth(bps, present, smoothing, window)
    sizes = _smooth(sizes, present, smoothing, window)
    out = np.stack([bps, sizes], axis=-1)[-lookback:]  # (lookback, 2, levels, 2)
    return out.reshape(2 * lookback, levels, 2)
