"""
Attribution models: who gets credit for a conversion?

Every function takes journeys (a list of channel lists, in touch order) and a
matching list of 0/1 conversion flags, and returns {channel: credited
conversions}. Credits always add up to the total number of conversions.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence

import numpy as np

Journey = Sequence[str]
Credits = dict[str, float]


def _rule_based(journeys: Sequence[Journey], converted: Sequence[int],
                weights: Callable[[int], np.ndarray]) -> Credits:
    credit: Credits = defaultdict(float)
    for path, conv in zip(journeys, converted):
        if not conv or not path:
            continue
        w = weights(len(path))
        for ch, wi in zip(path, w):
            credit[ch] += float(wi)
    return dict(credit)


def first_touch(journeys, converted) -> Credits:
    return _rule_based(journeys, converted, lambda n: np.eye(1, n, 0).ravel())


def last_touch(journeys, converted) -> Credits:
    return _rule_based(journeys, converted, lambda n: np.eye(1, n, n - 1).ravel())


def linear(journeys, converted) -> Credits:
    return _rule_based(journeys, converted, lambda n: np.full(n, 1.0 / n))


def time_decay(journeys, converted, half_life: float = 1.0) -> Credits:
    """Each step back from the conversion halves the weight (half_life touches)."""
    def w(n):
        raw = 0.5 ** (np.arange(n)[::-1] / half_life)
        return raw / raw.sum()
    return _rule_based(journeys, converted, w)


def position_based(journeys, converted, ends: float = 0.4) -> Credits:
    """U-shaped: 40% to first touch, 40% to last, 20% split across the middle."""
    def w(n):
        if n == 1:
            return np.array([1.0])
        if n == 2:
            return np.array([0.5, 0.5])
        mid = (1 - 2 * ends) / (n - 2)
        return np.array([ends] + [mid] * (n - 2) + [ends])
    return _rule_based(journeys, converted, w)


# ------------------------------------------------------------------ Markov

START, CONV, NULL = "(start)", "(conversion)", "(null)"


def _transition_matrix(journeys, converted):
    """First-order transition probabilities between start, channels, conversion, null."""
    channels = sorted({c for p in journeys for c in p})
    states = [START, *channels, CONV, NULL]
    idx = {s: i for i, s in enumerate(states)}
    counts = np.zeros((len(states), len(states)))
    for path, conv in zip(journeys, converted):
        if not path:
            continue
        seq = [START, *path, CONV if conv else NULL]
        for a, b in zip(seq, seq[1:]):
            counts[idx[a], idx[b]] += 1
    counts[idx[CONV], idx[CONV]] = 1  # absorbing
    counts[idx[NULL], idx[NULL]] = 1
    rows = counts.sum(axis=1, keepdims=True)
    rows[rows == 0] = 1
    return states, idx, counts / rows


def _conversion_probability(P: np.ndarray, idx: dict, removed: str | None = None) -> float:
    """Probability of reaching CONV from START; a removed channel sends users to NULL."""
    P = P.copy()
    if removed is not None:
        r = idx[removed]
        P[r, :] = 0
        P[r, idx[NULL]] = 1
    transient = [i for s, i in idx.items() if s not in (CONV, NULL)]
    Q = P[np.ix_(transient, transient)]
    R = P[np.ix_(transient, [idx[CONV]])]
    absorb = np.linalg.solve(np.eye(len(transient)) - Q, R).ravel()
    return float(absorb[transient.index(idx[START])])


def markov(journeys, converted) -> Credits:
    """Markov chain removal effect: how much would conversions drop without each channel?"""
    states, idx, P = _transition_matrix(journeys, converted)
    channels = [s for s in states if s not in (START, CONV, NULL)]
    base = _conversion_probability(P, idx)
    if base == 0:
        return {c: 0.0 for c in channels}
    effects = {c: 1 - _conversion_probability(P, idx, removed=c) / base for c in channels}
    total_effect = sum(effects.values())
    total_conv = float(sum(converted))
    return {c: e / total_effect * total_conv for c, e in effects.items()}


MODELS: dict[str, Callable[..., Credits]] = {
    "Last touch": last_touch,
    "First touch": first_touch,
    "Linear": linear,
    "Time decay": time_decay,
    "Position based": position_based,
    "Markov chain": markov,
}
