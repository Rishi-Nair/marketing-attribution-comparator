"""
Simulated customer journeys where the *true* value of every channel is known.

Real attribution data never tells you the right answer. Here we build a
world where we do know it, then check which attribution model gets closest.

How the world works:
  * 30% of users already intend to buy (high intent). They are far more likely
    to convert anyway, and their journeys are full of "intent" channels: brand
    search, direct visits, email clicks and coupon/affiliate sites.
  * Upper-funnel channels (display, paid social) show up early in journeys.
    Lower-funnel channels show up late, near the purchase.
  * Each touch genuinely lifts the chance of converting by a channel-specific
    amount (TRUE_LIFT). Some channels mostly "catch" people who would have
    bought anyway, so their true lift is small even though they are often last.

The true incremental conversions of a channel are the conversions that would
be lost if that channel's touches disappeared, computed exactly from the
model rather than estimated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHANNELS = [
    "Display", "Paid Social", "Organic Search", "Paid Search",
    "Email", "Affiliate", "Direct",
]

# Per-touch lift in the probability of converting (the "truth"). Two scenarios,
# because which attribution model looks best depends on how the world works.
TRUE_LIFT = {
    "Display": 0.010,
    "Paid Social": 0.022,
    "Organic Search": 0.016,
    "Paid Search": 0.022,
    "Email": 0.012,
    "Affiliate": 0.003,
    "Direct": 0.002,
}
SCENARIOS = {
    "Awareness matters": TRUE_LIFT,
    "Search does the heavy lifting": {
        "Display": 0.004,
        "Paid Social": 0.008,
        "Organic Search": 0.022,
        "Paid Search": 0.040,
        "Email": 0.020,
        "Affiliate": 0.004,
        "Direct": 0.002,
    },
}

# Baseline chance of converting with no marketing at all.
BASE_RATE = {"low": 0.004, "high": 0.10}
HIGH_INTENT_SHARE = 0.30

# How likely each channel is to appear early vs late in a journey, and how much
# more often high-intent users use it.
EARLY_WEIGHT = {
    "Display": 5.0, "Paid Social": 5.0, "Organic Search": 2.0,
    "Paid Search": 1.0, "Email": 0.6, "Affiliate": 0.3, "Direct": 0.4,
}
LATE_WEIGHT = {
    "Display": 0.8, "Paid Social": 1.0, "Organic Search": 2.0,
    "Paid Search": 3.5, "Email": 2.5, "Affiliate": 2.0, "Direct": 3.0,
}
INTENT_BOOST = {
    "Display": 1.0, "Paid Social": 1.0, "Organic Search": 1.5,
    "Paid Search": 2.5, "Email": 3.0, "Affiliate": 3.0, "Direct": 4.0,
}

# What a touch costs (GBP) for paid channels. Organic and direct are free.
COST_PER_TOUCH = {
    "Display": 0.12, "Paid Social": 0.35, "Organic Search": 0.0,
    "Paid Search": 0.80, "Email": 0.02, "Affiliate": 0.60, "Direct": 0.0,
}
PAID = [c for c in CHANNELS if COST_PER_TOUCH[c] > 0]

# Doubling a channel's budget buys fewer than double the touches (2 ** 0.7 = 1.6x):
# the extra money reaches less interested people at higher prices.
SATURATION = 0.7
# A budget plan may move each paid channel to between 50% and 150% of today's spend.
MIN_SCALE, MAX_SCALE = 0.5, 1.5


@dataclass
class World:
    journeys: list[list[str]]
    converted: np.ndarray       # 0/1 per user
    high_intent: np.ndarray     # bool per user
    touch_counts: np.ndarray    # users x channels
    lift: dict[str, float]      # the true per-touch lift used to generate it

    @property
    def spend(self) -> dict[str, float]:
        totals = self.touch_counts.sum(axis=0)
        return {c: float(totals[i] * COST_PER_TOUCH[c]) for i, c in enumerate(CHANNELS)}


def _channel_probs(position: float, high: bool) -> np.ndarray:
    w = np.array([
        ((1 - position) * EARLY_WEIGHT[c] + position * LATE_WEIGHT[c])
        * (INTENT_BOOST[c] if high else 1.0)
        for c in CHANNELS
    ])
    return w / w.sum()


def conversion_probability(touch_counts: np.ndarray, high_intent: np.ndarray,
                           lift: dict[str, float],
                           scale: dict[str, float] | None = None) -> np.ndarray:
    """P(convert) per user. `scale` multiplies a channel's touches (0 removes it)."""
    base = np.where(high_intent, BASE_RATE["high"], BASE_RATE["low"])
    lift = np.array([lift[c] for c in CHANNELS])
    s = np.array([(scale or {}).get(c, 1.0) for c in CHANNELS])
    log_no = np.log1p(-base) + (touch_counts * s) @ np.log1p(-lift)
    return 1 - np.exp(log_no)


def simulate(n_users: int = 100_000, seed: int = 42,
             lift: dict[str, float] | None = None) -> World:
    lift = lift or TRUE_LIFT
    rng = np.random.default_rng(seed)
    high = rng.random(n_users) < HIGH_INTENT_SHARE
    lengths = rng.geometric(p=0.4, size=n_users).clip(max=10)
    lengths = np.where(high, lengths + 1, lengths)
    probs_cache: dict[tuple, np.ndarray] = {}
    journeys, counts = [], np.zeros((n_users, len(CHANNELS)))
    for u in range(n_users):
        n = int(lengths[u])
        path = []
        for t in range(n):
            pos = 0.0 if n == 1 else t / (n - 1)
            if n == 1:
                pos = 1.0  # a single touch is the one right before the decision
            key = (round(pos, 2), bool(high[u]))
            if key not in probs_cache:
                probs_cache[key] = _channel_probs(pos, high[u])
            ci = rng.choice(len(CHANNELS), p=probs_cache[key])
            path.append(CHANNELS[ci])
            counts[u, ci] += 1
        journeys.append(path)
    p = conversion_probability(counts, high, lift)
    converted = (rng.random(n_users) < p).astype(int)
    return World(journeys, converted, high, counts, dict(lift))


def true_incremental(world: World) -> tuple[dict[str, float], dict[str, float]]:
    """Conversions lost if each channel were switched off, scaled to sum to total conversions.

    Removal effects of separate channels overlap slightly (diminishing returns),
    so they are normalised to the observed total to compare like with like
    against attribution models. Returns (normalised, raw removal effects).
    """
    full = conversion_probability(world.touch_counts, world.high_intent, world.lift)
    raw = {}
    for c in CHANNELS:
        without = conversion_probability(world.touch_counts, world.high_intent, world.lift, {c: 0.0})
        raw[c] = float((full - without).sum())
    total = float(world.converted.sum())
    marketing_share = sum(raw.values())
    return {c: v / marketing_share * total for c, v in raw.items()}, raw


def expected_conversions(world: World, budget: dict[str, float]) -> float:
    """Expected conversions if paid channels got this budget instead (touches scale with spend)."""
    spend = world.spend
    scale = {c: (budget[c] / spend[c]) ** SATURATION for c in PAID}
    return float(conversion_probability(world.touch_counts, world.high_intent, world.lift, scale).sum())


def reallocate(world: World, credits: dict[str, float]) -> dict[str, float]:
    """Split the same total paid budget in proportion to each paid channel's credited
    conversions per pound (more budget to channels that look efficient), keeping every
    channel between MIN_SCALE and MAX_SCALE of today's spend so no plan is reckless."""
    spend = world.spend
    total = sum(spend[c] for c in PAID)
    mean_eff = sum(credits.get(c, 0.0) for c in PAID) / total
    target = {c: float(np.clip(credits.get(c, 0.0) / spend[c] / mean_eff, MIN_SCALE, MAX_SCALE))
              for c in PAID}
    # Rescale so the plan spends exactly today's total, re-clipping until stable.
    for _ in range(50):
        k = total / sum(spend[c] * target[c] for c in PAID)
        new = {c: float(np.clip(target[c] * k, MIN_SCALE, MAX_SCALE)) for c in PAID}
        if all(abs(new[c] - target[c]) < 1e-12 for c in PAID):
            break
        target = new
    return {c: spend[c] * target[c] for c in PAID}
