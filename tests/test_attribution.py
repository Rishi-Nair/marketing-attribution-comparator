import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import attribution as attr  # noqa: E402
import simulate as sim  # noqa: E402

JOURNEYS = [["A", "B", "C"], ["A", "C"], ["B"], ["C", "A"], ["B", "C"]]
CONVERTED = [1, 1, 0, 1, 0]


@pytest.mark.parametrize("model", list(attr.MODELS))
def test_credits_sum_to_conversions(model):
    credit = attr.MODELS[model](JOURNEYS, CONVERTED)
    assert sum(credit.values()) == pytest.approx(sum(CONVERTED))
    assert all(v >= 0 for v in credit.values())


def test_last_and_first_touch():
    def nonzero(d):
        return {k: v for k, v in d.items() if v}
    assert nonzero(attr.last_touch(JOURNEYS, CONVERTED)) == {"C": 2.0, "A": 1.0}
    assert nonzero(attr.first_touch(JOURNEYS, CONVERTED)) == {"A": 2.0, "C": 1.0}


def test_linear():
    credit = attr.linear(JOURNEYS, CONVERTED)
    assert credit["A"] == pytest.approx(1 / 3 + 1 / 2 + 1 / 2)
    assert credit["B"] == pytest.approx(1 / 3)
    assert credit["C"] == pytest.approx(1 / 3 + 1 / 2 + 1 / 2)


def test_position_based_weights():
    credit = attr.position_based([["A", "B", "C", "D"]], [1])
    assert credit == pytest.approx({"A": 0.4, "B": 0.1, "C": 0.1, "D": 0.4})


def test_time_decay_favours_recent_touches():
    credit = attr.time_decay([["A", "B", "C"]], [1])
    assert credit["C"] == pytest.approx(4 / 7)
    assert credit["B"] == pytest.approx(2 / 7)
    assert credit["A"] == pytest.approx(1 / 7)


def test_markov_matches_hand_calculation():
    # start -> A always.
    journeys = [["A"], ["A", "B"], ["A", "B"], ["A"]]
    converted = [1, 1, 0, 0]
    # A: 4 visits -> conv 1, B 2, null 1 => 1/4, 1/2, 1/4. B: conv 1/2, null 1/2.
    # P = 1/4 + 1/2 * 1/2 = 1/2. Without A: 0 (effect 1). Without B: 1/4 (effect 1/2).
    credit = attr.markov(journeys, converted)
    assert credit["A"] == pytest.approx(2 * 1 / 1.5)
    assert credit["B"] == pytest.approx(2 * 0.5 / 1.5)


def test_markov_ignores_channel_that_never_helps():
    journeys = [["A"], ["A", "X"], ["X"], ["X"]]
    converted = [1, 1, 0, 0]
    credit = attr.markov(journeys, converted)
    assert credit["A"] > credit["X"]


# ------------------------------------------------------------------ simulation

@pytest.fixture(scope="module")
def world():
    return sim.simulate(n_users=20_000, seed=7)


def test_simulation_is_reproducible():
    a = sim.simulate(n_users=500, seed=1)
    b = sim.simulate(n_users=500, seed=1)
    assert a.journeys == b.journeys
    assert (a.converted == b.converted).all()


def test_zero_lift_channel_gets_no_true_credit(world):
    lift = dict(sim.TRUE_LIFT, Direct=0.0)
    w = sim.World(world.journeys, world.converted, world.high_intent, world.touch_counts, lift)
    _, raw = sim.true_incremental(w)
    assert raw["Direct"] == pytest.approx(0.0)
    assert raw["Paid Social"] > 0


def test_truth_sums_to_conversions(world):
    truth, _ = sim.true_incremental(world)
    assert sum(truth.values()) == pytest.approx(world.converted.sum())


def test_last_touch_over_credits_direct(world):
    """The core finding: last touch hands Direct far more credit than it earns."""
    truth, _ = sim.true_incremental(world)
    last = attr.last_touch(world.journeys, world.converted)
    assert last["Direct"] > 4 * truth["Direct"]


def test_reallocation_keeps_total_budget_and_bounds(world):
    truth, _ = sim.true_incremental(world)
    plan = sim.reallocate(world, truth)
    spend = world.spend
    assert sum(plan.values()) == pytest.approx(sum(spend[c] for c in sim.PAID))
    for c in sim.PAID:
        assert sim.MIN_SCALE - 1e-9 <= plan[c] / spend[c] <= sim.MAX_SCALE + 1e-9


def test_current_budget_reproduces_expected_conversions(world):
    current = sim.expected_conversions(world, {c: world.spend[c] for c in sim.PAID})
    p = sim.conversion_probability(world.touch_counts, world.high_intent, world.lift)
    assert current == pytest.approx(p.sum())
    # and the observed conversions are close to the expectation
    assert abs(world.converted.sum() - current) < 4 * np.sqrt(current)


def test_truth_based_plan_beats_current(world):
    truth, _ = sim.true_incremental(world)
    current = sim.expected_conversions(world, {c: world.spend[c] for c in sim.PAID})
    assert sim.expected_conversions(world, sim.reallocate(world, truth)) > current
