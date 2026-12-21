"""
Compare six attribution models against the known truth in two simulated worlds,
then check what happens to conversions when budget follows each model.

Run:  python src/run.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import attribution as attr
import simulate as sim

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE = "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("over_under", [BLUE, "#f2f2f2", ORANGE])
TRUTH = "True incremental"


def evaluate(name: str, lift: dict[str, float], seed: int = 42) -> dict:
    world = sim.simulate(lift=lift, seed=seed)
    truth, raw = sim.true_incremental(world)
    total = float(world.converted.sum())
    credits = {TRUTH: truth}
    for model, fn in attr.MODELS.items():
        credits[model] = fn(world.journeys, world.converted)

    shares = pd.DataFrame({
        m: {c: credits[m].get(c, 0.0) / total * 100 for c in sim.CHANNELS} for m in credits
    })
    # Share of credit given to the wrong channels: half the total absolute gap.
    error = {m: (shares[m] - shares[TRUTH]).abs().sum() / 2 for m in attr.MODELS}

    spend = world.spend
    current = sim.expected_conversions(world, {c: spend[c] for c in sim.PAID})
    plans, gains = {}, {}
    for m in credits:
        plan = sim.reallocate(world, credits[m])
        plans[m] = plan
        gains[m] = sim.expected_conversions(world, plan) - current

    cpa = pd.DataFrame({
        m: {c: spend[c] / credits[m][c] for c in sim.PAID if credits[m].get(c, 0) > 0}
        for m in credits
    })
    return dict(name=name, world=world, total=total, shares=shares, error=error,
                spend=spend, current=current, plans=plans, gains=gains, cpa=cpa)


# ------------------------------------------------------------------ charts

def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def chart_credit_heatmaps(results: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(14.5, 4.6), dpi=150,
                             gridspec_kw={"wspace": 0.32})
    for ax, r in zip(axes, results):
        s = r["shares"]
        diff = s.sub(s[TRUTH], axis=0)
        im = ax.imshow(diff.values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -25, 25), aspect="auto")
        for i in range(s.shape[0]):
            for j in range(s.shape[1]):
                ax.text(j, i, f"{s.values[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                        color=INK, weight="bold" if j == 0 else "normal")
        ax.set_xticks(range(s.shape[1]), [c.replace(" ", "\n", 1) for c in s.columns],
                      fontsize=8.5, color=INK)
        ax.set_yticks(range(s.shape[0]), s.index, color=INK)
        ax.axvline(0.5, color="white", lw=4)
        ax.set_title(f"World: {r['name'].lower()}", loc="left", color=INK, fontsize=11)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("Percentage points vs truth\n(orange = over-credited, blue = under)", color=MUTED)
    cbar.outline.set_visible(False)
    fig.suptitle("Share of conversion credit each model gives each channel (simulated data, 100,000 journeys per world)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def chart_budget_outcome(results: list[dict], path: Path) -> None:
    models = [TRUTH, *attr.MODELS]
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    y = np.arange(len(models))
    h = 0.36
    for k, (r, color) in enumerate(zip(results, (BLUE, ORANGE))):
        vals = [r["gains"][m] / r["current"] * 100 for m in models]
        pos = y + (k - 0.5) * (h + 0.04)
        ax.barh(pos, vals, height=h, color=color, label=f"World: {r['name'].lower()}")
        for p, v in zip(pos, vals):
            ax.text(v + (0.15 if v >= 0 else -0.15), p, f"{v:+.1f}%", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, ["Truth (best possible)" if m == TRUTH else m for m in models], color=INK)
    ax.invert_yaxis()
    lo = min(min(r["gains"][m] / r["current"] * 100 for m in models) for r in results)
    hi = max(max(r["gains"][m] / r["current"] * 100 for m in models) for r in results)
    ax.set_xlim(min(lo - 1.5, -2), hi + 1.5)
    ax.set_xlabel("Change in conversions after moving the budget the way each model says", color=MUTED)
    ax.set_title("Follow the model's advice: what happens to conversions?\nSame total paid budget, simulated data",
                 loc="left", color=INK, fontsize=11)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _gbp(v: float) -> str:
    return f"£{v:.2f}" if v < 10 else f"£{v:.0f}"


def chart_cpa(r: dict, path: Path) -> None:
    cpa = r["cpa"][[TRUTH, "Last touch"]].sort_values(TRUTH)
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    y = np.arange(len(cpa))
    for i, (t, lt) in enumerate(zip(cpa[TRUTH], cpa["Last touch"])):
        ax.plot([t, lt], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter(cpa["Last touch"], y, s=70, color=ORANGE, zorder=3, label="What last-touch reports",
               edgecolor="white", linewidth=2)
    ax.scatter(cpa[TRUTH], y, s=70, color=BLUE, zorder=3, label="True cost per extra conversion",
               edgecolor="white", linewidth=2)
    for i, (t, lt) in enumerate(zip(cpa[TRUTH], cpa["Last touch"])):
        left, right = sorted([(t, "t"), (lt, "l")])
        ax.text(left[0] / 1.12, i, _gbp(left[0]), va="center", ha="right", fontsize=8.5, color=INK)
        ax.text(right[0] * 1.12, i, _gbp(right[0]), va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 600)
    ax.set_xticks([1, 10, 100], ["£1", "£10", "£100"])
    ax.minorticks_off()
    ax.set_yticks(y, cpa.index, color=INK)
    ax.set_xlabel("Cost per conversion (log scale)", color=MUTED)
    ax.set_title(f"Cost per conversion: what last-touch reports vs the truth\n"
                 f"World: {r['name'].lower()}, simulated data", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    results = [evaluate(name, lift) for name, lift in sim.SCENARIOS.items()]

    rows = []
    for r in results:
        for m in r["shares"].columns:
            for c in sim.CHANNELS:
                rows.append({"world": r["name"], "model": m, "channel": c,
                             "credit_share_pct": round(r["shares"].loc[c, m], 2)})
    pd.DataFrame(rows).to_csv(OUT / "credit_shares.csv", index=False)

    summary = pd.DataFrame([
        {"world": r["name"], "model": m,
         "credit_misallocated_pct": round(r["error"].get(m, 0.0), 1),
         "budget_plan_change_in_conversions_pct": round(r["gains"][m] / r["current"] * 100, 2)}
        for r in results for m in [TRUTH, *attr.MODELS]
    ])
    summary.to_csv(OUT / "model_scorecard.csv", index=False)

    plan_rows = []
    for r in results:
        for m, plan in r["plans"].items():
            for c in sim.PAID:
                plan_rows.append({"world": r["name"], "model": m, "channel": c,
                                  "current_spend": round(r["spend"][c]),
                                  "planned_spend": round(plan[c])})
    pd.DataFrame(plan_rows).to_csv(OUT / "budget_plans.csv", index=False)

    w = results[0]["world"]
    pd.DataFrame({
        "user_id": range(2000),
        "journey": [" > ".join(p) for p in w.journeys[:2000]],
        "converted": w.converted[:2000],
    }).to_csv(OUT / "journeys_sample.csv", index=False)

    chart_credit_heatmaps(results, OUT / "credit_vs_truth.png")
    chart_budget_outcome(results, OUT / "budget_outcome.png")
    chart_cpa(results[0], OUT / "cpa_last_touch_vs_truth.png")

    for r in results:
        print(f"\n=== {r['name']}: {int(r['total']):,} conversions from 100,000 journeys")
        print(r["shares"].round(1).to_string())
        print("Credit misallocated (%):", {m: round(v, 1) for m, v in r["error"].items()})
        print("Budget plan change (%):", {m: round(v / r['current'] * 100, 2) for m, v in r["gains"].items()})
        print("CPA (GBP):\n", r["cpa"].round(1).to_string())
    print(f"\nWrote outputs to {OUT}")


if __name__ == "__main__":
    main()
