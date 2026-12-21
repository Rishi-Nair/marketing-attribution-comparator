# Marketing Attribution Model Comparator

**Business question:** a customer sees a display ad, then an Instagram ad, searches the brand, clicks an email and buys. Which channel gets the credit, and does the answer change where the budget goes?

**Answer in one line:** yes, a lot. In a simulated world where the true value of every channel is known, **last-touch attribution gave 39% of the credit to the wrong channels** and following it *lost* conversions. The "smarter" models did better, but which one did best flipped when the world changed, and **every model over-credited Direct and Affiliate**, the channels that mostly catch people who were going to buy anyway.

![Share of credit each model gives each channel, against the truth](outputs/credit_vs_truth.png)

*Bold first column = the truth. Orange = the model over-credits that channel, blue = it under-credits it.*

## Why simulate?

Real attribution data never tells you the right answer, so you can't tell which model is right by looking at it. Here I built a world of 100,000 customer journeys across 7 channels where I *know* how much each channel truly adds, then checked which attribution model gets closest. The world has the two features that fool attribution in real life:

- **Funnel order.** Display and social ads appear early in journeys; search, email, affiliate and direct visits appear late, right before purchase.
- **Existing intent.** 30% of customers already intend to buy. They convert far more often anyway, and their journeys are full of brand search, direct visits, email clicks and coupon (affiliate) sites. So those channels sit next to conversions without causing many of them.

I ran two versions: one where **awareness matters** (social and display genuinely drive sales) and one where **search does the heavy lifting**. Each channel's true value is the number of conversions that would disappear if it were switched off, computed exactly from the simulation.

## Key findings

**1. Last touch is badly wrong, and the error has a direction.** In the awareness world it gives Direct 24% of the credit for a true 2%, and Paid Social 5% for a true 28%. It reports affiliate as the cheapest paid channel at £18 per conversion; the true cost per *extra* conversion is £111.

![Cost per conversion: last touch vs truth](outputs/cpa_last_touch_vs_truth.png)

**2. Wrong credit means wrong budget.** I moved the same total paid budget towards each model's "most efficient" channels (each channel kept between 50% and 150% of today's spend):

| Model | Credit given to wrong channels (awareness world) | Conversions after following its budget advice (awareness world) | Credit given to wrong channels (search world) | Conversions after following its advice (search world) |
|---|---:|---:|---:|---:|
| **Truth (best possible)** | 0% | **+6.7%** | 0% | **+6.4%** |
| Last touch | 39% | **−1.4%** | 32% | +3.5% |
| First touch | 19% | +6.1% | 41% | +1.5% |
| Linear | 23% | +6.0% | 32% | +2.6% |
| Time decay | 30% | +3.2% | 28% | +3.3% |
| Position based (40/20/40) | 23% | +6.0% | 32% | +2.6% |
| Markov chain (data-driven) | 26% | +5.5% | 37% | +0.9% |

![Change in conversions when budget follows each model](outputs/budget_outcome.png)

**3. No model wins everywhere.** First touch and the multi-touch models look great when awareness matters and poor when search does the work. The data-driven Markov model is not immune: it learns from the same journeys, so it also mistakes "appears before purchase" for "causes purchase".

**4. Every model over-credits Direct and Affiliate** (up to 10 times their true share) because none can separate "this channel convinced them" from "they were going to buy anyway".

## What I'd tell a marketing team

1. **Don't move budget on last-click reports alone.** It systematically rewards channels that sit at the end of the journey (brand search, direct, affiliate coupons) and starves the ones that create demand.
2. **Use a multi-touch model as a sense-check, not as the truth.** Look at where models *disagree*: that's where the budget question is genuinely open.
3. **Settle the disagreements with experiments.** Geo or audience holdout tests measure what a channel really adds, which is the "truth" column that attribution can't see. Run them on the biggest channels the models disagree about (see my [A/B test toolkit](https://github.com/Rishi-Nair/ab-test-toolkit) for sizing a test).
4. **Question affiliate and brand-search spend first.** They look cheapest in last-click reports and are the most likely to be paying for sales that would have happened anyway.

## The models

| Model | How it splits credit for a conversion |
|---|---|
| Last touch | 100% to the final touch |
| First touch | 100% to the first touch |
| Linear | Equal share to every touch |
| Time decay | Each step back from the purchase gets half the weight of the one after it |
| Position based | 40% first, 40% last, 20% spread over the middle |
| Markov chain | Learns how customers move between channels, then measures how much the conversion rate drops if a channel is removed (removal effect) |

All six are in [`src/attribution.py`](src/attribution.py) and take a plain list of journeys, so they work on real data exported from an analytics tool. The simulated world is in [`src/simulate.py`](src/simulate.py); every assumption (channel lifts, costs, funnel position, intent) is a named constant at the top of the file.

## Run it yourself

```bash
pip install -r requirements.txt
python src/run.py
```

Runs in a few seconds and writes to `outputs/`:

- `credit_shares.csv`: every model's credit share by channel, in both worlds
- `model_scorecard.csv`: credit misallocated and budget outcome per model
- `budget_plans.csv`: current and recommended spend per channel for every model
- `journeys_sample.csv`: 2,000 example journeys, to see what the data looks like
- the three charts above

## Tests

```bash
pytest
```

19 tests check that every model's credit adds up to total conversions, each rule-based model against hand-worked examples, the Markov removal effect against a hand calculation, that the simulation is reproducible, that a channel with zero true lift gets zero true credit, that budget plans keep the same total and stay within limits, and the headline result that last touch over-credits Direct.

## Limits

- The data is simulated, so the exact percentages describe this world, not any real brand. The *direction* of the errors (closers over-credited, openers under-credited) is the well-documented pattern from real marketing data.
- Channels here don't affect *which other channels* a customer sees next. In reality an ad can cause a later brand search, which makes last touch look even worse.

## Tools

Python, NumPy, pandas, matplotlib, pytest.
