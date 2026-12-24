# Experiments

Try a forecasting method here before it goes anywhere near the published forecast. Every method is replayed at the same past dates as the published one, using only prices known at each date.

```powershell
pip install -r requirements.txt -r experiments/requirements.txt
python -m experiments.run                       # every method, about 30 s
python -m experiments.run --only fading_trend   # just one
```
It needs the processed dataset (`housing-forecast ingest`). Scores go to `outputs/experiments/scores_<YYYY-MM>.csv` (git-ignored). Published files and models are never touched.

## Add a method
1. Create `methods/<name>.py` with `build(config)`, which returns `forecast(log_prices, horizon)`. Input is months x series of log prices; output is horizon x series.
2. List it in `METHODS` in `methods/__init__.py`. Set `pooled=True` if it learns from all series at once.
3. Put new packages in `experiments/requirements.txt`, pinned.
4. Run it and record the result below, **including failures**. The more versions are tried, the more likely the best one is just lucky.

Each method is also scored as a 50/50 average with the published one. Methods only see prices for now; using mortgage rates or unemployment needs the replay to pass those too.

## From experiment to published
1. **Experiment:** lower error than the published method over all dates, and little or no worse in the recent period, for both states and the US.
2. **Shadow:** forecast every month without publishing, and score it as real prices arrive. Essential for pretrained models, which may have seen the test period.
3. **Publish:** move the method into `src/housing_forecast/` with tests and add it to the candidates in `statistical.py`. That picks between methods on the newest 36 dates only, so a method that mainly helps in a boom also needs that rule changed. Nothing here is promoted automatically, and `src/` must never import from this folder.

## Results
Average % error for states 1-12 months ahead (US in brackets). Data through 2026-11, using today's revised prices. Boom = forecasts made 2020-12 to 2022-12 (25 dates), slowdown = 2023-01 to 2023-10 (10), recent = 2023-11 to 2026-10 (36).

| Method | All | Boom | Slowdown | Recent | Verdict |
|---|---|---|---|---|---|
| **Published** (level + season) | 3.97 (2.50) | 6.86 (5.15) | 2.77 (0.63) | 1.99 (0.95) | The one to beat |
| Fading trend, averaged with published | 3.61 (2.29) | 5.92 (4.46) | 2.78 (0.89) | 1.99 (0.97) | **Best candidate for shadow** |
| Fading trend | 3.65 (2.29) | 5.57 (4.18) | 3.53 (1.45) | 2.11 (1.01) | Better in the boom, worse since |
| LightGBM, averaged with published | 3.57 (2.84) | 5.34 (4.09) | 3.06 (2.64) | 2.28 (1.87) | US forecast too weak |
| LightGBM | 4.18 (3.88) | 4.94 (4.30) | 5.23 (5.49) | 3.22 (3.00) | Rejected: slow to notice the boom ended |

There is only one boom in the data, and neighbouring dates overlap, so treat differences as hints.

**Also tried** (2026-12, before this folder existed): fades of 0.8 and 1.0, ridge regression, and scikit-learn boosted trees. The 0.9 fade was picked after seeing those results. The TFT is scored by `housing-forecast backtest` instead: 3.8% against 1.8% for the published method over four dates, so it is not in this table.
