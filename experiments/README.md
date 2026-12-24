# Experiments

Try a forecasting method here before it goes anywhere near the published forecast. Every method is replayed at the same past dates as the published one, using only prices known at each date.

```powershell
pip install -r requirements.txt -r experiments/requirements.txt
python -m experiments.run                       # every method, about 4 minutes
python -m experiments.run --only fading_trend   # just one
```
It needs the processed dataset (`housing-forecast ingest`). Scores go to `outputs/experiments/scores_<YYYY-MM>.csv` (git-ignored). Published files and models are never touched.

## Add a method
1. Create `methods/<name>.py` with `build(config)`, which returns `forecast(log_prices, horizon)`. Input is months x series of log prices; output is horizon x series.
2. List it in `METHODS` in `methods/__init__.py`. Set `pooled=True` if it learns from all series at once.
3. Put new packages in `experiments/requirements.txt`, pinned.
4. Run it and record the result below, **including failures**. The more versions are tried, the more likely the best one is just lucky.

Each method is also scored as a 50/50 average with the published one. A pooled method can also use extra features: list the groups in `features=` and it gets them as a third argument, cut off at the forecast date.

## From experiment to published
1. **Experiment:** lower error than the published method over all dates, and little or no worse in the recent period, for both states and the US.
2. **Shadow:** forecast every month beside the published forecast, and score it as real prices arrive (see below). Essential for pretrained models, which may have seen the test period.
3. **Publish:** move the method into `src/housing_forecast/` with tests and add it to the candidates in `statistical.py`. That picks between methods on the newest 36 dates only, so a method that mainly helps in a boom also needs that rule changed. Nothing here is promoted automatically, and `src/` must never import from this folder.

## Shadow forecasts
Two methods run beside the published one every month: the fading trend, and LightGBM with all features. The dashboard shows them under *What do other methods say?* on the Overview page. The published forecast stays the main one.

```powershell
python -m experiments.shadow    # after `housing-forecast predict`; about a minute; writes to outputs/shadow/
```
The monthly job runs this for the methods in `SHADOWED` (`shadow.py`), each averaged with the published method, and commits the files to `published/shadow/`:
- `shadow_forecast_<YYYY-MM>.csv`: the shadow forecast beside the one really published that month.
- `shadow_backtest_<YYYY-MM>.csv`: average % error of every method at past dates, by market period.
- `shadow_methods_<YYYY-MM>.json`: the forecasts averaged into each shadow method, their weights and any machine-learning algorithm. The dashboard's *Machine learning (50% published + 50% LightGBM)* label comes from this.
- `shadow_scores.csv`: average % error of both on months that now have actual prices, overall and by months ahead.

The first scores appear one month after the first shadow forecast, but judging the 12-month forecasts takes at least a year. Shadowed methods must run with only `requirements-publish.txt` and `experiments/requirements.txt` installed. To add one, list it in `SHADOWED` and give it a plain name in `METHOD_NAMES` (`dashboard/charts.py`). If it is trained, set `algorithm=` in `METHODS`.

## Results
Average % error for states 1-12 months ahead (US in brackets). Data through 2026-11, using today's revised data. Boom = forecasts made 2020-12 to 2022-12 (25 dates), slowdown = 2023-01 to 2023-10 (10), recent = 2023-11 to 2026-10 (36). "Averaged" = 50/50 with the published method.

| Method | All | Boom | Slowdown | Recent | Verdict |
|---|---|---|---|---|---|
| **Published** (level + season) | 3.97 (2.50) | 6.86 (5.15) | 2.77 (0.63) | 1.99 (0.95) | The one to beat |
| Fading trend, averaged | 3.61 (2.29) | 5.92 (4.46) | 2.78 (0.89) | 1.99 (0.97) | **In shadow since 2026-11** |
| LightGBM + market + economy, averaged | 3.34 (2.51) | 5.23 (4.19) | 2.78 (1.81) | 1.97 (1.37) | **In shadow since 2026-11.** Best for states; US weaker than published |
| LightGBM + market, averaged | 3.35 (2.43) | 5.21 (3.92) | 2.78 (1.82) | 2.02 (1.41) | Close second |
| LightGBM + economy, averaged | 3.36 (2.58) | 5.23 (4.13) | 2.79 (1.98) | 2.01 (1.50) | Close third |
| LightGBM, averaged | 3.57 (2.84) | 5.34 (4.09) | 3.06 (2.64) | 2.28 (1.87) | Beaten by the versions with features |
| Fading trend | 3.65 (2.29) | 5.57 (4.18) | 3.53 (1.45) | 2.11 (1.01) | Better in the boom, worse since |
| LightGBM + market + economy | 3.59 (3.30) | 4.90 (4.71) | 4.09 (3.77) | 2.35 (1.98) | Needs the averaging |
| LightGBM + market | 3.59 (3.08) | 4.62 (4.00) | 4.16 (3.78) | 2.55 (2.10) | Needs the averaging |
| LightGBM + economy | 3.65 (3.43) | 5.04 (4.66) | 3.96 (4.07) | 2.40 (2.22) | Needs the averaging |
| LightGBM | 4.18 (3.88) | 4.94 (4.30) | 5.23 (5.49) | 3.22 (3.00) | Rejected: slow to notice the boom ended |

There is only one boom in the data, and neighbouring dates overlap, so treat differences as hints. The three feature versions are too close to rank.

**Features** are listed in `data.py`. *Market*: listings, days on market, price cuts, pending sales, home size and Realtor.com's demand and supply scores. *Economy*: mortgage rates, unemployment, inflation, building permits, population and migration. Unemployment, inflation and permits are used one month late, because some come out after the monthly forecast can run. LightGBM's settings were fixed up front, not tuned.

**Also tried** (2026-12, before this folder existed): fades of 0.8 and 1.0, ridge regression, and scikit-learn boosted trees. The 0.9 fade was picked after seeing those results. The TFT is scored by `housing-forecast backtest` instead: 3.8% against 1.8% for the published method over four dates, so it is not in this table.
