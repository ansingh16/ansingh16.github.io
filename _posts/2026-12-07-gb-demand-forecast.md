---
title: 'Forecasting GB Electricity Demand Against the Grid Operator, and Losing Honestly'
date: 2026-12-07
permalink: /posts/2026/12/gb-demand-forecast/
og_image: og/og-gb-demand-forecast.png
tags:
  - energy
  - forecasting
  - probabilistic-forecasting
  - lightgbm
  - airflow
  - mlops
---

Every day the National Energy System Operator (NESO) publishes a forecast of Great Britain's electricity demand for the next day, half-hour by half-hour. I built a forecast to compare with it, using only public data, and tested it once on 30 months it had never seen. NESO won every one of those months.

That was the expected result, and the point of the project was not to beat NESO. It was to build a forecast that never sees anything it could not have known at the moment it was made, attaches intervals that mean what they say, and keeps running as a daily service. The code is on [GitHub](https://github.com/ansingh16/gb-demand-forecast).

## The rule: only what was public at 08:30 UTC the day before

Each forecast is made at 08:30 UTC for the next day. At that moment the following is known:

- live national demand from Elexon up to 08:00 UTC;
- the calendar, including bank holidays;
- NESO's solar capacity, published with a four-week delay;
- weather forecasts from Open-Meteo's archive.

Everything else is off limits, in training as well as testing. Most of the interesting work in the project came from enforcing that rule.

**The planned weather source leaked.** My first plan used Open-Meteo's `_previous_day1` forecasts, made 24 hours before the hour they predict. Checking the API definition against the 08:30 cut-off showed that, for most target hours, those come from model runs that start *after* my forecast is made. A day-ahead model trained on them would have looked better than it could ever be in use. The fix was `_previous_day2`, made 48 hours before, which is always available in time.

**Actual weather would also have leaked.** Archived forecasts only go back to 2024, so the model learns from ERA5 reanalysis (the weather that happened) and is tested only on archived day-ahead forecasts. Forecast weather costs the final model 6% in MAE. That cost is part of the result, not something to hide.

**NESO's timestamps are not what they say.** The `Datetime` column in NESO's benchmark file ends in `Z`, which means UTC, but it is local clock time at the end of each period. Spring clock-change days jump from 00:30 to 02:00 and autumn ones repeat 01:00. I never join on that column. UTC is built from local midnight plus the settlement period, and a test checks all 2,047 days, including the 46 and 50 period days.

## The model, and why it predicts a difference

The model is LightGBM with 17 features. It does not predict demand directly. Demand in Britain has fallen by about 4 GW since 2018, and trees cannot predict outside the range they were trained on, so a direct model scored worse than expected. Predicting demand minus the latest 24 hours of live demand fixed that: validation MAE fell from 851 to 786 MW.

Every choice was made on 24 rolling monthly folds from June 2022 to May 2024. Exploration stopped at 31 May 2024, and the test window, June 2024 to November 2026, was run once at the end.

## Intervals that hold their coverage

NESO publishes a point forecast only. Mine comes with 50%, 80% and 90% intervals, and getting those right took longer than the point forecast.

Quantile LightGBM models were the obvious start, and they were overconfident: on validation the 90% interval held the outcome only 74% of the time, and 71% of rows had their quantiles in the wrong order. I compared conformal calibration with a simpler idea, the point forecast plus quantiles of its own recent out-of-sample errors for each half-hour of the day, and chose by interval score on validation. The simpler one won. On the test window, each month is calibrated only on forecast-weather errors known before it starts.

## The result

Test window: 1 June 2024 to 9 November 2026, 42,818 half-hours.

| | NESO day-ahead | This model |
|---|---|---|
| MAE | 689 MW | 880 MW |
| MAPE | 2.8% | 3.6% |
| Months with the lower MAE | 30 of 30 | 0 of 30 |
| TRIAD periods (MAE) | 806 MW | 799 MW |
| Bank holidays (MAE) | 695 MW | 1,439 MW |
| 90% interval coverage | no interval published | 88.5% |

NESO is clearly more accurate, which is no surprise. It has live metering, its own solar and wind estimates and several weather providers. Two things in the table I am pleased with:

- **The intervals hold.** The 50%, 80% and 90% intervals cover 49%, 79% and 88.5% of outcomes on data the model never saw.
- **Validation told the truth.** Validation put the gap to NESO at 174 MW; the test found 191 MW. When a validation setup predicts the test result that closely, it was not flattering the model.

The weak spot is bank holidays and Christmas, where my error is twice NESO's. Most of the worst days in the test are holidays.

## Running it as a service

A forecast that only exists in a notebook is not much use, so the project runs as a daily service: a DVC pipeline, MLflow tracking, a FastAPI service in Docker, and three Airflow DAGs.

| DAG | What it does |
|---|---|
| `daily_forecast` | 08:35 UTC: forecasts the next day |
| `daily_score` | 02:00 UTC: scores yesterday's forecast and checks the last 30 days' coverage and error |
| `monthly_retrain` | refreshes the data, reruns the backtest, and promotes a new model only if it passes a gate |

The cut-off rule carries over. Every input is fixed at the forecast day's 08:30 UTC cut-off, so when the scheduler catches up after the laptop has been off, it makes the forecasts that would have been made on time. Replays of days the model was trained on are refused: a replay of 10 October was refused by a model trained to 19 October. A test changes every demand value published after the forecast time and checks that no feature moves, and it runs in CI on every push.

Running the whole monthly job on real data, rather than the unit tests, found four more faults. The data refresh died on an Open-Meteo timeout because only rate limits were retried. The DVC task failed because the PATH under WSL contains folders with spaces. The gate held out Christmas 2025 instead of the latest days, because a holiday column that is empty by design was treated as missing. And a test run dated before the DAG's start date "succeeded" in 0.07 seconds without running a task.

## Monitoring, and a drift check that cried wolf

The first drift check flagged almost every input in every month of the test window. Demand falls year on year and solar capacity grows, so of course they drift. I changed it to compare each month with the same calendar month in past years, and to report, but not alert on, inputs that follow known trends. Of 109 drift flags, 90 turned out to be trends.

The temperature flags held a further surprise. Rerunning the check on ERA5 instead of the forecasts showed that half the temperature drift came from the forecast feed differing from the ERA5 data the model was trained on, not from unusual weather. That is the training-on-reanalysis compromise showing up in production, which is where it should be caught.

## What I would take from it

Losing to NESO by 191 MW, when validation said 174, is a more useful result than a forecast that looks close to NESO because something leaked. Nearly every problem worth writing down here was a timing problem: a weather run that started after the forecast, a timestamp in the wrong time zone, a catch-up job that could have peeked at the answer. On a forecasting problem, the question I now ask first about every input is not "is it predictive?" but "when was it known?".

The next improvements are clear from the table: features for the days around each holiday, weather locations weighted by where the solar panels are, and training on archived forecasts once enough years of them exist.
