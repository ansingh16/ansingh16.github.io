---
title: 'Six Wind Turbines, Five Years, and the Anemometer That Moved'
date: 2026-12-07
permalink: /posts/2026/12/wind-turbine-health/
og_image: og/og-wind-turbine-health.png
tags:
  - energy
  - condition-monitoring
  - bayesian
  - numpyro
  - lightgbm
  - time-series
  - duckdb
---

By 2024, turbine 4 at Kelmarsh wind farm was producing 5% more power at a given wind speed than it had in 2018. Turbines do not get better with age, so something else had changed. It was the anemometer on top of the nacelle. Once I predicted turbine 4's output from the wind measured by its five neighbours instead, the gain shrank to within ±1%.

That finding ended up shaping the whole project. I set out to build condition monitoring and a Bayesian power curve for six turbines, and spent a good part of the time learning which of the turbines' own measurements could be trusted. The code is on [GitHub](https://github.com/ansingh16/wind-turbine-health).

## The data

Cubico Sustainable Investments has released [ten-minute SCADA data and event logs](https://zenodo.org/records/16807551) for Kelmarsh, a six-turbine farm in Northamptonshire, under CC-BY-4.0. The turbines are Senvion MM92s rated at 2,050 kW, and the data runs from 2016 to 2024: power, wind speed and direction, pitch, rotor speed, component temperatures, and a log of every stop, warning and curtailment.

Two problems showed up before any modelling:

- **The 2023 and 2024 exports pad every timestamp with dozens of empty rows**, about 13 million rows a year. Reading one whole ran out of memory on a 15 GB machine, so the files are read in chunks and empty rows are dropped.
- **A 323.7 °C value appears on several temperature sensors.** A gearbox does not run at that temperature and survive. No gear oil reading falls between 70 and 90 °C, so anything above 150 °C is a logger fault and is set to missing. That removed 6,526 readings.

The third problem was subtler. Power curves are fitted to normal operation, so curtailed periods have to come out, and the obvious flag is the power setpoint: if it is below rated power, the turbine is being held back. A first rule built on that removed 27% of rows. Below rated wind, though, the setpoint simply tracks the wind that is available. The fix counts a row as curtailed only when power actually reaches a reduced setpoint, and curtailment falls to 0.6% of rows.

## Keeping every signal

Each yearly export has around 300 signals per turbine, and the pipeline above kept 32 of them. Going back for any other one meant reading 41.5 GB of CSV again. So I later added a small data lake with DuckDB. Every row and every signal goes into Parquet files partitioned by turbine and year: 2.4 GB in all, rebuilt from the zips in about 4 minutes on a laptop. The cleaned tables are then rebuilt from those files in SQL.

The SQL version has to agree with the pandas one, so I compared them value by value. The 2.8 million rows match exactly. Of 81 million values, 0.02% differ by one step of float32 precision, and in the case I traced back to the export, DuckDB's value was the correctly rounded one.

The first use was a question the original pipeline could not answer: do the three blades pitch together? Only blade A's angle had been kept. With all three, the 99th percentile of the gap between blades is 0.03 to 0.06 degrees from 2017 to 2022 on every turbine. Turbine 5 rises to 0.12 degrees by 2024. That is worth checking against the event logs, though a tenth of a degree is not a fault on its own.

## Monitoring: normal behaviour, relative to the fleet

The monitoring half follows the standard approach in wind: train a model on healthy data to predict what each signal should be, and watch the residuals. I fitted one LightGBM model per turbine for six component temperatures and for power, trained on 2018 and 2019. The gear oil model is out by 1.21 °C on average (out of fold, with whole months held out at a time), against 2.81 °C for a linear model.

Two choices mattered more than the model:

- **Nacelle temperature stays out of the inputs.** It looks like a useful input, but the components heat the nacelle air, so a fault warms the nacelle too and the model explains it away.
- **Each residual is taken relative to the fleet.** From August 2020 to February 2021 the rotor bearings on all six turbines ran about 3 °C warm: something common to the site, not a fault on six machines at once. Subtracting the fleet median each day cut the average yearly offset from 3.0 to 0.6 °C and the rotor bearing alerts from 60 to 27.

Alerts come from EWMA control charts on the daily residuals. Then the question that matters: do they come before real failures?

## Scoring alerts against chance

The event logs hold only six component-stop episodes in five years, so any score here has wide uncertainty. The first result still looked excellent: all 237 alerts together caught 6 of 6 stops.

I then moved the same alerts to random times, hundreds of times over, and on average those caught 75% of stops too. With that many alerts spread over five years, catching most stops is easy. Every score in the project is now reported next to its chance level:

| Alerts | Stops caught | By chance | Followed by a stop | By chance |
|---|---|---|---|---|
| Temperature above normal (109) | 4 of 6 | 56% | 9% | 5% (p = 0.03) |
| All alerts (237) | 6 of 6 | 75% | 7% | 5% |

Hot-temperature alerts are followed by a component stop about twice as often as chance would give. Their recall cannot be told apart from luck with six events. That is a modest result, and I would rather report it than the 6 of 6.

## A Bayesian power curve

The second half fits one power curve for the fleet in NumPyro, with each turbine allowed to differ from it. Hierarchical models suit this: six turbines of the same type should share most of their curve, and partial pooling lets the data decide how much they differ.

I compared three models on 1,500 rows per turbine from 2018-19, checked on another 1,500:

| Model | LOO elpd | Holdout MAE | Largest bin bias | 90% coverage |
|---|---|---|---|---|
| Logistic, per-turbine midpoint and slope | 18,995 | 50.0 kW | 60 kW | 0.91 |
| Richards, Student-t noise | 19,050 | 50.0 kW | 65 kW | 0.91 |
| Monotone spline, zero-sum turbine shifts | 21,290 | 42.7 kW | 7 kW | 0.90 |

The S-curves look calibrated overall and are wrong in a systematic way: too high at 7 to 9 m/s, and 60 kW too low at 10 to 11 m/s, where only 60% of rows fall inside their 90% intervals. A real power curve has a sharper knee than the logistic family allows. Overall coverage hid that; coverage by wind speed bin showed it.

The spline has knots every 0.5 m/s. Its rise between knots is a softmax of a smooth random walk, so the curve can only go up, ends at rated power, and does not wiggle. Each turbine sees the fleet curve shifted along the wind axis, and the shifts sum to zero, so a shift reads as "this turbine against the fleet". Without that constraint, a shift common to all turbines can be traded for a move of the whole curve, and it is never identified.

The first full run took 34 minutes and failed: R-hat 1.53 and an effective sample size of 7. NumPyro's default start had put one chain's turbine shift so far out that its wind speeds left the knot range, where the curve is flat and the gradient is zero, and the chain never came back. Starting every chain at the prior median fixed it: R-hat at most 1.004, at least 895 effective draws, under five minutes.

## Testing it on years it never saw

The model above was fitted to 2018-19. I applied the saved posterior, unchanged, to 2020-24 and compared it with the industry standard, the IEC 61400-12-1 method of bins: mean power in 0.5 m/s bins per turbine, joined by straight lines.

| 2020 | Training rows | MAE | 90% coverage | Energy error |
|---|---|---|---|---|
| Bayesian spline | 9,000 | 44.3 kW | 0.90 | -0.6% |
| Binned curve, all 2018-19 rows | 586,000 | 44.8 kW | 0.93 | -0.2% |
| Binned curve, same 9,000 rows | 9,000 | 45.6 kW | 0.91 | -0.4% |

The spline matches a binned curve built from 65 times more data and has the lowest MAE in every year to 2024. The binned curve from all rows is closer on total energy in 2020-22, so it is not a clean win. Built from the same 9,000 rows, the binned curve runs up to 23 kW low above 11 m/s, where each bin and turbine holds a few dozen rows or fewer, and its intervals cover only 70% to 81% of rows there. Pooling across bins and turbines is what the Bayesian model buys.

## Back to the anemometers

With a working model, I refitted it to 2018-2024 with a shift for every turbine and year, twice: once against each turbine's own anemometer, and once against the median wind of its running neighbours.

- **Against the neighbours' wind, no turbine moved more than 1.6%** from its 2018-19 level in any year. Two of 30 turbine-year intervals exclude zero, about what chance gives with 90% intervals. No turbine is wearing out.
- **Against their own anemometers, changes reach 4.3%, and they follow the anemometers.** The gap between the two estimates correlates at -0.89 with how far each anemometer moved against its neighbours. Turbines 2 and 4 both changed in 2022.

Turbine 6 had one more surprise. An earlier model, which also used each turbine's wind direction to account for wakes, had it producing 6 to 7% more than expected in 2023-24, while the Bayesian fit saw nothing. Comparing each turbine's direction with the circular mean of the other five showed turbine 6 reading about 50 degrees off from 15 June 2023 to 5 July 2024, then snapping back overnight. A real 50 degree yaw error would cost most of the power, so it was the direction signal, not the rotor. With the other turbines' direction as input, the gain fell to 1.8% and 2.7%, the same level as 2020-22.

## What I would take from it

The SCADA data does not record when a sensor or component is replaced, and that is the main limit on everything above. An anemometer change looks exactly like a turbine getting better or worse, unless you have something independent to compare with. On a wind farm the neighbours are that comparison, and they were worth more than any modelling choice I made.

The other habit is to check calibration where it can fail, not on average. The S-curves had 91% coverage overall and 60% at 10 to 11 m/s. The alerts caught every stop, and random alerts caught most of them too.

There are clear next steps. The power curve's Student-t noise is symmetric, so it cannot follow the skew at low wind or the cap at rated power; a skewed or censored likelihood should fit better. And this is one farm with one turbine model. Cubico has released Penmanshiel in the same format, which is the obvious next test.
