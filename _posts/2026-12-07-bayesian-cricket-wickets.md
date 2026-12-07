---
title: 'A Bayesian Model That Barely Wins: Hierarchical Wicket Rates in the IPL'
date: 2026-12-07
permalink: /posts/2026/12/bayesian-cricket-wickets/
og_image: og/og-bayesian-cricket-wickets.png
tags:
  - bayesian
  - pymc
  - hierarchical-models
  - probabilistic-modelling
  - sports-analytics
---

How likely is a batter to get out on the next ball? For established IPL players there is plenty of data. Most players, though, have faced or bowled only a few dozen balls, and a batter who has been out twice in 26 balls has a raw dismissal rate of 7.7% that means almost nothing.

That is the textbook case for a hierarchical Bayesian model, so I built one in PyMC and tested it, on seasons it had not seen, against a tuned logistic regression. The short answer: on point prediction the two are close to a tie. The Bayesian model wins by 0.10% in log loss, and what it really adds is something else. The code is on [GitHub](https://github.com/ansingh16/Cricket_BA).

## The question and the split

The data is every IPL match from 2008 to 2025 (1,169 matches) from [Cricsheet](https://cricsheet.org/). The target is whether the bowler takes the striker's wicket on a legal ball: bowled, caught, lbw, stumped or hit wicket. Run outs and super overs are left out. That gives 267,801 balls and 12,586 wickets, 4.7% of balls.

The split is by time, never at random: train on 2008 to 2023 and test on 2024 and 2025. In the test seasons, 12.7% of balls involve a batter who never appears in training. That turns out to matter.

## Fixing the data first

The project started from an earlier parser, from October 2025. Reading its CSV against the raw JSON showed that every row had match id "unknown", innings 0 and ball 0, because it read keys Cricsheet does not provide. The new parser takes ids from file names and positions from list order. The JSON has no scorecard totals, but every chase carries a target, so there is a check: in all 1,142 chases not affected by Duckworth-Lewis, the parsed first-innings total equals the target minus one.

Two smaller catches:

- **One name, two players.** "Harmeet Singh" belongs to two different players, and two other players appear under two names each. Players are keyed by Cricsheet's registry id, not by name.
- **59 venue names for 38 grounds**, because stadiums get renamed.

## The two models

The baseline is an L2-regularised logistic regression on one-hot batter, bowler, phase (powerplay, middle overs, death), batting role and IPL experience. Its penalty and features were chosen by expanding-window cross-validation over 2019 to 2023.

The hierarchical model has the same ingredients, but batter and bowler effects come from distributions whose spread is learnt from the data:

```
logit p = alpha[phase] + sigma_bat * z_bat[batter] + sigma_bowl * z_bowl[bowler]
          + beta * (season - 2016) / 10 + role[role] + experience[experience]
```

A player first seen in the test seasons gets a fresh effect drawn from that learnt distribution, instead of being treated as exactly average.

Fitting this with NUTS on 234,995 balls would be slow. The linear predictor depends only on the combination of batter, bowler, phase, season, role and experience, so a Bernoulli likelihood on the balls equals a binomial likelihood on the 56,153 distinct combinations, up to a constant. The posterior is identical, nothing is approximated, and sampling takes about eleven minutes. A unit test checks the equality numerically. Four chains, no divergences, R-hat at most 1.01.

## The result

On the 2024-25 test seasons:

| Model | Log loss | Brier score | Mean predicted | Observed rate |
|---|---|---|---|---|
| Overall training rate | 0.19973 | 0.04784 | 0.0465 | 0.0504 |
| Rate per phase | 0.19805 | 0.04766 | 0.0463 | 0.0504 |
| Logistic L2 | 0.19701 | 0.04756 | 0.0473 | 0.0504 |
| Hierarchical (PyMC) | 0.19681 | 0.04754 | 0.0498 | 0.0504 |

The hierarchical model's log loss is lower by 0.00019, with a 95% interval from bootstrapping whole matches of -0.00037 to -0.00002. That excludes zero, but not by much, and the Brier difference cannot be told apart from zero. Anyone choosing between these models for ball-by-ball probabilities alone could reasonably pick the cheaper logistic regression.

Split by how much data each player had, the clearest gain is for **batters new in the test seasons**. The logistic model treats a new batter as exactly average; the hierarchical model knows how far from average a new batter tends to be and averages over that. I expected the largest gain for thin but seen players, and the data does not show that clearly.

## What the Bayesian model really adds

Every player gets an interval, wide when the data is thin and narrow when it is not:

| Batter | Training balls | Raw rate | Hierarchical mean | 80% interval |
|---|---|---|---|---|
| V Kohli | 5,568 | 0.0334 | 0.0348 | 0.0317 to 0.0379 |
| LPC Silva | 26 | 0.0769 | 0.0454 | 0.0361 to 0.0556 |
| Basil Thampi | 35 | 0.0286 | 0.0422 | 0.0337 to 0.0513 |

Both models pull thin players hard towards the average, and the logistic regression pulls even harder, with one penalty for everyone and no statement of how unsure it is. And the intervals are about right. For players with at least 60 balls in 2024-25, the real wicket totals land inside the hierarchical model's 80% interval for 86% of batters and 87% of bowlers, and inside the 95% interval for 97% and 98%. With about 110 players per group, each figure carries about 4 percentage points of noise, so the intervals are about right, if anything slightly wide.

## Chasing a gap, and changing the rules in the open

The first version of both models predicted 4.85% of balls would be wickets in the test seasons, against 5.04% observed. A linear season term fixed the average (4.98%), and splitting the test balls by whether each player had been seen showed where the rest of the gap was: **batters new in 2024-25 were out on 6.30% of balls**, where the model predicted 5.26%.

New batters were out more often in every batting role, so role alone could not explain it. Adding IPL experience, the number of earlier balls faced, did: fewer than 100 earlier balls adds 0.20 on the logit scale (94% interval 0.13 to 0.25). The prediction for new batters rose to 5.69%.

Here I made a change I want to be open about. I had been choosing hierarchical variants on the 2023 season alone, while the logistic baseline always used five seasons of cross-validation. On that one season the model without role and experience was slightly ahead, well inside the noise; on the test seasons the terms looked clearly better. Rather than adopt them because of the test, I gave the hierarchical model the same five-season validation as the baseline. It favoured role and experience too, so they are in. But the protocol changed after the test results were known, so the README says plainly that the test gains are slightly optimistic.

One more idea did not make it. Letting each batter's effect drift from season to season as a random walk tied the fixed model to six decimal places in validation. Batters drift about 0.05 on the logit scale over 15 seasons, against a spread of 0.17 between batters. I kept the simpler model.

## How it was built

I built this with Claude Code working in my terminal, from a written brief that fixed the question, the time split and the rules: report whatever the data shows, and every number must come from code run in the repository. The agent wrote most of the code, the notebooks and a first draft of the README. The question, the framing (that the case for the Bayesian model is uncertainty and thin data, not accuracy) and the time split were mine. The change of validation protocol above was the agent's proposal, made when the 2023 choice and the test seasons disagreed; I accepted it, and the README discloses it. Its mistakes had to be caught too. The best example was a posterior predictive check that put the observed spread of batter rates at the 0th percentile of the replicated spread. That number was too implausible to be true. The replicated counts were grouped in order of first appearance but divided by ball counts in sorted order. Fixed, the check reads the 5th percentile: a real but mild misfit.

## What I would take from it

Partial pooling did what it promises for players with little data: sensible estimates, honest intervals, and a measurable gain for players never seen before. It did not transform the overall prediction, and I think it is worth saying that as clearly as the wins. If the job were ranking balls by wicket probability, the logistic regression is nearly as good and far cheaper. If the job involves deciding about a player with 30 balls of history, knowing how unsure you are is the whole point.
