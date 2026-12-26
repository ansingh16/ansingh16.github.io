---
layout: archive
title: "Projects"
permalink: /projects/
author_profile: true
---

<h2 class="section-heading"><span class="section-heading__accent">//</span> GenAI &amp; NLP</h2>

<div class="projects-grid">

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-robot"></i></div>
      <div class="project-card__category">RAG / NLP</div>
    </div>
    <h3 class="project-card__title">UK Visa RAG Chatbot</h3>
    <p class="project-card__desc">Question-answering assistant over all 105 sections of the UK Immigration Rules, pulled from the GOV.UK Content API, cleaned and chunked for retrieval. Combines BM25 keyword search with sentence-transformer embeddings (all-MiniLM-L6-v2) in Haystack, so both exact legal terms and paraphrased questions find the right rule, with a FAISS version in LangChain. Answers come from a local Ollama model, each linked to its GOV.UK source, through a Gradio chat interface with no external API calls.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">RAG</span>
      <span class="project-card__tag">BM25</span>
      <span class="project-card__tag">Haystack</span>
      <span class="project-card__tag">Ollama</span>
      <span class="project-card__tag">Gradio</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/UK_visa_RAG" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-file-alt"></i></div>
      <div class="project-card__category">LLM Engineering</div>
    </div>
    <h3 class="project-card__title">Local Peer Review</h3>
    <p class="project-card__desc">Automated academic peer-review generator that verifies citations, runs adversarial probes, and produces structured referee reports. Supports Ollama, OpenAI, Groq, and LM Studio backends with a Gradio web interface.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">LLM</span>
      <span class="project-card__tag">Ollama</span>
      <span class="project-card__tag">Gradio</span>
      <span class="project-card__tag">Python</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/local-peer-review" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-file-signature"></i></div>
      <div class="project-card__category">LLM Application</div>
    </div>
    <h3 class="project-card__title">Resume Customizer</h3>
    <p class="project-card__desc">Automatically tailors LaTeX resumes to match job descriptions using the Google Gemini API, with structured output parsing and PDF generation.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Gemini API</span>
      <span class="project-card__tag">Python</span>
      <span class="project-card__tag">LaTeX</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/resume_customizer" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-project-diagram"></i></div>
      <div class="project-card__category">LLM Tooling</div>
    </div>
    <h3 class="project-card__title">LaTeX for LLM</h3>
    <p class="project-card__desc">Converts LaTeX documents into a typed graph for targeted LLM context retrieval, where graph-based queries cut prompt size by ~54% on average (up to ~80% for focused queries). Features cross-reference resolution, inline math preservation, interactive force-directed graph visualization, and a Claude MCP server.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Python</span>
      <span class="project-card__tag">MCP</span>
      <span class="project-card__tag">Graph</span>
      <span class="project-card__tag">NLP</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/LatexForLLM" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-rss"></i></div>
      <div class="project-card__category">Web App</div>
    </div>
    <h3 class="project-card__title">arXiv RSS Filter</h3>
    <p class="project-card__desc">Streamlit app that filters and curates arXiv preprint RSS feeds, helping researchers stay on top of relevant new papers in their field.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Streamlit</span>
      <span class="project-card__tag">RSS</span>
      <span class="project-card__tag">Python</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/RSS_arXiv" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

</div>

<h2 class="section-heading" style="margin-top: 3rem;"><span class="section-heading__accent">//</span> Machine Learning</h2>

<div class="projects-grid">

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-bolt"></i></div>
      <div class="project-card__category">Energy Forecasting</div>
    </div>
    <h3 class="project-card__title">GB Electricity Demand Forecasting</h3>
    <p class="project-card__desc">Day-ahead, half-hourly forecasts of Great Britain's electricity demand with 50/80/90% intervals, built only from data public at 08:30 UTC the day before (NESO, Elexon, Open-Meteo) and scored against NESO's own published forecast. Tested once on 30 unseen months: MAE 880 MW against NESO's 689 MW, with the 90% interval covering 88.5% of outcomes. LightGBM in a DVC pipeline with MLflow tracking, a Dockerized FastAPI service making live forecasts, and PSI drift and coverage monitoring.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Energy</span>
      <span class="project-card__tag">LightGBM</span>
      <span class="project-card__tag">Probabilistic</span>
      <span class="project-card__tag">FastAPI</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/gb-demand-forecast" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="/posts/2026/12/gb-demand-forecast/" class="project-card__link"><i class="fas fa-pen"></i> Blog</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-battery-half"></i></div>
      <div class="project-card__category">Energy / Optimisation</div>
    </div>
    <h3 class="project-card__title">Battery Dispatch from Wind, Solar and Price Forecasts</h3>
    <p class="project-card__desc">Day-ahead LightGBM forecasts of GB wind, solar and power prices (APX index), used to schedule a 1 MW / 2 MWh battery with a mixed-integer programme. Forecasts were made to an 08:30 UTC cut-off the day before, and every choice was frozen in writing before one run on a held-out year. The schedule captured 62.6% of the perfect-foresight profit: twice a fixed daily schedule (30.9%), but level with simply repeating the average of the last seven days (61.4%). Solar forecast error was 539 MW, against 794 MW for NESO's published forecast and 723 MW after rescaling it by its own recent error; the wind model alone did not beat NESO's. Capture fell from 69.8% on validation, partly because the forecast price range within each day was too narrow in autumn 2026.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Energy</span>
      <span class="project-card__tag">LightGBM</span>
      <span class="project-card__tag">MILP</span>
      <span class="project-card__tag">Streamlit</span>
      <span class="project-card__tag">pytest / CI</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/gb-battery-dispatch" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-wind"></i></div>
      <div class="project-card__category">Energy / Bayesian</div>
    </div>
    <h3 class="project-card__title">Wind Turbine Health and Bayesian Power Curve</h3>
    <p class="project-card__desc">Condition monitoring and a hierarchical Bayesian power curve for the six Kelmarsh wind turbines, from 10-minute SCADA data and event logs (2016 to 2024). LightGBM normal-behaviour models with fleet-relative EWMA alerts, scored against random-time alerts: hot-temperature alerts precede a component stop about twice as often as chance (9% against 5%). A monotone-spline power curve in NumPyro with zero-sum turbine shifts beats logistic and Richards curves by 2,240 elpd and, on an unseen year, matches the IEC binned curve built from 65 times more data (MAE 44.3 against 44.8 kW) with calibrated 90% intervals. Apparent output changes of up to 7% turned out to be anemometer drift and a 50-degree wind-direction offset. All 323 raw signals sit in a DuckDB Parquet lake (41.5 GB of CSV in 2.4 GB), with the cleaned tables rebuilt in SQL and checked row for row against the pandas pipeline.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Energy</span>
      <span class="project-card__tag">NumPyro</span>
      <span class="project-card__tag">LightGBM</span>
      <span class="project-card__tag">DuckDB</span>
      <span class="project-card__tag">pytest / CI</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/wind-turbine-health" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="/posts/2026/12/wind-turbine-health/" class="project-card__link"><i class="fas fa-pen"></i> Blog</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-bicycle"></i></div>
      <div class="project-card__category">MLOps</div>
    </div>
    <h3 class="project-card__title">Seoul Bike Demand MLOps Pipeline</h3>
    <p class="project-card__desc">End-to-end, reproducible ML system for hourly bike-demand forecasting, built to run entirely on a laptop. A DVC pipeline chains ingestion, Pandera validation, feature engineering, LightGBM training, and evaluation; MLflow tracks every run and a gated registry only promotes a new champion when holdout RMSE improves. The champion is exported and served through a Dockerized FastAPI app, with Evidently drift monitoring wired to a retrain signal and CI on GitHub Actions. Holdout R&sup2; &asymp; 0.80 on a time-ordered split.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">MLflow</span>
      <span class="project-card__tag">DVC</span>
      <span class="project-card__tag">Docker</span>
      <span class="project-card__tag">Evidently</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/seoul-bike-mlops" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="/posts/2026/09/seoul-bike-mlops/" class="project-card__link"><i class="fas fa-pen"></i> Blog</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-brain"></i></div>
      <div class="project-card__category">Deep Learning</div>
    </div>
    <h3 class="project-card__title">Galaxy Morphology Deep Learning</h3>
    <p class="project-card__desc">PyTorch image classification of galaxy morphology on Galaxy10 SDSS: 21,785 real SDSS cutouts across 10 heavily imbalanced classes. Benchmarks a from-scratch CNN against ResNet-18 transfer learning, both frozen-feature extraction and full fine-tuning. Class-weighted loss and macro-F1 model selection handle the imbalance honestly; the fine-tuned ResNet-18 reaches &asymp; 0.80 test accuracy and 0.64 macro-F1. MLflow tracks every run and a Dockerized FastAPI service returns per-class predictions, with CI on GitHub Actions.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">PyTorch</span>
      <span class="project-card__tag">CNN</span>
      <span class="project-card__tag">Transfer Learning</span>
      <span class="project-card__tag">MLflow</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/galaxy_morphology_cnn" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="/posts/2026/07/galaxy-morphology-transfer-learning/" class="project-card__link"><i class="fas fa-pen"></i> Blog</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-car-crash"></i></div>
      <div class="project-card__category">Classification</div>
    </div>
    <h3 class="project-card__title">UK Accident Severity Classification</h3>
    <p class="project-card__desc">Dual-strategy LightGBM classifiers on 104K DfT STATS19 collisions merged with 190K vehicle records (42 features). Tree size and count tuned by 5-fold cross-validation; the severe-optimized model catches 74% of severe collisions (0.579 macro recall, up from 0.527 for the hand-set model), with threshold tuning for an adjustable recall-accuracy tradeoff. Results benchmarked against published studies on the same dataset.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">LightGBM</span>
      <span class="project-card__tag">Feature Engineering</span>
      <span class="project-card__tag">Imbalanced Classification</span>
      <span class="project-card__tag">Cross-Validation</span>
      <span class="project-card__tag">Streamlit</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/UK_road_safety_modelling" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="/posts/2026/05/class-imbalance-uk-road-safety/" class="project-card__link"><i class="fas fa-pen"></i> Blog</a>
      <a href="https://uk-road-safety-modelling.streamlit.app/" class="project-card__link"><i class="fas fa-external-link-alt"></i> Live App</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-traffic-light"></i></div>
      <div class="project-card__category">Deep Learning</div>
    </div>
    <h3 class="project-card__title">M25 Congestion Forecasting with LSTM</h3>
    <p class="project-card__desc">PyTorch LSTM that forecasts motorway congestion from real National Highways WebTRIS sensor data. Each checkpoint reports traffic volume and average speed every 15 minutes; the model reads a 4-hour window of history and predicts whether the next interval will be congested (average speed below 30 mph). Congestion is the minority class at this site (&asymp; 10% of all intervals), and because the 70/15/15 split is chronological its rate climbs from 5.4% in training to 23.7% in the held-out test period &mdash; so the model is benchmarked against majority-class, rush-hour and speed-threshold baselines rather than judged on accuracy alone: 0.935 recall at 0.781 precision (0.851 F1) on 15,194 held-out windows, with PR-AUC 0.906 against a no-skill baseline of 0.237, where always predicting &ldquo;not congested&rdquo; scores 0.763 accuracy but 0.000 F1. Every test label is a measured speed: a 12-day sensor outage in the test period is left out rather than interpolated, and the class imbalance is weighted once, in the loss.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">PyTorch</span>
      <span class="project-card__tag">LSTM</span>
      <span class="project-card__tag">Time Series</span>
      <span class="project-card__tag">WebTRIS API</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/tfl-congestion-lstm" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="/posts/2026/07/tfl-congestion-lstm/" class="project-card__link"><i class="fas fa-pen"></i> Blog</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-chart-area"></i></div>
      <div class="project-card__category">Bayesian Modelling</div>
    </div>
    <h3 class="project-card__title">Bayesian Cricket Wicket Model</h3>
    <p class="project-card__desc">Hierarchical Bayesian model in PyMC for the chance of a wicket on each ball, built from 267,801 IPL balls (Cricsheet, 2008 to 2025) with partially pooled batter and bowler effects. Trained on 2008 to 2023 and tested on 2024 and 2025, it beats a cross-validated L2 logistic regression on log loss (0.19681 against 0.19701; 95% match-bootstrap interval for the difference -0.00037 to -0.00002), gains most for batters it has never seen, and its 80% intervals cover 86% of batters' wicket totals. Season, batting-role and experience terms were chosen by five-season expanding-window validation; time-varying player effects were tested and gave no gain.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">PyMC</span>
      <span class="project-card__tag">Hierarchical Models</span>
      <span class="project-card__tag">Probabilistic Forecasting</span>
      <span class="project-card__tag">pytest / CI</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/Cricket_BA" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="/posts/2026/12/bayesian-cricket-wickets/" class="project-card__link"><i class="fas fa-pen"></i> Blog</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-brain"></i></div>
      <div class="project-card__category">Deep Learning</div>
    </div>
    <h3 class="project-card__title">Deep Reinforcement Learning</h3>
    <p class="project-card__desc">Implementations from Deep RL in Action covering policy gradients, Q-learning, and multi-agent environments using PyTorch.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">PyTorch</span>
      <span class="project-card__tag">Deep RL</span>
      <span class="project-card__tag">Neural Nets</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/Deep_RL" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

</div>

<h2 class="section-heading" style="margin-top: 3rem;"><span class="section-heading__accent">//</span> Quantitative Finance</h2>

<div class="projects-grid">

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-shield-alt"></i></div>
      <div class="project-card__category">Risk Analytics</div>
    </div>
    <h3 class="project-card__title">Risk Management Toolkit</h3>
    <p class="project-card__desc">End-to-end risk analytics pipeline: raw price data is denoised with Kalman filters and wavelet transforms, fed into technical indicators (MACD, Bollinger, PSAR, stochastic oscillators), then evaluated via historical &amp; parametric VaR, CAPM beta, and Sharpe/Treynor/Jensen performance metrics.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">VaR</span>
      <span class="project-card__tag">CAPM</span>
      <span class="project-card__tag">Kalman Filter</span>
      <span class="project-card__tag">Wavelets</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/risk-management" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-chart-line"></i></div>
      <div class="project-card__category">Time Series</div>
    </div>
    <h3 class="project-card__title">Time Series Forecasting</h3>
    <p class="project-card__desc">Comparative equity modeling: ARIMA for trend forecasting, GARCH for volatility clustering, CCC-GARCH for multi-asset portfolio-level forecasting, and Prophet for seasonality. Includes rolling &amp; fixed window evaluation, bootstrap simulation, and model diagnostics on Yahoo Finance data.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">ARIMA</span>
      <span class="project-card__tag">GARCH</span>
      <span class="project-card__tag">Prophet</span>
      <span class="project-card__tag">Forecasting</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/Time_Series_Analysis" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-sync-alt"></i></div>
      <div class="project-card__category">Backtesting</div>
    </div>
    <h3 class="project-card__title">Backtesting Framework</h3>
    <p class="project-card__desc">Strategy backtesting engine built on VectorBT's vectorized execution, progressing from moving-average crossover strategies to volatility-regime-aware ML signals incorporating GARCH-estimated conditional variance.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">VectorBT</span>
      <span class="project-card__tag">GARCH</span>
      <span class="project-card__tag">ML Signals</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/Backtesting" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-exchange-alt"></i></div>
      <div class="project-card__category">Algorithmic Trading</div>
    </div>
    <h3 class="project-card__title">ML Trading Signals</h3>
    <p class="project-card__desc">Momentum-based trading signal generation using MA ribbons, distance metrics, correlation-based signals, and physics-inspired momentum measurements.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">ML</span>
      <span class="project-card__tag">Momentum</span>
      <span class="project-card__tag">Signal Processing</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/ML_trading" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-chart-pie"></i></div>
      <div class="project-card__category">Portfolio Theory</div>
    </div>
    <h3 class="project-card__title">AI for Trading</h3>
    <p class="project-card__desc">Udacity nanodegree projects: momentum strategy, breakout strategy, and smart beta portfolio optimization with performance evaluation.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Momentum</span>
      <span class="project-card__tag">Smart Beta</span>
      <span class="project-card__tag">Portfolio</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/AI_for_trading" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-coins"></i></div>
      <div class="project-card__category">Web App</div>
    </div>
    <h3 class="project-card__title">Mutual Fund Analyzer</h3>
    <p class="project-card__desc">Live Streamlit Cloud app that ingests Morningstar fund data to build multi-fund portfolios and analyze them across sectoral distribution, scheme comparison, valuations, and top company exposure.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Streamlit</span>
      <span class="project-card__tag">Altair</span>
      <span class="project-card__tag">Scikit-learn</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/MF_analysis" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
      <a href="https://mf-analysis.streamlit.app/" class="project-card__link"><i class="fas fa-external-link-alt"></i> Live App</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-chart-bar"></i></div>
      <div class="project-card__category">Web App</div>
    </div>
    <h3 class="project-card__title">NSE Stocks Dashboard</h3>
    <p class="project-card__desc">Streamlit dashboard fetching live data from the NSE API for real-time stock analysis, price monitoring, and technical charting of equities listed on the National Stock Exchange of India.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Streamlit</span>
      <span class="project-card__tag">Finance</span>
      <span class="project-card__tag">Dashboard</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/Streamlit_stocks_analysis" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

</div>

<h2 class="section-heading" style="margin-top: 3rem;"><span class="section-heading__accent">//</span> Astrophysics Research</h2>

<div class="projects-grid">

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-satellite"></i></div>
      <div class="project-card__category">Astrophysics</div>
    </div>
    <h3 class="project-card__title">AGN &amp; Local Environment in HR5</h3>
    <p class="project-card__desc">Investigated effects of local environment on Active Galactic Nuclei activity using the Horizon Run 5 cosmological simulation with Python-based feature extraction pipelines on terabyte-scale data.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Python</span>
      <span class="project-card__tag">HPC</span>
      <span class="project-card__tag">Simulations</span>
    </div>
    <div class="project-card__links">
      <a href="https://ui.adsabs.harvard.edu/abs/2023ApJ...953...64S" class="project-card__link"><i class="fas fa-file-alt"></i> Paper</a>
      <a href="https://github.com/ansingh16/hr5_metallicity" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-sun"></i></div>
      <div class="project-card__category">Astrophysics</div>
    </div>
    <h3 class="project-card__title">Dust Radiative Transfer (HR5)</h3>
    <p class="project-card__desc">Modified the Powderday radiative transfer code for Horizon Run 5 AMR data. Built pipelines for galaxy selection, sub-cube extraction from HDF5 snapshots, and SED computation with MPI parallelization.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Python</span>
      <span class="project-card__tag">Cython</span>
      <span class="project-card__tag">MPI</span>
      <span class="project-card__tag">HDF5</span>
    </div>
    <div class="project-card__links">
      <a href="https://github.com/ansingh16/hr5_agn_sed" class="project-card__link"><i class="fab fa-github"></i> GitHub</a>
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-globe"></i></div>
      <div class="project-card__category">Astrophysics</div>
    </div>
    <h3 class="project-card__title">Cosmic Web Analysis at Gigaparsec Scales</h3>
    <p class="project-card__desc">Developed a multi-block approach for the DisPerSE cosmic web finder enabling analysis at unprecedented gigaparsec scales.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Python</span>
      <span class="project-card__tag">C</span>
      <span class="project-card__tag">HPC</span>
      <span class="project-card__tag">Algorithms</span>
    </div>
    <div class="project-card__links">
    </div>
  </div>

  <div class="project-card">
    <div class="project-card__header">
      <div class="project-card__icon"><i class="fas fa-wind"></i></div>
      <div class="project-card__category">Astrophysics</div>
    </div>
    <h3 class="project-card__title">Ram Pressure Stripping Models</h3>
    <p class="project-card__desc">Analytical and simulation-based study of ram pressure stripping dependence on orbital parameters of galaxies.</p>
    <div class="project-card__tags">
      <span class="project-card__tag">Python</span>
      <span class="project-card__tag">Analytics</span>
      <span class="project-card__tag">Simulations</span>
    </div>
    <div class="project-card__links">
      <a href="https://ui.adsabs.harvard.edu/abs/2019MNRAS.489.5582S" class="project-card__link"><i class="fas fa-file-alt"></i> Paper</a>
    </div>
  </div>

</div>
