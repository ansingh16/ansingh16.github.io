---
permalink: /
title: "Ankit Singh"
layout: home
author_profile: false
hero_bio: "Data Scientist with a PhD in Physics. I build ML models, data pipelines, and deployed apps, with a background in statistical modeling and terabyte-scale scientific computing."
skills_programming:
  - Python
  - SQL
  - C
  - Cython
  - Bash
  - Streamlit
  - Gradio
  - Flask
  - Git
  - Linux
  - HPC (MPI/Slurm)
  - Jupyter
  - Streamlit Cloud
  - GitHub Pages
skills_ml:
  - PyTorch
  - Scikit-learn
  - LightGBM
  - CNNs
  - LSTMs
  - Transfer Learning
  - GANs
  - YOLOv8
  - ARIMA
  - GARCH
  - Prophet
  - SMOTE/ADASYN
  - K-Means
  - PCA
  - OpenCV
skills_genai:
  - RAG Pipelines
  - FAISS
  - ChromaDB
  - Sentence-Transformers
  - OpenAI API
  - Gemini API
  - Ollama
  - LLM Engineering
skills_astro:
  - Galaxy Evolution
  - Cosmological Simulations
  - SED Fitting
  - Monte Carlo Methods
  - Radiative Transfer
  - Large-scale Structure
  - AGN
featured_projects:
  - title: "UK Accident Severity Classification"
    description: "Two class-weighted LightGBM classifiers on 104K DfT STATS19 collisions. Tree size tuned by 5-fold cross-validation; the severe-optimized model catches 74% of severe collisions (0.579 macro recall) with severe cases only 1.4% of the data."
    tags: ["LightGBM", "Cross-Validation", "Imbalanced Classification"]
    icon: "fas fa-car-crash"
    github: "https://github.com/ansingh16/UK_road_safety_modelling"
  - title: "UK Visa RAG Chatbot"
    description: "RAG chatbot answering UK immigration questions from all 105 sections of the GOV.UK Immigration Rules, combining BM25 and sentence-transformer retrieval with a local Ollama model and source links."
    tags: ["RAG", "Haystack", "Ollama", "Gradio"]
    icon: "fas fa-robot"
    github: "https://github.com/ansingh16/UK_visa_RAG"
  - title: "M25 Congestion Forecasting with LSTM"
    description: "PyTorch LSTM forecasting motorway congestion from real National Highways WebTRIS sensor data, reading a 4-hour window of 15-minute volume and speed readings to predict the next interval. Congestion is the minority class, rising from 5.4% of training intervals to 23.7% in the chronologically held-out period. Scored on measured speeds only, against majority-class, rush-hour and speed-threshold baselines: 0.935 recall at 0.781 precision, 0.851 F1, PR-AUC 0.906 against a no-skill 0.237."
    tags: ["PyTorch", "LSTM", "Time Series", "API"]
    icon: "fas fa-traffic-light"
    github: "https://github.com/ansingh16/tfl-congestion-lstm"
  - title: "Mutual Fund Analyzer"
    description: "Deployed Streamlit app with Morningstar data for portfolio analysis covering sectoral distribution, Sharpe ratio, and company exposure."
    tags: ["Streamlit", "Altair", "Scikit-learn"]
    icon: "fas fa-coins"
    github: "https://github.com/ansingh16/MF_analysis"
    demo: "https://mf-analysis.streamlit.app/"
redirect_from:
  - /about/
  - /about.html
---

I'm a data scientist and astrophysicist with a PhD in Physics and 10+ years working with terabyte-scale simulation data, statistical modeling, and HPC. I was a Research Fellow at the **University of Nottingham** until September 2026 and continue to collaborate with the group on galaxy evolution research. Recent projects include an end-to-end MLOps pipeline with drift monitoring, deep learning for galaxy morphology, a dual-model classifier for 104K UK road accidents, an LSTM congestion forecaster on National Highways WebTRIS sensor data, RAG chatbots, and quantitative finance tools.

I'm an ISO/IEC 42001 certified practitioner (AI Management Systems) and AI+ Foundation certified, with additional applied data science credentials from WorldQuant University. 13 peer-reviewed publications (7 as first author), 174 citations, h-index 6.
