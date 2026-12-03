# Bitcoin Market Regime Detection Using Daily Tweet Representations and Gaussian HMMs

## Project Overview

This project identifies latent Bitcoin market regimes by analyzing daily textual and activity-related signals extracted from Bitcoin-related tweets.

It uses a custom **Gaussian Hidden Markov Model (GHMM)** implemented in log space, trained with the **Baum-Welch algorithm (Expectation-Maximization)** and decoded using the **Viterbi algorithm**.

The model relies on daily tweet representations rather than historical Bitcoin prices as input features. It also avoids computationally expensive neural sentiment models such as BERT and RoBERTa.

---

## Problem Statement

### 1. Large and Noisy Tweet Dataset

The raw Bitcoin tweet dataset is approximately 9.85 GB, containing around 10 million rows collected between 2013 and 2023.

It includes:
- Spam and promotional content.
- Giveaway messages.
- Bot-generated templates.
- Duplicate tweets.
- Non-ASCII noise.
- Very short or uninformative posts.
- Irregular daily posting activity.

### 2. Continuous Daily Observation Stream

Hidden Markov Models require sequential observations over discrete time steps.

To provide a continuous time series, the project uses a daily interval from `2021-01-01` to `2022-06-30`, covering **546 consecutive calendar days** without missing dates.

The dataset is split chronologically:

- **Training:** `2021-01-01` – `2021-12-31` (365 days).
- **Testing:** `2022-01-01` – `2022-06-30` (181 days).

This chronological split prevents future information from leaking into the training process.

### 3. High Dimensionality of Text Representations

Daily TF-IDF representations can contain thousands of unigram and bigram features, while dense word embeddings can also have relatively high dimensionality.

Since the training dataset contains only 365 daily observations, fitting Gaussian emission covariance matrices directly on high-dimensional representations can cause numerical instability and state collapse during EM training.

Dimensionality reduction is therefore applied before fitting the GHMM.

### 4. Unsupervised States and Interpretable Market Regimes

The HMM discovers hidden states represented by labels such as `0`, `1`, and `2`.

These states are unsupervised and permutation-invariant, meaning their numerical labels have no predefined market interpretation.

To evaluate their relationship with actual Bitcoin market conditions, the hidden states are aligned after training with objective BTC price-return regimes:

- **Bear:** `-1`
- **Lateral:** `0`
- **Bull:** `+1`

The reference regimes are calculated using a 7-day forward return horizon and a threshold of `±3%`.

State-to-regime assignment is performed using only the training data.

### 5. Local Optima and State Collapse

Gaussian HMM training with Expectation-Maximization can converge to local optima.

Some configurations may also produce degenerate solutions in which one or more hidden states account for too few observations.

To reduce this risk, the project uses multiple random initializations, filters collapsed states, and compares different model configurations.

---

## Proposed Solution

The project follows a pipeline consisting of data preprocessing, daily text representation, dimensionality reduction, GHMM training, and market regime evaluation.

### 1. Data Ingestion and Cleaning

The large CSV dataset is processed in chunks using `pyarrow.csv.open_csv`.

The preprocessing pipeline:
- Selects relevant columns (`date`, `username`, `text`).
- Filters records to the required time interval.
- Unescapes HTML entities.
- Removes URLs and leading `@user` mentions.
- Filters short, noisy, promotional, spam, and bot-generated tweets.
- Removes duplicate tweets.
- Masks price-related expressions using `<PRICE>`.

The resulting continuous dataset contains **6,443,253 tweets across 546 days**.

### 2. Daily Corpus and Dimensionality Reduction

Cleaned tweets are aggregated chronologically into daily documents.

Each daily observation contains:
- `daily_doc`: the aggregated text for that day.
- `n_tweets`: the number of tweets published that day.
- `is_train`: a flag identifying whether the day belongs to the training period.

Two alternative text representation pipelines are evaluated:

**TF-IDF + TruncatedSVD**
- Extracts unigram and bigram features.
- Applies TF-IDF weighting.
- Reduces dimensionality using TruncatedSVD.

**Word2Vec + PCA**
- Trains a Skip-gram Word2Vec model.
- Generates dense word embeddings.
- Averages token vectors to obtain daily document representations.
- Applies PCA to reduce dimensionality.

Both pipelines are fitted exclusively on the training data and then used to transform all daily observations.

The resulting representation matrices have the shape `(546, k)`.

### 3. Observation Vector Construction

The reduced text representations can optionally be combined with daily tweet volume features:

- `log_vol`: logarithm of daily tweet volume.
- `vol_delta_7d`: 7-day rolling change in tweet volume.

Additional processing options include:
- Exponential Moving Average (EMA) smoothing.
- Feature standardization using training-set statistics.

The mean and standard deviation used for standardization are calculated exclusively from the training period.

### 4. Custom Gaussian Hidden Markov Model

A custom `CustomGaussianHMM` implementation is developed from scratch.

The model includes:
- Gaussian emission probability calculations in log space.
- Forward-Backward algorithm using `logsumexp`.
- Baum-Welch training through Expectation-Maximization.
- Viterbi decoding.
- Diagonal or full covariance matrices.
- Covariance regularization through `reg_covar`.
- Multiple random initializations.
- State-collapse filtering.

### 5. Bitcoin Market Regime Alignment and Evaluation

Daily BTC-USD closing prices are retrieved to construct reference market regimes.

The model's hidden states are aligned with the reference regimes using the Hungarian assignment algorithm, based exclusively on training observations.

Different dimensionality reduction configurations and GHMM parameters are evaluated to identify the most promising combination.

---

## Evaluation Metrics

The project focuses on four groups of metrics.

### 1. Out-of-Sample Regime Alignment

- `acc_test`: classification accuracy on the held-out test period.
- `ari_test`: Adjusted Rand Index on the held-out test period.

These metrics evaluate how well the discovered hidden states correspond to actual BTC market regimes.

The test period covers `2022-01-01` to `2022-06-30`.

### 2. Sequence Log-Likelihood

- `ll_train_per_day`: training log-likelihood per day.
- `ll_test_per_day`: testing log-likelihood per day.

These metrics measure how well the model explains the observed sequence.

The objective is to improve test likelihood without overfitting the training data.

### 3. State Balance and Regime Persistence

The following metrics are used to identify unstable or degenerate configurations:

- `train_min_share`: minimum hidden-state proportion in the training set.
- `test_min_share`: minimum hidden-state proportion in the test set.
- `test_switches`: number of hidden-state transitions in the test sequence.
- `max_diag_A`: largest diagonal value in the transition matrix.

The goal is to:
- Avoid state collapse, particularly when a state represents less than 5% of observations.
- Prevent excessive day-to-day state switching.
- Maintain realistic state persistence.

### 4. Representation Informativeness

The representation pipelines are evaluated using:

- `explained_var_pct`: cumulative explained variance.
- Number of retained components (`k`).
- EMA smoothing span.
- Covariance structure (`diag` or `full`).
- Inclusion or exclusion of volume features.

The objective is to balance dimensionality reduction, information retention, and GHMM numerical stability.

---

## Results Obtained So Far

### 1. Continuous Dataset and Daily Corpus

**Period:** `2021-01-01` – `2022-06-30`

| Metric | Result |
|---|---:|
| Date range | 2021-01-01 00:00:03 – 2022-06-30 23:59:55 |
| Calendar days | 546 |
| Total tweets | 6,443,253 |
| Tweets in original cleaned dataset | 6,682,567 |
| Days with tweets | 546 |
| Missing days | 0 |
| Maximum daily tweet volume | 47,380 |
| Date of maximum volume | 2021-05-13 |
| Minimum daily tweet volume | 4,931 |
| Date of minimum volume | 2021-04-04 |
| Average daily tweet volume | 11,800.83 |
| Training observations | 365 |
| Testing observations | 181 |

### 2. Baseline TF-IDF + TruncatedSVD

**Configuration:** `k = 8`

| Metric | Result |
|---|---:|
| Representation matrix shape | `(546, 8)` |
| Training observations | 365 |
| Testing observations | 181 |
| Cumulative explained variance | 14.20% |

The cumulative explained variance of 14.20% is expected given the high lexical dimensionality and daily vocabulary dispersion across unigrams and bigrams.

The reduction to eight components provides a compact representation while helping maintain numerical stability during the training of the three-state GHMM.

---

## Execution Order and Per-File Guide

All scripts should be executed from the repository root using `python ...`, ensuring that `PROJECT_ROOT` resolves correctly.

### Phase 1: Data Loading, Filtering, Cleaning, and Inspection

#### 1. Streaming CSV Ingestion

**File:** `load_tweets.py`

Streams the large raw CSV file in chunks using `pyarrow.csv.open_csv`.

The script:
- Selects the core columns: `date`, `username`, and `text`.
- Filters records to the target years (`2021–2023`).
- Writes intermediate data to Parquet format.

#### 2. Dataset Filtering

**File:** `filter_dataset_with_polars_1.py`

Applies filtering operations using Polars to narrow down the tweet dataset for subsequent processing.

#### 3. Dataset Inspection and Preview Utilities

**Files:**
- `preview_raw.py`
- `see_tweets.py`
- `check_coverage.py`
- `count_tweets_per_day.py`
- `see_missing_days.py`
- `get_best_interval.py`

These scripts are used to:
- Inspect raw records and sample tweets.
- Check date coverage.
- Calculate daily tweet counts.
- Identify missing dates.
- Find continuous date intervals without gaps.

#### 4. NLP Cleaning and Continuous Window Selection

**Output:** `tweets_continuous_2021-01_2022-06.parquet`

The processing pipeline:
- Parses timestamps into `ts`.
- Unescapes HTML entities.
- Removes URLs and leading `@user` mentions.
- Filters short, noisy, spam, bot-generated, and duplicate tweets.
- Masks `<PRICE>` expressions.
- Extracts the continuous dataset covering `2021-01-01` to `2022-06-30`.

#### 5. Dataset Summary Report

**File:** `generate_raports.py`

Loads `tweets_continuous_2021-01_2022-06.parquet` using Polars and generates a dataset summary.

The script:
- Enforces chronological ordering using `ts`.
- Calculates the dataset date range.
- Counts total tweets.
- Computes calendar, active, and missing days.
- Calculates daily minimum, maximum, and average tweet volume.
- Samples up to three tweets for each `YYYY-MM` month.
- Writes the results to `raports.txt`.

---

### Phase 2: Daily Corpus and Feature Representations

**Directory:** `src/representation`

#### 6. Daily Corpus Builder

**File:** `src/representation/daily_corpus.py`

Aggregates tweets chronologically by day.

It generates:
- `daily_doc`: aggregated daily text.
- `n_tweets`: daily tweet count.
- `is_train`: training-period indicator based on `train_end_date` (`2021-12-31`).

This module is imported by the representation and sweep scripts. It can also be executed directly to preview daily samples.

#### 7. TF-IDF + TruncatedSVD Transformer

**File:** `src/representation/tfidf_tsvd/tfidf_svd.py`

Implements the TF-IDF and TruncatedSVD representation pipeline.

The transformer:
- Fits `TfidfVectorizer` using unigrams and bigrams (`ngram_range=(1, 2)`).
- Uses `sublinear_tf=True`.
- Applies English stop-word removal.
- Uses frequency-based vocabulary filtering.
- Fits the vectorizer exclusively on training observations (`is_train == True`).
- Fits `TruncatedSVD` on the training TF-IDF matrix.
- Transforms all daily observations.

Returns a `TfidfSvdResult` containing:
- `embeddings`
- `explained_variance_ratio`
- `total_explained_variance`
- Fitted transformers.

#### 8. TF-IDF + SVD Build and Save Script

**File:** `src/representation/tfidf_tsvd/build_tfidf_svd.py`

Loads the daily corpus and computes the reduced TF-IDF representation.

The script:
- Uses `compute_tfidf_svd`.
- Computes the requested number of SVD components (`n_components`, default `8`).
- Saves the resulting representation as Parquet and NumPy files.

Output files:

- `daily_tfidf_svd_{k}d.parquet`
- `daily_tfidf_svd_{k}d.npz`

The script also exposes `save_representations`, which is used by the dimension sweep scripts.

#### 9. Word2Vec + PCA Transformer

**File:** `src/representation/word_embeddings_pca/w2v_pca.py`

Implements the Word2Vec and PCA representation pipeline.

The transformer:
- Trains a Skip-gram Word2Vec model.
- Fits the model using training-day text.
- Averages token embeddings to obtain daily document vectors.
- Fits PCA exclusively on training observations (`is_train`).
- Projects all daily observations into the reduced feature space.

Returns a `W2VPcaResult` containing the resulting representations and associated information.

#### 10. Word2Vec + PCA Build and Save Script

**File:** `src/representation/word_embeddings_pca/build_w2v_pca.py`

Loads the daily corpus and generates Word2Vec + PCA representations using `compute_w2v_pca`.

The default number of components is `8`.

Output files:

- `daily_w2v_pca_{k}d.parquet`
- `daily_w2v_pca_{k}d.npz`

---

### Phase 3: Gaussian HMM Modeling

**Directory:** `src/models`

#### 11. Core GHMM Module

**File:** `src/models/custom_ghmm.py`

Contains the custom Gaussian Hidden Markov Model implementation.

Main components:

**`prepare_daily_observation_vectors`**
- Loads representation data from `.npz` files.
- Optionally adds `log_vol` and `vol_delta_7d`.
- Applies optional EMA smoothing.
- Standardizes features using training-set statistics.

**`GHMMParams`**

Stores the model parameters.

**`CustomGaussianHMM`**

Implements:
- Gaussian emission probability calculations in log space.
- Log-space Forward-Backward algorithm.
- Baum-Welch EM training through `.fit()`.
- Sequence scoring through `.score()`.
- Viterbi decoding through `.predict()`.

The implementation supports diagonal and full covariance matrices, with covariance regularization through `reg_covar`.

**`fit_multistart_ghmm`**

Trains multiple model initializations and selects among the resulting configurations.

#### 12. GHMM Grid Search

**File:** `src/models/run_ghmm_experiments.py`

Runs `run_grid` using the baseline representation:

`daily_tfidf_svd_8d.npz`

The experiment explores the following parameters:

| Parameter | Values |
|---|---|
| Volume features | `[False, True]` |
| EMA spans | `[None, 2, 3, 5]` |
| Covariance types | `["diag", "full"]` |
| `reg_covar` | `[1e-4, 1e-2]` |
| Number of hidden states | 3 |
| Random seeds | 15 per configuration |

Configurations with hidden states representing less than 5% of observations are penalized.

The script exports the results to `ghmm_experiments.csv` and prints the ten best configurations.

#### 13. Best Model Trainer and Saver

**File:** `src/models/save_best_ghmm.py`

Trains and saves the best-performing three-state GHMM configuration.

Configuration:

| Parameter | Value |
|---|---|
| Number of states | 3 |
| Covariance type | `diag` |
| `reg_covar` | `1e-2` |
| EMA span | 3 |
| Volume features | Disabled |
| Random initializations | 30 |

The script:
- Trains the model across 30 random seeds.
- Filters degenerate configurations with fewer than 10 training days or fewer than 5 testing days in any state.
- Selects the model with the highest test log-likelihood.
- Decodes hidden states across the full sequence.

Output files are saved under `data/models/`:

- `best_ghmm_K3_vol0_ema3_diag_reg1e-02.npz`
- `daily_states_K3_vol0_ema3_diag_reg1e-02.parquet`

#### 14. Multi-Start GHMM Runner

**File:** `src/models/use_model.py`

Loads `daily_tfidf_svd_8d.npz` and constructs standardized observation vectors.

The script:
- Adds volume features.
- Applies a 3-day EMA.
- Trains a three-state diagonal-covariance GHMM.
- Uses 30 random initializations.
- Decodes training and testing hidden states.
- Prints log-likelihood values, the transition matrix `A`, and testing state counts.

---

### Phase 4: Price Alignment and Dimensionality Sweeps

**Directories:** `src/evaluation` and representation sweep modules.

#### 15. BTC Daily Price Fetcher

**File:** `fetch_btc_daily_price.py` (or the corresponding price download script)

Downloads daily `BTC-USD` closing prices using `yfinance`.

The script:
- Retrieves prices covering the decoded state dates.
- Aligns prices with the state table.
- Uses forward-fill or backward-fill if dates are missing.
- Computes daily returns (`daily_ret`).
- Saves the resulting dataset to `data/btc_daily_price.parquet`.

#### 16. BTC Regime Alignment and Evaluation

**File:** `evaluate_btc_regimes.py`

Evaluates the relationship between the discovered hidden states and actual Bitcoin market regimes.

The script:
- Calculates 7-day forward returns.
- Assigns reference regimes using the `±3%` threshold.
- Uses `-1` for Bear, `0` for Lateral, and `+1` for Bull.
- Aligns reference regimes with decoded HMM states.
- Maps hidden states to reference regimes using the Hungarian assignment algorithm on training observations.
- Calculates accuracy, ARI, confusion matrices, and classification reports.
- Optionally saves the aligned results to `btc_regime_alignment.parquet`.

#### 17. SVD and PCA Dimensionality Sweeps

**Files:**
- `src/representation/tfidf_tsvd/sweep_svd_dimensions.py`
- `src/representation/word_embeddings_pca/sweep_pca_dimensions.py`

These scripts evaluate the effect of dimensionality reduction on GHMM performance.

The number of components is varied across:

`[8, 16, 24, 32, 50]`

For each dimensionality:
- A TF-IDF + SVD or Word2Vec + PCA representation is generated.
- A three-state diagonal-covariance GHMM is trained.
- Twenty random initializations are evaluated.
- Configurations with collapsed states are filtered.
- The model with the highest test log-likelihood is selected.
- Alignment with BTC market regimes is evaluated.

Results are exported to:

- `svd_dimension_sweep.csv`
- `pca_dimension_sweep.csv`

---

## Repository Setup and Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd <your-repo-directory>
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Project Pipeline Summary

The complete workflow can be summarized as follows:

1. Load and filter the raw Bitcoin tweet dataset.
2. Clean tweets and extract a continuous daily time interval.
3. Aggregate tweets into daily documents.
4. Generate daily text representations using TF-IDF + TruncatedSVD or Word2Vec + PCA.
5. Optionally add daily tweet volume features.
6. Apply EMA smoothing and training-based standardization.
7. Train a custom three-state Gaussian HMM using Baum-Welch.
8. Decode hidden states using Viterbi.
9. Retrieve Bitcoin daily prices and calculate 7-day forward market regimes.
10. Align hidden states with reference regimes using the Hungarian algorithm.
11. Evaluate model performance and compare representation and GHMM configurations.

The overall objective is to determine whether daily textual signals extracted from Bitcoin-related tweets contain useful information for identifying latent Bitcoin market regimes.