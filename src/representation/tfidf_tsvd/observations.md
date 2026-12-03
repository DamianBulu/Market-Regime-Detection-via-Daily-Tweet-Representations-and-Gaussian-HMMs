# Building Daily Numerical Representations (`src/representation`)

## 1. Purpose and Modular Architecture
To train a *Hidden Markov Model* (HMM) on daily time series without neural sentiment models, cleaned tweets are transformed into a compact daily numerical matrix across three modules:
- **`daily_corpus.py`**: chronologically aggregates the **6,443,253** tweets into **546 daily documents** (`daily_doc`), preserving daily tweet volume (`n_tweets`) and defining a strict temporal train (`2021-01-01` – `2021-12-31`, **365 days**) and test (`2022-01-01` – `2022-06-30`, **181 days**) split to prevent future *data leakage*.
- **`tfidf_svd.py`**: applies **TF-IDF** vectorization (`max_features=15000`, `min_df=3`, `max_df=0.90`, `ngram_range=(1, 2)`, `sublinear_tf=True`, `stop_words="english"`) followed by dimensionality reduction via **TruncatedSVD** (`n_components=8`), fitted (`fit`) exclusively on the *train* days and applied (`transform`) across the full window.
- **`build_tfidf_svd.py`**: orchestrates the pipeline and saves the outputs in validated standard formats (`daily_tfidf_svd_8d.parquet` and `daily_tfidf_svd_8d.npz`).

---

## 2. Methodological Justification
- **Daily aggregation:** an HMM operates over discrete, continuous time steps ($t = 1, \dots, 546$), and concatenating daily tweets captures the global lexical distribution of each day's discourse.
- **TF-IDF with sublinear scaling and bigrams:** sublinear term-frequency weighting ($1 + \log(\text{tf})$) dampens the dominance of high-frequency terms on high-volume days, while `ngram_range=(1, 2)` captures both single words and short crypto-market expressions.
- **Dimensionality reduction via TruncatedSVD ($k = 8$):** TF-IDF matrices have high dimensionality (up to 15,000 terms), which makes covariance estimation unstable in `GaussianHMM` over 365 training observations. `TruncatedSVD` (LSA) compresses the lexical space into a dense 8-dimensional vector.

---

## 3. Results and Explained Variance Observations
- **Final representation shape:** dense `(546, 8)` matrix (`365` *train* days, `181` *test* days).
- **Cumulative explained variance ($k = 8$):** **`14.20%`** of the total TF-IDF variance.
- **Interpretation:** in lexical TF-IDF representations with thousands of unigrams and bigrams, ~14% across the first 8 components is expected due to the high dispersion of daily vocabulary. Although much fine-grained lexical variation remains in higher components, keeping a compact space ($k = 8$) provides a balanced trade-off between retaining primary semantic signal and keeping *Baum-Welch (EM)* HMM parameter estimation stable.