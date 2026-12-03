# Data Preparation and Preprocessing for Market Regime Detection (NLP + HMM)

## 1. Initial Dataset
- **Dataset name:** *Bitcoin Twitter Sentiment Dataset (2013–2023)* (`andreapenasmartinez/bitcoin-twitter-sentiment-dataset-20132023`)
- **Source file used:** `dataset_sin_spam.csv` (~9.85 GB, `;` delimiter, 19 columns in the full schema, including `origen`, `date`, `username`, `user_fullname`, `n_replies`, `n_likes`, `n_retweets`, `url`, `text`)
- **Role in the pipeline:** extracting textual signals from tweets to model market regimes via *Hidden Markov Models* (training with *Baum-Welch / EM* and decoding with *Viterbi*), without using price as a training input and without transformer sentiment models (`BERT`/`RoBERTa`)

---

## 2. `load_data` Module (Ingestion and Temporal Filtering)
- Streaming the large CSV file with `pyarrow.csv.open_csv`, `newlines_in_values=True`, and skipping malformed rows
- Selecting relevant columns (`date`, `username`, `text`) and filtering to the **2021–2023** range
- Saving intermediate data in compressed Apache Parquet format (`tweets_2021_2023.parquet`), along with inspection and row-preview scripts

---

## 3. `process` Module (NLP Cleaning, Noise Filtering, and Continuous Window Selection)
- **Parsing and basic cleaning:** converting `date` to a timestamp (`ts`), dropping null values, unescaping HTML entities (`&amp;`, `&lt;`, `&gt;`), and stripping URLs and leading `@user` mentions
- **Rule-based filtering:** excluding retweets (`RT @`), overly short texts (`< 8` words), tweets with too many `#hashtags`, `$cashtags`, or `@mentions`, texts with a high share of non-ASCII characters (`>= 10%`), corrupted characters (*mojibake*), and spam/promotional patterns (`giveaway`, `airdrop`, `signals`, `pump`, `telegram`, etc.)
- **Bot and duplicate removal:** normalizing repetitive templates (replacing `@user` and numbers), filtering out abnormal high-volume accounts (`> 500` tweets), and dropping exact duplicates on the cleaned text
- **Numeric/price masking:** replacing price/amount expressions with the `<PRICE>` token
- **Continuous window selection:** filtering to `2021-01-01` – `2022-06-30` (`tweets_continuous_2021-01_2022-06.parquet`), yielding **6,443,253 tweets** (out of **6,682,567** in `tweets_clean.parquet`) across **546 out of 546 days**

---

## 4. `visualize` Module (Coverage Verification, Continuity, and Descriptive Report)
- Checking monthly and daily distributions, identifying missing days, and finding continuous gap-free intervals
- Generating the statistical and qualitative report in `raports.txt` for `tweets_continuous_2021-01_2022-06.parquet`:
  - **Date range:** `2021-01-01 00:00:03` → `2022-06-30 23:59:55` (546 calendar days)
  - **Total tweets:** `6,443,253`
  - **Missing days:** `0` (546 / 546 days with data)
  - **Daily max:** `47,380` tweets (`2021-05-13`)
  - **Daily min:** `4,931` tweets (`2021-04-04`)
  - **Daily average:** `11,800.83` tweets
  - **Monthly sample:** 3 sampled tweets per month across `2021-01` – `2022-06`