# Polars: Fast Python DataFrame library (Rust-backed) for tabular processing and Parquet files.

# What it does: Parses timestamps (ts), removes URLs/leading @mentions, filters spam/retweets/short/mojibake tweets, drops bot templates (> 5),
# high-volume accounts (> 500), and duplicates, masks prices with <PRICE>, sorts by time, and saves tweets_clean.parquet.

# Output: Prints tweet counts at each cleaning step, the saved file path, and 20 random sample tweets (seed=1) with timestamps.

from pathlib import Path
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC = PROJECT_ROOT / "data" / "tweets_2021_2023.parquet"
OUT = PROJECT_ROOT / "data" / "tweets_clean.parquet"

df = pl.read_parquet(SRC).drop_nulls(["date", "text"])
print("Start:", f"{len(df):,}")

# 1) Parse timestamp and clean text by removing URLs and leading @mentions
df = df.with_columns(
    pl.col("date")
    .str.slice(0, 19)
    .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False)
    .alias("ts"),
    pl.col("text")
    .str.replace_all(r"https?://\S+", "")
    .str.replace(r"^(?:@\w+\s*)+", "")
    .str.strip_chars()
    .alias("clean"),
).drop_nulls("ts")

# 2) Compute text features for rule-based filtering
df = df.with_columns(
    pl.col("clean").str.len_chars().alias("n_chars"),
    pl.col("clean").str.count_matches(r"\S+").alias("n_words"),
    pl.col("clean").str.count_matches(r"#\w+").alias("n_hash"),
    pl.col("clean").str.count_matches(r"\$[A-Za-z]{2,6}\b").alias("n_cash"),
    pl.col("clean").str.count_matches(r"@\w+").alias("n_ment"),
    pl.col("clean").str.count_matches(r"[^\x00-\x7F]").alias("n_nonascii"),
)

SPAM = (
    r"(?i)giveaway|airdrop|free\s+(?:btc|bitcoin|crypto)|follow\s+(?:me|us)|retweet|"
    r"referral|sign\s?up|join\s+(?:our|the|us)|telegram|whatsapp|discord|click\s+here|"
    r"promo|bonus|profit|signals?\b|pump|100x|guaranteed|earn\s|make\s?money|affiliate|"
    r"coinhunt|vault at this location|latest block|price index|price alert|"
    r"daily crypto|presale|whitelist|\bico\b|nft\s+mint|giving\s+away"
)

# 3) Apply rule-based filters
df = df.filter(
    ~pl.col("text").str.starts_with("RT @"),
    pl.col("n_words") >= 8,
    pl.col("n_hash") <= 3,
    pl.col("n_cash") <= 2,
    pl.col("n_ment") <= 2,
    pl.col("n_nonascii") / pl.col("n_chars") < 0.1,
    ~pl.col("clean").str.contains(r"[ðÂÃâ]"),  # Corrupted text (mojibake)
    ~pl.col("clean").str.contains(SPAM),
)
print("After rules:", f"{len(df):,}")

# 4) Remove repeated bot templates (same text structure with different numbers/mentions)
df = df.with_columns(
    pl.col("clean")
    .str.to_lowercase()
    .str.replace_all(r"@\w+", "@u")
    .str.replace_all(r"\d+(?:[.,]\d+)*", "0")
    .hash()
    .alias("tmpl")
)
df = df.filter(pl.len().over("tmpl") <= 5)
print("After templates:", f"{len(df):,}")

# 5) Filter out high-volume bot/spam accounts
df = df.filter(pl.len().over("username") <= 500)
print("After bot accounts:", f"{len(df):,}")

# 6) Drop exact duplicates
df = df.unique(subset="clean", keep="first", maintain_order=True)
print("After deduplication:", f"{len(df):,}")

# 7) Mask price mentions with <PRICE>
df = df.with_columns(
    pl.col("clean")
    .str.replace_all(r"\$\s?\d[\d,\.]*(?:\s?(?:[kKmMbB]|million|billion|trillion)\b)?", "<PRICE>")
    .str.replace_all(r"\b\d+(?:\.\d+)?\s?[kK]\b", "<PRICE>")
)

# 8) Sort chronologically and save cleaned dataset
df = df.sort("ts").select(["ts", "username", "clean", "text"])
OUT.parent.mkdir(parents=True, exist_ok=True)
df.write_parquet(OUT)
print("Saved:", OUT)

# 9) Quick sample inspection
for r in df.sample(20, seed=1).iter_rows(named=True):
    print(f"[{r['ts']}] {r['clean']}\n")