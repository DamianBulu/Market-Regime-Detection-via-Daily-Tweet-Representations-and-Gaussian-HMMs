
# Loads the ts column from tweets_clean.parquet using Polars, aggregates tweet counts per calendar day (day) sorted chronologically,
# prints summary statistics of daily volumes (describe()), and displays low-volume days with fewer than 1,000 tweets (len < 1000).


from pathlib import Path
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "tweets_clean.parquet"

df = pl.read_parquet(DATA_PATH, columns=["ts"])
daily = df.group_by(pl.col("ts").dt.date().alias("day")).len().sort("day")
print(daily.describe())
print(daily.filter(pl.col("len") < 1000))