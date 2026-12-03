
# Filters tweets_clean.parquet in Polars to the longest uninterrupted window (2021-01-01 to 2022-06-30, 546 consecutive days with no gaps,
# keeping HMM transitions unbroken), unescapes HTML entities (&amp;, &lt;, &gt;), sorts by ts, checks day coverage,
# and saves tweets_continuous_2021-01_2022-06.parquet.

from pathlib import Path
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC = PROJECT_ROOT / "data" / "tweets_clean.parquet"
OUT = PROJECT_ROOT / "data" / "tweets_continuous_2021-01_2022-06.parquet"

df = pl.read_parquet(SRC)
print("Total before:", f"{len(df):,}")

df = (
    df.filter(
        (pl.col("ts") >= pl.datetime(2021, 1, 1))
        & (pl.col("ts") < pl.datetime(2022, 7, 1))
    )
    .with_columns(
        pl.col("clean")
        .str.replace_all("&amp;", "&")
        .str.replace_all("&lt;", "<")
        .str.replace_all("&gt;", ">")
    )
    .sort("ts")
)

print("In window:", f"{len(df):,}")
print("First timestamp:", df["ts"].min(), "| Last timestamp:", df["ts"].max())

# Check coverage: unique days with data vs. total calendar days
n_days = df.select(pl.col("ts").dt.date().n_unique()).item()
print("Days with data:", n_days, "out of 546")

OUT.parent.mkdir(parents=True, exist_ok=True)
df.write_parquet(OUT)
print("Saved:", OUT)