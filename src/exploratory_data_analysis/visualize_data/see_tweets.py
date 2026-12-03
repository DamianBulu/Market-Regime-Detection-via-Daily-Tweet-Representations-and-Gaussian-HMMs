# Loads tweets_2021_2023.parquet with pandas, parses UTC timestamps, drops missing date/text rows, sorts chronologically,
# prints total count and date range, splits the time span into 56 equal bins, and samples one random tweet (seed=42) with whitespace normalized
# from each non-empty bin.

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "tweets_2021_2023.parquet"

df = pd.read_parquet(DATA_PATH)
df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
df = df.dropna(subset=["date", "text"]).sort_values("date").reset_index(drop=True)

print(f"{len(df):,} tweets, {df['date'].min():%Y-%m-%d} -> {df['date'].max():%Y-%m-%d}\n")

N = 56
rng = np.random.default_rng(42)

# Split the time span into N equal bins and sample one random tweet from each
edges = pd.date_range(df["date"].min(), df["date"].max(), periods=N + 1)
bounds = np.searchsorted(df["date"].values, edges.values)

for lo, hi in zip(bounds[:-1], bounds[1:]):
    if hi <= lo:
        continue  # Skip empty bin
    r = df.iloc[rng.integers(lo, hi)]
    text = " ".join(str(r["text"]).split())
    print(f"[{r['date']:%Y-%m-%d %H:%M:%S}] {text}\n")