# This script loads the date column from tweets_2021_2023.parquet, converts it to UTC timestamps, prints monthly tweet counts (YYYY-MM),
# and outputs daily tweet counts (YYYY-MM-DD) starting from 2022-06-15 to inspect coverage gaps in the second half of 2022.

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "tweets_2021_2023.parquet"

df = pd.read_parquet(DATA_PATH, columns=["date"])
df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")

print(df.groupby(df["date"].dt.strftime("%Y-%m")).size().to_string())
print("\nDaily tweet counts from 2022-06-15:")
x = df[df["date"] >= "2022-06-15"]
print(x.groupby(x["date"].dt.strftime("%Y-%m-%d")).size().to_string())