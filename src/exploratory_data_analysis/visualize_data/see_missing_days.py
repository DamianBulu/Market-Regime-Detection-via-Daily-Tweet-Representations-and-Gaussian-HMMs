
# Loads ts from tweets_clean.parquet with Polars to aggregate daily tweet counts, converts to pandas to build a full daily date range, 
# reports total and monthly missing days, and prints the top 5 longest uninterrupted continuous day streaks without gaps.


import polars as pl
import pandas as pd

df = pl.read_parquet(r"F:\University\Year3\NLP\HHM_MR\data\tweets_clean.parquet", columns=["ts"])
daily = (df.group_by(pl.col("ts").dt.date().alias("day")).len().sort("day").to_pandas())
daily["day"] = pd.to_datetime(daily["day"])

full = pd.date_range(daily["day"].min(), daily["day"].max(), freq="D")
missing = full.difference(daily["day"])
print(f"Zile lipsă: {len(missing)} din {len(full)}\n")

m = pd.Series(1, index=missing).groupby(missing.strftime("%Y-%m")).sum()
print("Zile lipsă pe lună:")
print(m.to_string())

# intervale continue (fără goluri), cele mai lungi
s = pd.Series(full.isin(daily["day"]), index=full)
grp = (s != s.shift()).cumsum()
runs = s[s].groupby(grp[s]).apply(lambda x: (x.index[0].date(), x.index[-1].date(), len(x)))
print("\nCele mai lungi intervale continue:")
for a, b, n in sorted(runs, key=lambda r: -r[2])[:5]:
    print(f"{a} → {b}  ({n} zile)")