# Transforms millions of tweets from a Parquet file into a daily table
# with one row per day (day), aggregated text (daily_doc),
# daily tweet count (n_tweets), and a strictly chronological is_train split column.

from pathlib import Path
import pandas as pd
import polars as pl


def load_daily_corpus(
    parquet_path: str | Path,
    text_col: str = "clean",
    ts_col: str = "ts",
    train_end_date: str = "2021-12-31",
) -> pd.DataFrame:
    """Load cleaned tweets and aggregate them chronologically by day."""

    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pl.read_parquet(
        parquet_path,
        columns=[ts_col, text_col]
    ).drop_nulls([ts_col, text_col])

    df = df.with_columns(
        pl.col(ts_col).dt.date().alias("day"),
        pl.col(text_col).cast(pl.Utf8).str.strip_chars().alias("doc_part"),
    ).filter(pl.col("doc_part").str.len_chars() > 0)

    daily = (
        df.group_by("day")
        .agg([
            pl.len().alias("n_tweets"),
            pl.col("doc_part").str.join(" ").alias("daily_doc"),
        ])
        .sort("day")
        .to_pandas()
    )

    daily["day"] = pd.to_datetime(daily["day"])
    cutoff = pd.Timestamp(train_end_date)
    daily["is_train"] = daily["day"] <= cutoff

    if daily["is_train"].sum() == 0 or (~daily["is_train"]).sum() == 0:
        raise ValueError(
            f"Chronological split at '{train_end_date}' resulted in an empty train or test split. "
            "Check the dataset date range."
        )

    return daily.reset_index(drop=True)


def display_daily_samples(daily: pd.DataFrame, n: int = 5):
    """Print aggregated text samples for the first n days."""

    for _, row in daily.head(n).iterrows():
        print(f"\nDATE: {row['day'].date()}")
        print(f"NUMBER OF TWEETS: {row['n_tweets']}")
        print(f"IS TRAIN: {row['is_train']}")
        print("-" * 100)
        print(row["daily_doc"][:2000])
        print("=" * 100)


def main():
    project_root = Path(__file__).resolve().parents[2]
    parquet_path = project_root / "data" / "tweets_continuous_2021-01_2022-06.parquet"

    daily = load_daily_corpus(
        parquet_path=parquet_path,
        train_end_date="2021-12-31",
    )

    print(f"Total aggregated days: {len(daily)}")
    display_daily_samples(daily, n=5)


if __name__ == "__main__":
    main()