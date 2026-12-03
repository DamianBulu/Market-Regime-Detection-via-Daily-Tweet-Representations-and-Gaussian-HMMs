# Loads tweets_continuous_2021-01_2022-06.parquet using Polars, ensures chronological ordering on ts, computes summary statistics
# (date span, total tweets, calendar vs. active/missing days, min/max/average daily tweet counts), samples up to 3 cleaned tweets
# (clean, falling back to text) per month (YYYY-MM), and writes the formatted report to raports.txt.

from pathlib import Path
import polars as pl

PROJECT_ROOT = (
    Path(__file__).resolve().parents[4]
    if len(Path(__file__).resolve().parents) >= 5
    else Path(".")
)
SRC_PARQUET = PROJECT_ROOT / "data" / "tweets_continuous_2021-01_2022-06.parquet"
OUT_REPORT = (
    PROJECT_ROOT / "src" / "exploratory_data_analysis" / "visualize_final_dataset" / "raports.txt"
)


def format_clean_text(text: str | None) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split())


def generate_report(
    src_parquet: Path = SRC_PARQUET,
    out_report: Path = OUT_REPORT,
    seed: int = 42,
) -> Path:
    df = pl.read_parquet(src_parquet)

    # Ensure a `ts` datetime column exists and sort chronologically
    if "ts" not in df.columns and "date" in df.columns:
        df = df.with_columns(
            pl.col("date")
            .cast(pl.Utf8)
            .str.slice(0, 19)
            .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False)
            .alias("ts")
        )

    df = df.drop_nulls(["ts"]).sort("ts")

    total_tweets = len(df)
    min_ts = df["ts"].min()
    max_ts = df["ts"].max()

    start_day = min_ts.date()
    end_day = max_ts.date()

    # Full calendar day range between first and last timestamp
    all_days = pl.date_range(start_day, end_day, interval="1d", eager=True)
    total_calendar_days = len(all_days)

    daily_counts = (
        df.group_by(pl.col("ts").dt.date().alias("day"))
        .len(name="n_tweets")
        .sort("day")
    )

    days_with_tweets = len(daily_counts)
    missing_days_count = total_calendar_days - days_with_tweets

    max_row = daily_counts.sort("n_tweets", descending=True).row(0, named=True)
    min_row = daily_counts.sort("n_tweets", descending=False).row(0, named=True)
    avg_tweets_per_day = total_tweets / total_calendar_days if total_calendar_days > 0 else 0.0

    # Prefer `clean` text column, falling back to `text`
    text_col = "clean" if "clean" in df.columns else "text"

    df_with_month = df.with_columns(pl.col("ts").dt.strftime("%Y-%m").alias("year_month"))
    months = df_with_month["year_month"].unique(maintain_order=True).to_list()

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("DATASET REPORT: tweets_continuous_2021-01_2022-06.parquet")
    lines.append("=" * 72)
    lines.append(f"Source file               : {src_parquet}")
    lines.append(f"Start timestamp           : {min_ts}")
    lines.append(f"End timestamp             : {max_ts}")
    lines.append(f"Total tweets              : {total_tweets:,}")
    lines.append(f"Calendar days (span)      : {total_calendar_days}")
    lines.append(f"Days with tweets          : {days_with_tweets}")
    lines.append(f"Days missing tweets       : {missing_days_count}")
    lines.append(
        f"Max tweets in a single day: {max_row['n_tweets']:,} (date: {max_row['day']})"
    )
    lines.append(
        f"Min tweets in a single day: {min_row['n_tweets']:,} (date: {min_row['day']})"
    )
    lines.append(f"Average tweets / day      : {avg_tweets_per_day:,.2f}")
    lines.append("")
    lines.append("=" * 72)
    lines.append("SAMPLE: UP TO 3 TWEETS PER MONTH")
    lines.append("=" * 72)

    for idx_m, ym in enumerate(months, start=1):
        month_df = df_with_month.filter(pl.col("year_month") == ym)
        n_available = len(month_df)
        k = min(3, n_available)
        sampled = month_df.sample(n=k, seed=seed + idx_m).sort("ts")

        lines.append("")
        lines.append(f"--- Month {ym} (total tweets in month: {n_available:,}; shown: {k}) ---")
        for i, row in enumerate(sampled.iter_rows(named=True), start=1):
            ts_str = str(row["ts"])
            user_str = format_clean_text(row.get("username"))
            txt_str = format_clean_text(row.get(text_col))
            user_part = f" @{user_str}" if user_str else ""
            lines.append(f"  [{i}] ({ts_str}){user_part}: {txt_str}")

    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_report


if __name__ == "__main__":
    saved_path = generate_report()
    print(f"Report saved to: {saved_path}")