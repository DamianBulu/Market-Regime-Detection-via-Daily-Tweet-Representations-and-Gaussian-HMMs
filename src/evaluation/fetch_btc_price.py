# Downloads daily BTC-USD closing prices via yfinance covering the date range in
# daily_states_K3_vol0_ema3_diag_reg1e-02.parquet (_extract_close_series handles both flat and MultiIndex columns),
# aligns them onto the decoded state days (filling any missing dates via forward/backward fill), computes daily percentage returns (daily_ret),
# and saves the resulting dataset to data/btc_daily_price.parquet.

from pathlib import Path
import sys
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _extract_close_series(df: pd.DataFrame) -> pd.Series:
    """Extract the Close series cleanly regardless of yfinance MultiIndex column structure."""
    if isinstance(df.columns, pd.MultiIndex):
        if ("Close", "BTC-USD") in df.columns:
            s = df[("Close", "BTC-USD")]
        elif "Close" in df.columns.get_level_values(0):
            s = df["Close"].iloc[:, 0]
        else:
            raise KeyError("Could not find the Close column in the yfinance response.")
    else:
        col = "Close" if "Close" in df.columns else "Adj Close"
        s = df[col]
    return s.astype(float)


def fetch_btc_daily_prices(
    states_parquet: Path,
    out_parquet: Path,
    ticker: str = "BTC-USD",
) -> pd.DataFrame:
    states_df = pd.read_parquet(states_parquet)
    states_df["day"] = pd.to_datetime(states_df["day"]).dt.normalize()
    states_df = states_df.sort_values("day").drop_duplicates("day").reset_index(drop=True)

    start_date = (states_df["day"].min() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    # In yfinance, `end` is exclusive, so add 2 days past the final target date
    end_date = (states_df["day"].max() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    raw = yf.download(
        tickers=ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker} between {start_date} and {end_date}.")

    close_s = _extract_close_series(raw)
    price_df = pd.DataFrame({
        "day": pd.to_datetime(close_s.index).tz_localize(None).normalize(),
        "close": close_s.to_numpy(),
    }).dropna(subset=["close"]).sort_values("day").drop_duplicates("day").reset_index(drop=True)

    # Align strictly to the days present in the corpus
    aligned = pd.merge(
        states_df[["day", "is_train", "hmm_state"]],
        price_df,
        on="day",
        how="left",
    )

    missing_days = int(aligned["close"].isna().sum())
    if missing_days > 0:
        print(f"Warning: {missing_days} days missing from yfinance; applying forward-fill/back-fill.")
        aligned["close"] = aligned["close"].ffill().bfill()

    aligned["daily_ret"] = aligned["close"].pct_change().fillna(0.0)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    aligned.to_parquet(out_parquet, index=False)
    return aligned


def main() -> None:
    states_parquet = PROJECT_ROOT / "data" / "models" / "daily_states_K3_vol0_ema3_diag_reg1e-02.parquet"
    out_parquet = PROJECT_ROOT / "data" / "btc_daily_price.parquet"

    df = fetch_btc_daily_prices(states_parquet=states_parquet, out_parquet=out_parquet)
    print(f"Saved aligned BTC prices: {out_parquet} ({len(df)} days)")
    print(f"Date range: {df['day'].min().date()} -> {df['day'].max().date()}")
    print(f"Min / max close price: {df['close'].min():.2f} / {df['close'].max():.2f} USD")
    print(df.head(5))


if __name__ == "__main__":
    main()