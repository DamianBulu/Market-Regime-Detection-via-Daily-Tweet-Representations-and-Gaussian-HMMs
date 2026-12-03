
# Derives 7-day forward return BTC price regimes (-1 Bear, 0 Lateral, +1 Bull at a ±3% threshold) via build_price_regimes, 
# aligns them with decoded HMM states (daily_states_K3_vol0_ema3_diag_reg1e-02.parquet), finds a one-to-one state-to-regime 
# mapping on the training split using the Hungarian algorithm (map_hmm_states_to_regimes), prints per-state price/return summaries plus train/test accuracy, 
# Adjusted Rand Index, confusion matrices, and classification reports, and optionally saves the aligned table to btc_regime_alignment.parquet.


import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_price_regimes(
    price_df: pd.DataFrame,
    date_col: str = "day",
    close_col: str = "close",
    horizon_days: int = 7,
    threshold: float = 0.03,
) -> pd.DataFrame:
    """
    Calculate true BTC price regimes using returns over `horizon_days`:
      -1 = Bear (return <= -threshold)
       0 = Lateral (-threshold < return < threshold)
      +1 = Bull (return >= threshold)
    """
    df = price_df[[date_col, close_col]].copy()
    df["day"] = pd.to_datetime(df[date_col]).dt.normalize()
    df["close"] = df[close_col].astype(float)
    df = df.sort_values("day").drop_duplicates("day").reset_index(drop=True)

    df["daily_ret"] = df["close"].pct_change().fillna(0.0)
    fwd_ret = df["close"].shift(-horizon_days) / df["close"] - 1.0
    df["regime_ret"] = fwd_ret.fillna(df["daily_ret"].rolling(horizon_days, min_periods=1).sum())

    conditions = [
        df["regime_ret"] <= -threshold,
        df["regime_ret"] >= threshold,
    ]
    choices = [-1, 1]
    df["true_regime"] = np.select(conditions, choices, default=0)
    return df[["day", "close", "daily_ret", "regime_ret", "true_regime"]]


def map_hmm_states_to_regimes(
    hmm_states_train: np.ndarray,
    true_regimes_train: np.ndarray,
    n_states: int = 3,
) -> dict[int, int]:
    """
    Find a one-to-one mapping between HMM states {0, 1, 2} and regimes {-1, 0, 1}
    by maximizing overlap on the training set (Hungarian algorithm).
    """
    regime_labels = [-1, 0, 1]
    cost_matrix = np.zeros((n_states, len(regime_labels)), dtype=float)

    for s in range(n_states):
        mask = hmm_states_train == s
        for j, reg in enumerate(regime_labels):
            matches = np.sum(true_regimes_train[mask] == reg)
            cost_matrix[s, j] = -float(matches)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    mapping: dict[int, int] = {}
    for r, c in zip(row_ind, col_ind):
        mapping[int(r)] = regime_labels[int(c)]
    return mapping


def evaluate_alignment(
    states_parquet: Path,
    price_path: Path,
    out_parquet: Path | None = None,
    date_col: str = "day",
    close_col: str = "close",
    horizon_days: int = 7,
    threshold: float = 0.03,
) -> pd.DataFrame:
    states_df = pd.read_parquet(states_parquet)
    states_df["day"] = pd.to_datetime(states_df["day"]).dt.normalize()

    if price_path.suffix == ".parquet":
        price_raw = pd.read_parquet(price_path)
    else:
        price_raw = pd.read_csv(price_path)

    reg_df = build_price_regimes(
        price_raw,
        date_col=date_col,
        close_col=close_col,
        horizon_days=horizon_days,
        threshold=threshold,
    )

    # Avoid duplicate columns if states_df already contains close/daily_ret.
    states_clean = states_df.drop(columns=[c for c in ["close", "daily_ret"] if c in states_df.columns])

    merged = (
        pd.merge(states_clean, reg_df, on="day", how="inner")
        .sort_values("day")
        .reset_index(drop=True)
    )
    if merged.empty:
        raise ValueError("No matching dates found between the HMM states and BTC prices.")

    train_mask = merged["is_train"].to_numpy(dtype=bool)
    hmm_all = merged["hmm_state"].to_numpy(dtype=int)
    true_all = merged["true_regime"].to_numpy(dtype=int)

    state_to_regime = map_hmm_states_to_regimes(hmm_all[train_mask], true_all[train_mask], n_states=3)
    regime_names = {-1: "Bear", 0: "Lateral", 1: "Bull"}

    merged["pred_regime"] = np.array([state_to_regime[int(s)] for s in hmm_all], dtype=int)
    merged["pred_regime_name"] = merged["pred_regime"].map(regime_names)
    merged["true_regime_name"] = merged["true_regime"].map(regime_names)

    print("HMM state -> price regime mapping (learned on train):", state_to_regime)
    print("\n--- BTC price statistics per HMM state (all days) ---")
    summary = merged.groupby("hmm_state").agg(
        n_days=("day", "count"),
        mapped_regime=("pred_regime_name", "first"),
        mean_daily_ret_pct=("daily_ret", lambda x: round(float(x.mean() * 100), 3)),
        mean_horizon_ret_pct=("regime_ret", lambda x: round(float(x.mean() * 100), 2)),
        mean_close=("close", lambda x: round(float(x.mean()), 1)),
    )
    print(summary)

    for split_name, mask in [("TRAIN", train_mask), ("TEST", ~train_mask)]:
        y_true = true_all[mask]
        y_pred = merged["pred_regime"].to_numpy(dtype=int)[mask]
        acc = accuracy_score(y_true, y_pred)
        ari = adjusted_rand_score(y_true, y_pred)
        print(f"\n=== {split_name} evaluation ({mask.sum()} days) ===")
        print(f"Accuracy: {acc:.3f} | Adjusted Rand Index (ARI): {ari:.3f}")
        print("Confusion matrix [rows=true (-1,0,1), columns=predicted (-1,0,1)]:")
        print(confusion_matrix(y_true, y_pred, labels=[-1, 0, 1]))
        print(
            classification_report(
                y_true,
                y_pred,
                labels=[-1, 0, 1],
                target_names=["Bear", "Lateral", "Bull"],
                zero_division=0,
            )
        )

    if out_parquet is not None:
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(out_parquet, index=False)
        print(f"\nSaved aligned table to: {out_parquet}")

    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the alignment between decoded HMM states and BTC price regimes."
    )
    parser.add_argument(
        "--states",
        type=Path,
        default=PROJECT_ROOT / "data" / "models" / "daily_states_K3_vol0_ema3_diag_reg1e-02.parquet",
        help="Path to the decoded HMM states parquet file.",
    )
    parser.add_argument(
        "--prices",
        type=Path,
        default=PROJECT_ROOT / "data" / "btc_daily_price.parquet",
        help="Path to the BTC prices parquet or CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "models" / "btc_regime_alignment.parquet",
        help="Path where the aligned output parquet file will be saved.",
    )
    args = parser.parse_args()

    evaluate_alignment(
        states_parquet=args.states,
        price_path=args.prices,
        out_parquet=args.output,
        date_col="day",
        close_col="close",
        horizon_days=7,
        threshold=0.03,
    )


if __name__ == "__main__":
    main()