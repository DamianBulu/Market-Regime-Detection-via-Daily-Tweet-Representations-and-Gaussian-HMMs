# Runs a grid search (run_grid) over daily_tfidf_svd_8d.npz across volume feature flags ([False, True]), EMA spans ([None, 2, 3, 5]),
# covariance types (["diag", "full"]), and covariance regularizations ([1e-4, 1e-2]) for a 3-state CustomGaussianHMM.
# For each configuration (evaluate_candidate), it tests 15 random seeds, penalizes state collapse (< 5% minimum share per state on train or test),
# ranks candidates by a combined log-likelihood and state-balance objective, logs transition dynamics (test_switches, max_diag_A) and state counts
# into ghmm_experiments.csv, and prints the top 10 configurations.

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.custom_ghmm import CustomGaussianHMM, prepare_daily_observation_vectors


@dataclass
class ExperimentResult:
    name: str
    n_states: int
    add_volume: bool
    ema_span: int | None
    cov_type: str
    reg_covar: float
    ll_train_per_day: float
    ll_test_per_day: float
    train_unique_states: int
    test_unique_states: int
    train_min_share: float
    test_min_share: float
    test_switches: int
    max_diag_A: float
    train_counts: str
    test_counts: str
    score_rank_metric: float


def count_switches(states: np.ndarray) -> int:
    if len(states) <= 1:
        return 0
    return int(np.sum(states[1:] != states[:-1]))


def evaluate_candidate(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_states: int,
    cov_type: str,
    reg_covar: float,
    n_restarts: int = 15,
) -> tuple[CustomGaussianHMM | None, np.ndarray, np.ndarray, float, float]:
    """
    Run multiple random initializations for a configuration and select the model with the best
    trade-off between training log-likelihood and state diversity on train + test.
    """
    best_model = None
    best_train_states = np.array([], dtype=int)
    best_test_states = np.array([], dtype=int)
    best_ll_train = -np.inf
    best_ll_test = -np.inf
    best_obj = -np.inf

    for seed in range(n_restarts):
        model = CustomGaussianHMM(
            n_states=n_states,
            n_iter=150,
            tol=1e-4,
            reg_covar=reg_covar,
            cov_type=cov_type,
            seed=seed,
        ).fit(X_train)

        tr_states = model.predict(X_train)
        te_states = model.predict(X_test)

        tr_counts = np.bincount(tr_states, minlength=n_states)
        te_counts = np.bincount(te_states, minlength=n_states)

        tr_min_share = tr_counts.min() / max(len(tr_states), 1)
        te_min_share = te_counts.min() / max(len(te_states), 1)

        ll_tr_day = model.score(X_train) / len(X_train)
        ll_te_day = model.score(X_test) / len(X_test)

        # Strongly penalize models that collapse into too few states on train or test
        collapse_penalty = 0.0
        if np.count_nonzero(tr_counts > 0) < n_states or tr_min_share < 0.05:
            collapse_penalty -= 50.0
        if np.count_nonzero(te_counts > 0) < n_states or te_min_share < 0.05:
            collapse_penalty -= 50.0

        # Favor reasonable state balance across train and test alongside good log-likelihood
        balance_bonus = 2.0 * min(tr_min_share, te_min_share)
        obj = ll_tr_day + 0.5 * ll_te_day + balance_bonus + collapse_penalty

        if obj > best_obj:
            best_obj = obj
            best_model = model
            best_train_states = tr_states
            best_test_states = te_states
            best_ll_train = ll_tr_day
            best_ll_test = ll_te_day

    return best_model, best_train_states, best_test_states, best_ll_train, best_ll_test


def run_grid(
    npz_path: Path,
    out_csv: Path,
    n_restarts: int = 15,
) -> pd.DataFrame:
    n_states_list = [3]
    add_volume_list = [False, True]
    ema_spans = [None, 2, 3, 5]
    cov_types = ["diag", "full"]
    reg_covars = [1e-4, 1e-2]

    results: list[ExperimentResult] = []

    for n_states, add_vol, ema, cov_type, reg_cov in product(
        n_states_list, add_volume_list, ema_spans, cov_types, reg_covars
    ):
        X, _, _, is_train, _ = prepare_daily_observation_vectors(
            npz_path=npz_path,
            add_volume_features=add_vol,
            ema_span=ema,
        )
        X_train = X[is_train]
        X_test = X[~is_train]

        model, tr_states, te_states, ll_tr_day, ll_te_day = evaluate_candidate(
            X_train=X_train,
            X_test=X_test,
            n_states=n_states,
            cov_type=cov_type,
            reg_covar=reg_cov,
            n_restarts=n_restarts,
        )

        tr_counts = np.bincount(tr_states, minlength=n_states)
        te_counts = np.bincount(te_states, minlength=n_states)

        tr_min_share = float(tr_counts.min() / len(tr_states))
        te_min_share = float(te_counts.min() / len(te_states))
        switches = count_switches(te_states)
        max_diag = float(np.max(np.diag(model.params_.A))) if model and model.params_ else 0.0

        # Ranking metric for sorting non-collapsed configurations
        valid = (tr_min_share >= 0.05) and (te_min_share >= 0.05)
        rank_metric = (ll_tr_day + 0.5 * ll_te_day + min(tr_min_share, te_min_share)) - (
            100.0 if not valid else 0.0
        )

        exp_name = (
            f"K{n_states}_vol{int(add_vol)}_ema{ema if ema is not None else 0}"
            f"_{cov_type}_reg{reg_cov:.0e}"
        )

        results.append(
            ExperimentResult(
                name=exp_name,
                n_states=n_states,
                add_volume=add_vol,
                ema_span=ema,
                cov_type=cov_type,
                reg_covar=reg_cov,
                ll_train_per_day=round(ll_tr_day, 4),
                ll_test_per_day=round(ll_te_day, 4),
                train_unique_states=int(np.count_nonzero(tr_counts > 0)),
                test_unique_states=int(np.count_nonzero(te_counts > 0)),
                train_min_share=round(tr_min_share, 3),
                test_min_share=round(te_min_share, 3),
                test_switches=switches,
                max_diag_A=round(max_diag, 3),
                train_counts=str(tr_counts.tolist()),
                test_counts=str(te_counts.tolist()),
                score_rank_metric=round(rank_metric, 4),
            )
        )

    df_res = pd.DataFrame([asdict(r) for r in results]).sort_values(
        by="score_rank_metric", ascending=False
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_csv, index=False)
    return df_res


def main() -> None:
    npz_path = PROJECT_ROOT / "data" / "representation" / "daily_tfidf_svd_8d.npz"
    out_csv = PROJECT_ROOT / "data" / "representation" / "ghmm_experiments.csv"

    df_res = run_grid(npz_path=npz_path, out_csv=out_csv, n_restarts=15)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print("\nTop 10 configurations ranked by utility (no test collapse):")
    print(
        df_res[
            [
                "name",
                "ll_train_per_day",
                "ll_test_per_day",
                "train_counts",
                "test_counts",
                "test_switches",
                "max_diag_A",
            ]
        ].head(10)
    )
    print(f"\nAll results saved to: {out_csv}")


if __name__ == "__main__":
    main()