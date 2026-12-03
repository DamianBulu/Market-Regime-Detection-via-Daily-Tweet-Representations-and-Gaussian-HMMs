# Trains a 3-state diagonal-covariance CustomGaussianHMM (reg_covar=1e-2, 3-day EMA, no volume features) on daily_tfidf_svd_8d.npz across 30 random restarts
# (train_best_model), filters out degenerate runs (< 10 train or < 5 test days per state), selects the model with the highest test log-likelihood,
# decodes full-sequence hidden states, and saves the fitted parameters (pi, A, means, covars, log-likelihoods, training history) to
# best_ghmm_K3_vol0_ema3_diag_reg1e-02.npz along with decoded daily states (daily_states_K3_vol0_ema3_diag_reg1e-02.parquet) in data/models/.

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.custom_ghmm import CustomGaussianHMM, prepare_daily_observation_vectors


def train_best_model(
    npz_path: Path,
    n_states: int = 3,
    add_volume: bool = False,
    ema_span: int | None = 3,
    cov_type: str = "diag",
    reg_covar: float = 1e-2,
    n_restarts: int = 30,
):
    X, days, n_tweets, is_train, feat_names = prepare_daily_observation_vectors(
        npz_path=npz_path,
        add_volume_features=add_volume,
        ema_span=ema_span,
    )
    X_train = X[is_train]
    X_test = X[~is_train]

    best_model = None
    best_ll_test = -np.inf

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

        # Require all states to be populated and non-degenerate on both train and test
        if (tr_counts < 10).any() or (te_counts < 5).any():
            continue

        ll_test = model.score(X_test)
        if ll_test > best_ll_test:
            best_ll_test = ll_test
            best_model = model

    if best_model is None or best_model.params_ is None:
        raise RuntimeError("No valid run found without state collapse on train/test.")

    all_states = best_model.predict(X)
    return best_model, all_states, days, n_tweets, is_train, feat_names, X


def main() -> None:
    npz_path = PROJECT_ROOT / "data" / "representation" / "daily_tfidf_svd_8d.npz"
    out_dir = PROJECT_ROOT / "data" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    config_name = "K3_vol0_ema3_diag_reg1e-02"
    model, all_states, days, n_tweets, is_train, feat_names, X = train_best_model(
        npz_path=npz_path,
        n_states=3,
        add_volume=False,
        ema_span=3,
        cov_type="diag",
        reg_covar=1e-2,
        n_restarts=30,
    )

    params = model.params_
    model_path = out_dir / f"best_ghmm_{config_name}.npz"
    np.savez_compressed(
        model_path,
        config_name=config_name,
        feature_names=np.array(feat_names, dtype=object),
        pi=params.pi,
        A=params.A,
        means=params.means,
        covars=params.covars,
        ll_train=model.score(X[is_train]),
        ll_test=model.score(X[~is_train]),
        history=np.array(model.log_likelihood_history_),
    )

    preds_df = pd.DataFrame(
        {
            "day": pd.to_datetime(days),
            "is_train": is_train,
            "n_tweets": n_tweets.astype(int),
            "hmm_state": all_states.astype(int),
        }
    )
    preds_path = out_dir / f"daily_states_{config_name}.parquet"
    preds_df.to_parquet(preds_path, index=False)

    print(f"Saved model : {model_path}")
    print(f"Saved states: {preds_path}")
    print("Train counts:", np.bincount(all_states[is_train], minlength=3).tolist())
    print("Test counts :", np.bincount(all_states[~is_train], minlength=3).tolist())
    print("Transition matrix A:\n", np.round(params.A, 3))


if __name__ == "__main__":
    main()