# Sweeps over PCA component counts ([8, 16, 24, 32, 50]), saving daily_w2v_pca_{k}d representations, fitting a 3-state CustomGaussianHMM
# across 20 random restarts per dimension (filtering out state-collapse models and selecting the best test log-likelihood), mapping states to BTC price regimes,
# and saving evaluation metrics (explained_var_pct, per-day log-likelihood, state counts, accuracy, and ARI on train/test) to pca_dimension_sweep.csv.

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, adjusted_rand_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.representation.daily_corpus import load_daily_corpus
from src.representation.tfidf_tsvd.build_tfidf_svd import save_representations
from src.representation.word_embeddings_pca.w2v_pca import compute_w2v_pca
from src.models.custom_ghmm import CustomGaussianHMM, prepare_daily_observation_vectors
from src.evaluation.evaluate_btc_regimes import build_price_regimes, map_hmm_states_to_regimes


def run_pca_sweep(
    component_list: list[int] = [8, 16, 24, 32, 50],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 3,
    sg: int = 1,
    ema_span: int = 3,
    reg_covar: float = 1e-2,
    n_restarts: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    input_parquet = PROJECT_ROOT / "data" / "tweets_continuous_2021-01_2022-06.parquet"
    rep_dir = PROJECT_ROOT / "data" / "representation"
    price_path = PROJECT_ROOT / "data" / "btc_daily_price.parquet"

    daily_df = load_daily_corpus(
        parquet_path=input_parquet,
        text_col="clean",
        ts_col="ts",
        train_end_date="2021-12-31",
    )
    text_col = "daily_doc" if "daily_doc" in daily_df.columns else "text"

    price_raw = pd.read_parquet(price_path)
    reg_df = build_price_regimes(
        price_raw,
        date_col="day",
        close_col="close",
        horizon_days=7,
        threshold=0.03,
    )

    rows = []

    for k in component_list:
        print(f"\n--- Processing Word2Vec + PCA with n_components = {k} ---")
        pca_res = compute_w2v_pca(
            daily_df=daily_df,
            text_col=text_col,
            train_col="is_train",
            n_components=k,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=sg,
            random_state=random_state,
        )

        _, npz_path = save_representations(
            daily_df=daily_df,
            embeddings=pca_res.embeddings,
            explained_variance_ratio=pca_res.explained_variance_ratio,
            out_dir=rep_dir,
            stem=f"daily_w2v_pca_{k}d",
        )

        X, days, _, is_train, _ = prepare_daily_observation_vectors(
            npz_path=npz_path,
            add_volume_features=False,
            ema_span=ema_span,
        )
        X_train, X_test = X[is_train], X[~is_train]

        best_model = None
        best_ll_test = -np.inf

        for seed in range(n_restarts):
            model = CustomGaussianHMM(
                n_states=3,
                n_iter=150,
                tol=1e-4,
                reg_covar=reg_covar,
                cov_type="diag",
                seed=seed,
            ).fit(X_train)

            tr_s = model.predict(X_train)
            te_s = model.predict(X_test)
            if (np.bincount(tr_s, minlength=3) < 10).any() or (np.bincount(te_s, minlength=3) < 5).any():
                continue

            ll_te = model.score(X_test)
            if ll_te > best_ll_test:
                best_ll_test = ll_te
                best_model = model

        if best_model is None:
            print(f"Warning: n_components={k} did not find a non-collapsed model.")
            continue

        all_states = best_model.predict(X)
        eval_df = pd.DataFrame({
            "day": pd.to_datetime(days).normalize(),
            "is_train": is_train,
            "hmm_state": all_states,
        }).merge(reg_df, on="day", how="inner")

        tr_mask = eval_df["is_train"].to_numpy(dtype=bool)
        hmm_arr = eval_df["hmm_state"].to_numpy(dtype=int)
        true_arr = eval_df["true_regime"].to_numpy(dtype=int)

        mapping = map_hmm_states_to_regimes(hmm_arr[tr_mask], true_arr[tr_mask], n_states=3)
        pred_arr = np.array([mapping[int(s)] for s in hmm_arr], dtype=int)

        rows.append({
            "n_components": k,
            "explained_var_pct": round(pca_res.total_explained_variance * 100, 2),
            "ll_train_day": round(best_model.score(X_train) / len(X_train), 3),
            "ll_test_day": round(best_model.score(X_test) / len(X_test), 3),
            "train_counts": str(np.bincount(hmm_arr[tr_mask], minlength=3).tolist()),
            "test_counts": str(np.bincount(hmm_arr[~tr_mask], minlength=3).tolist()),
            "acc_train": round(accuracy_score(true_arr[tr_mask], pred_arr[tr_mask]), 3),
            "ari_train": round(adjusted_rand_score(true_arr[tr_mask], pred_arr[tr_mask]), 3),
            "acc_test": round(accuracy_score(true_arr[~tr_mask], pred_arr[~tr_mask]), 3),
            "ari_test": round(adjusted_rand_score(true_arr[~tr_mask], pred_arr[~tr_mask]), 3),
        })

    res_df = pd.DataFrame(rows)
    out_csv = rep_dir / "pca_dimension_sweep.csv"
    rep_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)
    print("\n=== Word2Vec + PCA Dimension Comparison Results ===")
    print(res_df.to_string(index=False))
    print(f"\nSaved report to: {out_csv}")
    return res_df


if __name__ == "__main__":
    run_pca_sweep()