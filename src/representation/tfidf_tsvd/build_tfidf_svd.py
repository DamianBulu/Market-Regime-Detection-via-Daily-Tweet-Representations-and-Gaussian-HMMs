# Loads the daily tweet corpus from tweets_continuous_2021-01_2022-06.parquet (splitting train/test at 2021-12-31),
# computes n_components (default 8) TF-IDF + TruncatedSVD features via compute_tfidf_svd, and atomically writes both a tabular Parquet file
# (day, n_tweets, is_train, svd_0..svd_{k-1}) and a compressed .npz archive (X, days, n_tweets, is_train, explained_variance_ratio) to data/representation/.

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.representation.daily_corpus import load_daily_corpus
from src.representation.tfidf_tsvd.tfidf_svd import compute_tfidf_svd

DEFAULT_INPUT = PROJECT_ROOT / "data" / "tweets_continuous_2021-01_2022-06.parquet"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "representation"


def save_representations(
    daily_df: pd.DataFrame,
    embeddings: np.ndarray,
    explained_variance_ratio: np.ndarray,
    out_dir: Path,
    stem: str = "daily_tfidf_svd",
) -> tuple[Path, Path]:
    """Save TF-IDF + SVD representations to Parquet and compressed NPZ files."""
    out_dir.mkdir(parents=True, exist_ok=True)

    n_dims = embeddings.shape[1]
    svd_cols = [f"svd_{i}" for i in range(n_dims)]
    emb_df = pd.DataFrame(embeddings, columns=svd_cols, index=daily_df.index)

    out_table = pd.concat(
        [daily_df[["day", "n_tweets", "is_train"]].reset_index(drop=True), emb_df],
        axis=1,
    )

    parquet_path = out_dir / f"{stem}.parquet"
    npz_path = out_dir / f"{stem}.npz"

    # Atomic write via temporary file to avoid corrupted outputs on interruption
    tmp_parquet = parquet_path.with_suffix(".parquet.tmp")
    out_table.to_parquet(tmp_parquet, index=False)
    tmp_parquet.replace(parquet_path)

    np.savez_compressed(
        npz_path,
        X=embeddings,
        days=out_table["day"].dt.strftime("%Y-%m-%d").to_numpy(),
        n_tweets=out_table["n_tweets"].to_numpy(),
        is_train=out_table["is_train"].to_numpy(),
        explained_variance_ratio=explained_variance_ratio,
    )

    return parquet_path, npz_path


def main(
    input_parquet: Path = DEFAULT_INPUT,
    out_dir: Path = DEFAULT_OUT_DIR,
    train_end_date: str = "2021-12-31",
    n_components: int = 8,
) -> None:
    daily_df = load_daily_corpus(
        parquet_path=input_parquet,
        text_col="clean",
        ts_col="ts",
        train_end_date=train_end_date,
    )

    result = compute_tfidf_svd(
        daily_df=daily_df,
        n_components=n_components,
    )

    parquet_path, npz_path = save_representations(
        daily_df=daily_df,
        embeddings=result.embeddings,
        explained_variance_ratio=result.explained_variance_ratio,
        out_dir=out_dir,
        stem=f"daily_tfidf_svd_{n_components}d",
    )

    print(f"Days processed: {len(daily_df)} (train: {daily_df['is_train'].sum()}, test: {(~daily_df['is_train']).sum()})")
    print(f"SVD matrix shape: {result.embeddings.shape}")
    print(f"Cumulative explained variance ({n_components} comp.): {result.total_explained_variance:.2%}")
    print(f"Saved Parquet: {parquet_path}")
    print(f"Saved NPZ    : {npz_path}")


if __name__ == "__main__":
    main()