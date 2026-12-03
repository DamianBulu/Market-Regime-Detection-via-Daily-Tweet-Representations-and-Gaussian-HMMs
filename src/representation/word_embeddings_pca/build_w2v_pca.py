# Loads the daily tweet corpus from tweets_continuous_2021-01_2022-06.parquet (splitting train/test at 2021-12-31), computes n_components (default 8)
# Word2Vec + PCA features via compute_w2v_pca, and saves daily_w2v_pca_{n_components}d.parquet and .npz files to data/representation/ via
# save_representations.

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.representation.daily_corpus import load_daily_corpus
from src.representation.tfidf_tsvd.build_tfidf_svd import save_representations
from src.representation.word_embeddings_pca.w2v_pca import compute_w2v_pca

DEFAULT_INPUT = PROJECT_ROOT / "data" / "tweets_continuous_2021-01_2022-06.parquet"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "representation"


def main(
    input_parquet: Path = DEFAULT_INPUT,
    out_dir: Path = DEFAULT_OUT_DIR,
    train_end_date: str = "2021-12-31",
    n_components: int = 8,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 3,
    sg: int = 1,
    random_state: int = 42,
) -> None:
    daily_df = load_daily_corpus(
        parquet_path=input_parquet,
        text_col="clean",
        ts_col="ts",
        train_end_date=train_end_date,
    )

    text_col = "daily_doc" if "daily_doc" in daily_df.columns else "text"

    result = compute_w2v_pca(
        daily_df=daily_df,
        text_col=text_col,
        train_col="is_train",
        n_components=n_components,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        random_state=random_state,
    )

    parquet_path, npz_path = save_representations(
        daily_df=daily_df,
        embeddings=result.embeddings,
        explained_variance_ratio=result.explained_variance_ratio,
        out_dir=out_dir,
        stem=f"daily_w2v_pca_{n_components}d",
    )

    n_train = int(daily_df["is_train"].sum())
    n_test = int((~daily_df["is_train"]).sum())

    print(f"Days processed: {len(daily_df)} (train: {n_train}, test: {n_test})")
    print(f"W2V+PCA matrix shape: {result.embeddings.shape}")
    print(f"Cumulative explained variance ({n_components} comp.): {result.total_explained_variance:.2%}")
    print(f"Saved Parquet: {parquet_path}")
    print(f"Saved NPZ    : {npz_path}")


if __name__ == "__main__":
    main()