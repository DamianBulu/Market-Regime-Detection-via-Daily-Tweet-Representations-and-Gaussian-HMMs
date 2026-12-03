# Builds dense daily document embeddings (float32) via TfidfVectorizer (1-2 n-grams, sublinear_tf=True, English stop words,
# frequency bounds) followed by TruncatedSVD (n_components reduction), fitting both strictly on training rows (is_train)
# before transforming all rows and returning the embeddings, explained variance ratios, and fitted transformers in a TfidfSvdResult dataclass.

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class TfidfSvdResult:
    embeddings: np.ndarray
    explained_variance_ratio: np.ndarray
    total_explained_variance: float
    vectorizer: TfidfVectorizer
    svd: TruncatedSVD


def compute_tfidf_svd(
    daily_df: pd.DataFrame,
    doc_col: str = "daily_doc",
    train_col: str = "is_train",
    n_components: int = 8,
    max_features: int = 15000,
    min_df: int = 3,
    max_df: float = 0.90,
    ngram_range: tuple[int, int] = (1, 2),
    random_state: int = 42,
) -> TfidfSvdResult:
    """Compute dense daily document embeddings via TF-IDF followed by TruncatedSVD."""
    train_mask = daily_df[train_col].to_numpy(dtype=bool)
    train_docs = daily_df.loc[train_mask, doc_col].astype(str).tolist()
    all_docs = daily_df[doc_col].astype(str).tolist()

    if n_components >= len(train_docs):
        raise ValueError(
            f"n_components ({n_components}) must be smaller than the number of training days ({len(train_docs)})."
        )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        stop_words="english",
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_tfidf_train = vectorizer.fit_transform(train_docs)
    X_tfidf_all = vectorizer.transform(all_docs)

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    svd.fit(X_tfidf_train)
    X_svd_all = svd.transform(X_tfidf_all).astype(np.float32)

    exp_var = svd.explained_variance_ratio_
    total_exp_var = float(np.sum(exp_var))

    return TfidfSvdResult(
        embeddings=X_svd_all,
        explained_variance_ratio=exp_var,
        total_explained_variance=total_exp_var,
        vectorizer=vectorizer,
        svd=svd,
    )