# Trains a Skip-gram Word2Vec model (default vector_size=100, window=5, min_count=3, sg=1) and fits PCA (n_components, default 8)
# strictly on training days (is_train), averages token vectors per daily document, projects all days into (N_days, n_components) (float64),
# and returns the embeddings along with explained variance metrics in a W2VPcaResult dataclass.

from dataclasses import dataclass
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.decomposition import PCA


@dataclass
class W2VPcaResult:
    embeddings: np.ndarray
    explained_variance_ratio: np.ndarray
    total_explained_variance: float


def _doc_to_embedding(tokens: list[str], wv, vector_size: int) -> np.ndarray:
    """Compute the mean vector of tokens present in the Word2Vec vocabulary."""
    vectors = [wv[tok] for tok in tokens if tok in wv]
    if not vectors:
        return np.zeros(vector_size, dtype=np.float64)
    return np.mean(vectors, axis=0, dtype=np.float64)


def compute_w2v_pca(
    daily_df: pd.DataFrame,
    text_col: str = "daily_doc",
    train_col: str = "is_train",
    n_components: int = 8,
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 3,
    sg: int = 1,
    random_state: int = 42,
) -> W2VPcaResult:
    """
    Train Word2Vec and PCA exclusively on training days (`is_train == True`)
    and project all days in `daily_df` into a dense `(N_days, n_components)` space.
    """
    if text_col not in daily_df.columns:
        raise KeyError(f"Column '{text_col}' is missing from daily_df.")
    if train_col not in daily_df.columns:
        raise KeyError(f"Column '{train_col}' is missing from daily_df.")

    train_mask = daily_df[train_col].to_numpy(dtype=bool)
    if not train_mask.any():
        raise ValueError("No training days found (is_train == True).")

    all_texts = daily_df[text_col].fillna("").astype(str).tolist()
    train_texts = [doc for doc, is_tr in zip(all_texts, train_mask) if is_tr]

    train_tokens = [doc.split() for doc in train_texts]
    all_tokens = [doc.split() for doc in all_texts]

    w2v_model = Word2Vec(
        sentences=train_tokens,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=4,
        seed=random_state,
    )

    wv = w2v_model.wv
    X_train_emb = np.vstack([_doc_to_embedding(toks, wv, vector_size) for toks in train_tokens])
    X_all_emb = np.vstack([_doc_to_embedding(toks, wv, vector_size) for toks in all_tokens])

    max_valid_components = min(n_components, X_train_emb.shape[0], X_train_emb.shape[1])
    if max_valid_components < 1:
        raise ValueError("The number of PCA components must be at least 1.")

    pca = PCA(n_components=max_valid_components, random_state=random_state)
    pca.fit(X_train_emb)
    embeddings = pca.transform(X_all_emb).astype(np.float64)

    explained_var_ratio = pca.explained_variance_ratio_.astype(np.float64)
    total_explained_var = float(np.sum(explained_var_ratio))

    return W2VPcaResult(
        embeddings=embeddings,
        explained_variance_ratio=explained_var_ratio,
        total_explained_variance=total_explained_var,
    )