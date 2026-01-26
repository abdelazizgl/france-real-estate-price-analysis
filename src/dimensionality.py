from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.manifold import LocallyLinearEmbedding, TSNE
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class DRResult:
    X_2d: np.ndarray
    method: str


def reduce_dimensionality(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    method: str = "PCA",
    random_state: int = 42,
    sample_size: int = 8000,
) -> DRResult:
    X = df[numeric_cols + categorical_cols].copy()

    num_tf = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_tf = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                       ("onehot", OneHotEncoder(handle_unknown="ignore"))])

    pre = ColumnTransformer(
        [("num", num_tf, numeric_cols), ("cat", cat_tf, categorical_cols)],
        remainder="drop",
        sparse_threshold=0.3,
    )

    X_pre = pre.fit_transform(X)

    try:
        X_dense = X_pre.toarray()
    except Exception:
        X_dense = np.asarray(X_pre)

    if X_dense.shape[0] > sample_size:
        X_dense = X_dense[:sample_size]

    m = method.strip().upper()
    if m == "PCA":
        emb = PCA(n_components=2, random_state=random_state).fit_transform(X_dense)
        return DRResult(X_2d=emb, method="PCA")
    if m == "LLE":
        emb = LocallyLinearEmbedding(n_components=2, n_neighbors=20, random_state=random_state).fit_transform(X_dense)
        return DRResult(X_2d=emb, method="LLE")
    if m in ("TSNE", "T-SNE"):
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=random_state).fit_transform(X_dense)
        return DRResult(X_2d=emb, method="t-SNE")

    raise ValueError("method must be PCA, LLE, or t-SNE")
