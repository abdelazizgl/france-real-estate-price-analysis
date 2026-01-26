from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


@dataclass
class FSResult:
    selected_feature_names: List[str]
    cv_f1_weighted: float
    n_rows_used: int
    n_features_used: int


def _freq_encode(series: pd.Series) -> pd.Series:
    """Frequency encoding: category -> frequency (0..1)."""
    s = series.astype(str).fillna("Unknown")
    freq = s.value_counts(normalize=True)
    return s.map(freq).fillna(0.0)


def forward_selection_logreg_fast(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    max_features: int = 12,
    max_rows: int = 15000,      # smaller = faster
    cv: int = 3,                # smaller = faster
    random_state: int = 42,
) -> FSResult:
    """
    Very fast Forward Selection:
    - Uses numeric cols directly
    - Converts high-cardinality categoricals into 1 column via frequency encoding
    - OneHot only for very small categoricals (<= 10 unique values)
    """

    # Sample rows for speed
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=random_state)

    y = df[target_col].astype(int).to_numpy()

    X_parts: List[np.ndarray] = []
    feature_names: List[str] = []

    # Numeric features
    for c in numeric_cols:
        x = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median()).to_numpy().reshape(-1, 1)
        X_parts.append(x)
        feature_names.append(c)

    # Handle categoricals:
    # - if few unique values => OneHot manually (small)
    # - else => frequency encode (1 column)
    for c in categorical_cols:
        s = df[c].astype(str).fillna("Unknown")
        nunique = s.nunique(dropna=False)

        if nunique <= 10:
            # small onehot
            cats = sorted(s.unique().tolist())
            for cat in cats:
                X_parts.append((s == cat).astype(int).to_numpy().reshape(-1, 1))
                feature_names.append(f"{c}={cat}")
        else:
            # big category => freq encode (1 column)
            X_parts.append(_freq_encode(s).to_numpy().reshape(-1, 1))
            feature_names.append(f"{c}_freq")

    X = np.hstack(X_parts).astype(float)

    # scale for LR
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=800, solver="lbfgs")

    n_select = min(max_features, Xs.shape[1])

    sfs = SequentialFeatureSelector(
        model,
        n_features_to_select=n_select,
        direction="forward",
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
    )
    sfs.fit(Xs, y)

    support = sfs.get_support()
    selected = [name for name, keep in zip(feature_names, support) if keep]

    score = cross_val_score(model, Xs[:, support], y, cv=cv, scoring="f1_weighted", n_jobs=-1).mean()

    return FSResult(
        selected_feature_names=selected,
        cv_f1_weighted=float(score),
        n_rows_used=int(len(df)),
        n_features_used=int(Xs.shape[1]),
    )
