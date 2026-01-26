from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

ModelName = Literal["logreg", "tree"]


@dataclass
class ModelResult:
    model_name: str
    accuracy: float
    f1_weighted: float
    cm: np.ndarray
    report: str
    class_distribution: Dict[int, int]


def _preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", num_tf, numeric_cols), ("cat", cat_tf, categorical_cols)],
        remainder="drop",
        sparse_threshold=0.3,
    )


def _model(model_name: ModelName):
    if model_name == "logreg":
        return LogisticRegression(max_iter=1500, solver="lbfgs")
    if model_name == "tree":
        return DecisionTreeClassifier(random_state=42)
    raise ValueError("model_name must be 'logreg' or 'tree'")


def train_and_evaluate(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    target_col: str,
    model_name: ModelName = "logreg",
) -> ModelResult:

    X = df[numeric_cols + categorical_cols].copy()
    y = df[target_col].astype(int)

    class_dist = {int(k): int(v) for k, v in y.value_counts().to_dict().items()}

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    pre = _preprocessor(numeric_cols, categorical_cols)
    mdl = _model(model_name)

    pipe = Pipeline([
        ("pre", pre),
        ("model", mdl),
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1w = f1_score(y_test, preds, average="weighted")

    return ModelResult(
        model_name=model_name,
        accuracy=float(acc),
        f1_weighted=float(f1w),
        cm=confusion_matrix(y_test, preds),
        report=classification_report(y_test, preds),
        class_distribution=class_dist,
    )
