from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd

from .config import HIGH_PRICE_QUANTILE, APARTMENT_LABEL


@dataclass
class CleanResult:
    df: pd.DataFrame
    numeric_cols: List[str]
    categorical_cols: List[str]
    target_col: str


def _cap_high_cardinality(series: pd.Series, top_k: int = 30) -> pd.Series:
    """Keep only the top_k most frequent categories; everything else becomes 'Other'."""
    series = series.astype(str).fillna("Unknown")
    vc = series.value_counts()
    keep = set(vc.head(top_k).index)
    return series.where(series.isin(keep), other="Other")


def clean_dvf(df: pd.DataFrame) -> CleanResult:
    df = df.copy()

    required = ["valeur_fonciere", "surface_reelle_bati", "type_local"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}. Dataset schema may have changed.")

    # Apartments only
    df = df[df["type_local"].astype(str) == APARTMENT_LABEL].copy()

    # Numeric conversion
    df["valeur_fonciere"] = pd.to_numeric(df["valeur_fonciere"], errors="coerce")
    df["surface_reelle_bati"] = pd.to_numeric(df["surface_reelle_bati"], errors="coerce")

    # Remove invalid
    df = df.dropna(subset=["valeur_fonciere", "surface_reelle_bati"])
    df = df[(df["valeur_fonciere"] > 0) & (df["surface_reelle_bati"] > 0)]

    # price/m2
    df["price_per_m2"] = df["valeur_fonciere"] / df["surface_reelle_bati"]

    # Outliers 1%..99%
    q1 = df["price_per_m2"].quantile(0.01)
    q99 = df["price_per_m2"].quantile(0.99)
    df = df[(df["price_per_m2"] >= q1) & (df["price_per_m2"] <= q99)]

    # Target: top 25%
    thr = df["price_per_m2"].quantile(HIGH_PRICE_QUANTILE)
    df["high_price_m2"] = (df["price_per_m2"] >= thr).astype(int)

    # Features
    preferred_numeric = [
        "surface_reelle_bati",
        "nombre_pieces_principales",
        "longitude",
        "latitude",
        "surface_terrain",
        "nombre_lots",
    ]
    preferred_categorical = [
        "code_departement",
        "nom_commune",
        "nature_mutation",
    ]

    numeric_cols = [c for c in preferred_numeric if c in df.columns]
    categorical_cols = [c for c in preferred_categorical if c in df.columns]

    # Fill numeric
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())

    # Fill categorical + cap high-cardinality
    for c in categorical_cols:
        df[c] = df[c].astype(str).fillna("Unknown")

    # BIG SPEED FIX: cap nom_commune to top 30 (or any high-card column)
    if "nom_commune" in df.columns:
        df["nom_commune"] = _cap_high_cardinality(df["nom_commune"], top_k=30)

    return CleanResult(df=df, numeric_cols=numeric_cols, categorical_cols=categorical_cols, target_col="high_price_m2")
