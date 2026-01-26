from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def plot_price_m2_hist(df: pd.DataFrame):
    # X = price_per_m2, Y = count
    fig, ax = plt.subplots()
    ax.hist(df["price_per_m2"].dropna(), bins=50)
    ax.set_title("Distribution du prix au m² (Appartements)")
    ax.set_xlabel("Prix au m²")
    ax.set_ylabel("Nombre de ventes")
    return fig

def plot_price_vs_surface(df: pd.DataFrame):
    # X = surface_reelle_bati, Y = valeur_fonciere
    if "surface_reelle_bati" not in df.columns or "valeur_fonciere" not in df.columns:
        return None
    fig, ax = plt.subplots()
    ax.scatter(df["surface_reelle_bati"], df["valeur_fonciere"], alpha=0.25)
    ax.set_title("Valeur foncière vs Surface (Appartements)")
    ax.set_xlabel("Surface réelle bâtie (m²)")
    ax.set_ylabel("Valeur foncière (€)")
    return fig

def plot_price_m2_by_pieces(df: pd.DataFrame):
    # X = nombre_pieces_principales, Y = price_per_m2
    if "nombre_pieces_principales" not in df.columns:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="nombre_pieces_principales", y="price_per_m2", ax=ax)
    ax.set_title("Prix au m² par nombre de pièces")
    ax.set_xlabel("Nombre de pièces principales")
    ax.set_ylabel("Prix au m²")
    return fig

def plot_corr_heatmap(df: pd.DataFrame):
    num = df.select_dtypes(include="number").copy()
    if num.shape[1] < 2:
        return None
    corr = num.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(corr, ax=ax, cmap="viridis")
    ax.set_title("Matrice de corrélation (numérique)")
    return fig
