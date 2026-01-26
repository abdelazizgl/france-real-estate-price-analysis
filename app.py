from __future__ import annotations

import streamlit as st
import matplotlib.pyplot as plt

from src.scraper import list_years, list_departments, download_csv_gz, load_dvf
from src.cleaning import clean_dvf
from src.visualization import (
    plot_price_m2_hist,
    plot_price_vs_surface,
    plot_price_m2_by_pieces,
    plot_corr_heatmap,
)
from src.feature_selection import forward_selection_logreg_fast
from src.dimensionality import reduce_dimensionality
from src.modeling import train_and_evaluate
from src.config import DEFAULT_MAX_ROWS


# ------------------------------------------------------------
# Streamlit config
# ------------------------------------------------------------
st.set_page_config(page_title="Immobilier France (DVF) - Analyse", layout="wide")
st.title("Analyse des données – Immobilier France (DVF géolocalisées)")
st.caption("Source: fichiers publics DVF géolocalisées (files.data.gouv.fr)")

# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
page = st.sidebar.radio(
    "Navigation",
    [
        "1) Scraping",
        "2) Visualisation",
        "3) Nettoyage",
        "4) Sélection",
        "5) Réduction de dimension",
        "6) Modélisation",
    ],
)

# ------------------------------------------------------------
# Cached helpers
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_years():
    return list_years()

@st.cache_data(show_spinner=False)
def cached_departments(year: str):
    return list_departments(year)

@st.cache_data(show_spinner=False)
def cached_download_and_load(year: str, dept: str, max_rows: int):
    choices = cached_departments(year)
    choice = next(c for c in choices if c.department.lower() == dept.lower())
    path = download_csv_gz(choice)
    df = load_dvf(path, max_rows=max_rows)
    return path, df, choice.url, choice.source_index_url

# ------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------
years = cached_years()
year = st.sidebar.selectbox("Année", years, index=len(years) - 1)

dept_choices = cached_departments(year)
dept_list = [c.department for c in dept_choices]
dept = st.sidebar.selectbox("Département", dept_list)

max_rows = st.sidebar.slider(
    "Max lignes chargées (performance)",
    50_000,
    400_000,
    DEFAULT_MAX_ROWS,
    step=50_000,
)

st.sidebar.caption(
    "ℹ️ Le département sert à choisir le fichier DVF à charger (plus rapide). "
    "Les analyses utilisent les villes via `nom_commune`."
)

# ------------------------------------------------------------
# Session state init
# ------------------------------------------------------------
if "scraped" not in st.session_state:
    st.session_state.scraped = False
    st.session_state.file_path = None
    st.session_state.file_url = None
    st.session_state.index_url = None
    st.session_state.df_raw = None

# If user changes year/dept/max_rows, invalidate stored data
key_now = (year, dept, max_rows)
if "last_key" not in st.session_state:
    st.session_state.last_key = key_now

if st.session_state.last_key != key_now:
    st.session_state.last_key = key_now
    st.session_state.scraped = False
    st.session_state.file_path = None
    st.session_state.file_url = None
    st.session_state.index_url = None
    st.session_state.df_raw = None

# ------------------------------------------------------------
# Auto-load data for pages other than Scraping
# ------------------------------------------------------------
if page != "1) Scraping":
    if st.session_state.df_raw is None:
        with st.spinner("Chargement automatique des données (pour les autres pages)..."):
            file_path, df_raw, file_url, index_url = cached_download_and_load(year, dept, max_rows=max_rows)
        st.session_state.df_raw = df_raw
        st.session_state.file_path = file_path
        st.session_state.file_url = file_url
        st.session_state.index_url = index_url

    df_raw = st.session_state.df_raw
    clean_res = clean_dvf(df_raw)
    df = clean_res.df

# ============================================================
# 1) SCRAPING (manual button)
# ============================================================
if page == "1) Scraping":
    st.subheader("1) Scraping des données")

    st.write("✅ Clique sur le bouton pour lancer le scraping et charger les données.")

    if st.button("🕷️ Scraper maintenant"):
        with st.spinner("Scraping en cours (téléchargement + chargement)..."):
            file_path, df_raw, file_url, index_url = cached_download_and_load(year, dept, max_rows=max_rows)

        st.session_state.scraped = True
        st.session_state.file_path = file_path
        st.session_state.file_url = file_url
        st.session_state.index_url = index_url
        st.session_state.df_raw = df_raw

        st.success("Scraping terminé ✅")

    if st.session_state.scraped and st.session_state.df_raw is not None:
        st.write("🔗 **URL index scrapée (liste des fichiers)**")
        st.code(st.session_state.index_url)

        st.write("⬇️ **URL du fichier téléchargé**")
        st.code(st.session_state.file_url)

        st.write("💾 **Fichier enregistré localement**")
        st.code(st.session_state.file_path)

        df_raw = st.session_state.df_raw
        st.write("📐 **Shape du dataset brut** :", df_raw.shape)

        st.write("📍 Exemples de villes (nom_commune) :")
        if "nom_commune" in df_raw.columns:
            st.write(sorted(df_raw["nom_commune"].dropna().astype(str).unique()[:20]))
        else:
            st.info("Colonne 'nom_commune' non disponible dans ce fichier.")

        st.write("Aperçu (après scraping) :")
        st.dataframe(df_raw.head(30), use_container_width=True)
    else:
        st.info("Aucune donnée affichée. Clique sur **Scraper maintenant**.")

# ============================================================
# 2) VISUALISATION
# ============================================================
elif page == "2) Visualisation":
    st.subheader("2) Visualisation (EDA)")
    st.caption("Chaque graphique indique clairement X et Y")

    c1, c2 = st.columns(2)
    with c1:
        st.write("Histogramme — X = prix au m², Y = nombre de ventes")
        st.pyplot(plot_price_m2_hist(df), clear_figure=True)

    with c2:
        st.write("Scatter — X = surface réelle bâtie, Y = valeur foncière")
        fig = plot_price_vs_surface(df)
        if fig is None:
            st.info("Colonnes nécessaires non disponibles.")
        else:
            st.pyplot(fig, clear_figure=True)

    c3, c4 = st.columns(2)
    with c3:
        st.write("Boxplot — X = nombre de pièces, Y = prix au m²")
        fig = plot_price_m2_by_pieces(df)
        if fig is None:
            st.info("Colonne 'nombre_pieces_principales' absente.")
        else:
            st.pyplot(fig, clear_figure=True)

    with c4:
        st.write("Heatmap — X/Y = variables numériques, cellule = corrélation")
        fig = plot_corr_heatmap(df)
        if fig is None:
            st.info("Pas assez de variables numériques.")
        else:
            st.pyplot(fig, clear_figure=True)

    st.write("📌 Variables utilisées")
    st.write("Numériques:", clean_res.numeric_cols)
    st.write("Catégorielles:", clean_res.categorical_cols)

# ============================================================
# 3) NETTOYAGE
# ============================================================
elif page == "3) Nettoyage":
    st.subheader("3) Nettoyage des données")

    st.markdown(
        """
- Filtrage des **appartements**
- Calcul **price_per_m2 = valeur_fonciere / surface_reelle_bati**
- Suppression valeurs invalides + outliers (1%–99%)
- Cible **high_price_m2** = 1 si top 25% du prix au m²
"""
    )

    st.write("**Shape après nettoyage:**", df.shape)

    st.write("**Distribution de la cible:**")
    st.bar_chart(df["high_price_m2"].value_counts().sort_index())

    st.dataframe(df.head(30), use_container_width=True)

# ============================================================
# 4) FEATURE SELECTION (FAST, <= 10)
# ============================================================
elif page == "4) Sélection":
    st.subheader("4) Sélection de Caractéristiques (Forward Selection)")
    st.caption("Version optimisée (rapide). Limite: 10 variables sélectionnées.")

    max_feat = st.slider("Nombre max de variables à sélectionner", 3, 10, 8, 1)

    with st.spinner("Calcul de la sélection..."):
        fs = forward_selection_logreg_fast(
            df=df,
            numeric_cols=clean_res.numeric_cols,
            categorical_cols=clean_res.categorical_cols,
            target_col=clean_res.target_col,
            max_features=max_feat,
        )

    st.success("Sélection terminée ✅")
    st.write("Lignes utilisées:", fs.n_rows_used)
    st.write("Variables testées:", fs.n_features_used)
    st.write("F1 weighted (CV):", f"{fs.cv_f1_weighted * 100:.1f} %")
    st.write("✅ Variables sélectionnées:")
    st.code("\n".join(fs.selected_feature_names))

# ============================================================
# 5) DIMENSIONALITY REDUCTION
# ============================================================
elif page == "5) Réduction de dimension":
    st.subheader("5) Réduction de la Dimensionnalité (ACP / LLE / t-SNE)")
    method = st.selectbox("Méthode", ["PCA", "LLE", "t-SNE"])

    with st.spinner("Calcul de la projection 2D..."):
        dr = reduce_dimensionality(
            df=df,
            numeric_cols=clean_res.numeric_cols,
            categorical_cols=clean_res.categorical_cols,
            method=method,
        )

    st.write(f"Projection 2D ({dr.method}) — X = composante 1, Y = composante 2")
    fig, ax = plt.subplots()
    ax.scatter(dr.X_2d[:, 0], dr.X_2d[:, 1], alpha=0.25)
    ax.set_xlabel("Composante 1")
    ax.set_ylabel("Composante 2")
    ax.set_title(f"Projection 2D – {dr.method}")
    st.pyplot(fig, clear_figure=True)

# ============================================================
# 6) MODELING (no SMOTE/over/under) + % metrics
# ============================================================
elif page == "6) Modélisation":
    st.subheader("6) Modélisation")

    st.write("Objectif : prédire **high_price_m2** (appartement cher au m² vs non).")

    model_name = st.selectbox("Modèle", ["logreg", "tree"])

    with st.spinner("Entraînement / évaluation..."):
        res = train_and_evaluate(
            df=df,
            numeric_cols=clean_res.numeric_cols,
            categorical_cols=clean_res.categorical_cols,
            target_col=clean_res.target_col,
            model_name=model_name,
        )

    st.write("Distribution des classes:", res.class_distribution)

    st.metric("Accuracy (%)", f"{res.accuracy * 100:.1f} %")
    st.metric("F1 weighted (%)", f"{res.f1_weighted * 100:.1f} %")

    st.write("Matrice de confusion")
    st.write(res.cm)

    st.write("Rapport de classification")
    st.code(res.report)
