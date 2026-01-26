from __future__ import annotations

# Public index of DVF geo CSV files (years + departements)
DVF_INDEX_URL = "https://files.data.gouv.fr/geo-dvf/latest/csv/"

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

RANDOM_STATE = 42

# Target definition: "high_price_m2" = top 25% of price_per_m2 (classification)
HIGH_PRICE_QUANTILE = 0.75

# To keep the app fast: read only first N rows from the compressed CSV
DEFAULT_MAX_ROWS = 200_000

# Focus on apartments
APARTMENT_LABEL = "Appartement"
