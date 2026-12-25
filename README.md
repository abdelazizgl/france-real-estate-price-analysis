# French apartment prices (DVF)

A Streamlit app to look at apartment sales in France, department by department. The data comes from DVF, the public record of property sales published on [files.data.gouv.fr](https://files.data.gouv.fr/geo-dvf/latest/csv/).

You pick a year and a department, the app downloads the matching file, cleans it, plots it and trains a small model that guesses whether an apartment is in the most expensive 25% per m².

![Price per m² in the Ain](docs/prix_m2.png)

The interface is in French.

## Run it

```bash
git clone https://github.com/abdelazizgl/france-real-estate-price-analysis.git
cd france-real-estate-price-analysis
pip install -r requirements.txt
streamlit run app.py
```

You need an internet connection, the app reads the list of files from the DVF site when it opens.

## What's in the app

1. **Scraping**: downloads the file for the chosen year and department
2. **Visualisation**: price per m², price against surface, price by number of rooms, correlations
3. **Nettoyage**: keeps apartments only, drops invalid rows and the top and bottom 1% of prices per m²
4. **Sélection**: forward feature selection with a logistic regression
5. **Réduction de dimension**: PCA, LLE or t-SNE in 2D
6. **Modélisation**: logistic regression or decision tree

## Results on the Ain (01), 2025

42,383 rows in the file, 3,982 apartment sales left after cleaning. Tested on 25% of them:

| Model | Accuracy | Weighted F1 | F1 on expensive apartments |
|---|---|---|---|
| Logistic regression | 0.847 | 0.842 | 0.67 |
| Decision tree | 0.849 | 0.850 | 0.71 |

Always answering "not expensive" already gives 74% accuracy, so the last column is the one to look at. Location matters a lot here: in towns near Geneva like Gex or Ferney-Voltaire the median is around 4,800 €/m², against 3,050 €/m² for the whole department.

![Sale price against surface](docs/surface_valeur.png)

## Known problems

- When several lots are sold together, DVF repeats the total price on every row. Those are the horizontal lines in the chart above, and their price per m² is too high.
- DVF files are updated twice a year, so the numbers above can move a little when the app downloads a newer file.
- Each department is modelled separately, so "expensive" means expensive for that department.

## Files

- `app.py`: the Streamlit pages
- `src/scraper.py`: lists and downloads the DVF files
- `src/cleaning.py`: filters and target
- `src/modeling.py`, `src/feature_selection.py`, `src/dimensionality.py`: the ML part
- `data/raw/dvf_2025_01.csv.gz`: the Ain file used above, sales from 2 January to 31 December 2025
