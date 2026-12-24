# AgriYield AI — Crop Yield Prediction Website

A full-stack AI/ML web application that forecasts crop yields across 8 major crops using trained `scikit-learn` models, served via FastAPI with a clean Vanilla HTML/CSS/JS interface.

## Features

- **Per-Crop ML Ensemble**: Compares four models on a held-out 20% test split (stratified by crop):
  - Ridge Regression (linear baseline): `R²(ratio) = 0.1637` | `R²(t/ha) = 0.7291`
  - Global Random Forest (120 trees): `R²(ratio) = 0.6719` | `R²(t/ha) = 0.8779`
  - Global Gradient Boosting (180 trees): `R²(ratio) = 0.7399` | `R²(t/ha) = 0.9170`
  - **Per-Crop GBR + RF Ensemble (primary)**: `R²(ratio) = 0.8549` | `R²(t/ha) = 0.9440` | `RMSE = 3.281 t/ha`
- **Interactive Predictor**: Crop selection (Rice, Wheat, Maize, Cotton, Sugarcane, Soybean, Potato, Groundnut), region, soil texture, season, farm area, climate sliders, soil pH, NPK, and irrigation coverage.
- **80% Prediction Interval & Revenue Estimate**: Derived from residual + tree-ensemble variance with INR/USD toggle.
- **Counterfactual ML Recommendations**: Probes the trained model with single-factor improvements and offers one-click **Apply** actions.
- **Sensitivity Curves**: Interactive SVG response charts for rainfall, temperature, and nitrogen.
- **What-If Scenario Lab**: Side-by-side comparison of Baseline (A) vs. Modified (B) conditions.
- **Batch CSV Forecast**: Upload a CSV (up to 500 plots) or download the sample template, then export predictions.
- **Model Insights**: Held-out benchmark table, feature importance, actual-vs-predicted scatter plot, and per-crop 5-fold CV breakdown.

## Project Structure

```text
crop-yield-predictor/
├── app.py                     # FastAPI server & REST endpoints
├── requirements.txt
├── data/
│   ├── generate_dataset.py    # Agronomically calibrated dataset generator
│   ├── crop_yield_data.csv    # 4,400 training/test records
│   └── crop_profiles.json     # Crop metadata & market price references
├── ml/
│   ├── train.py               # Training, evaluation, and JS tree export
│   ├── advisor.py             # Inference, CI, counterfactuals & curves
│   └── artifacts/
│       ├── model_bundle.joblib
│       ├── metrics.json
│       └── portable_model.json
└── public/
    ├── index.html
    ├── styles.css
    ├── app.js
    └── assets/hero.jpg
```

## Quick Start

```bash
cd crop-yield-predictor
pip install -r requirements.txt
python3 ml/train.py        # optional — artifacts are already pre-trained
uvicorn app:app --reload --port 8000
```

Then open `http://localhost:8000` in your browser.

## Retraining on Custom Field / FAO Data

Replace `data/crop_yield_data.csv` with your own records using the same column names (`crop`, `region`, `soil_type`, `season`, `rainfall_mm`, `temperature_c`, `humidity_pct`, `soil_ph`, `nitrogen_kg_ha`, `phosphorus_kg_ha`, `potassium_kg_ha`, `irrigation_pct`, `yield_t_ha`, `yield_ratio`) and run `python3 ml/train.py`.

## Training on Kaggle's India `APY.csv` Dataset

The repo also includes a leak-free pipeline for Kaggle's `Crop Production Statistics India (APY.csv)`:

- **Fixed Kaggle notebook:** `notebooks/india-crop-yield-prediction-fixed.ipynb`
- **CLI script:**
  ```bash
  python3 ml/train_apy.py --csv path/to/APY.csv
  ```

Both remove `Production` (target leakage), strip whitespace, guard `HistGradientBoostingRegressor` against >255 districts, model `log1p(Yield)` with non-negative clipping, and split chronologically by `Crop_Year`.

## Note on Dataset

The included default dataset is agronomically calibrated synthetic data across 8 staple crops designed for realistic non-linear ML modeling, demonstration, and education. Treat yield forecasts as planning estimates rather than guaranteed field outcomes.

