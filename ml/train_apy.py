"""Leak-free ML training pipeline for Kaggle's India Crop Production (APY.csv).

Usage:
    python3 ml/train_apy.py --csv path/to/APY.csv

Fixes over the original notebook:
  - Excludes Production (target leakage: Yield = Production / Area)
  - Strips whitespace in column names and categorical strings
  - Uses OneHotEncoder(handle_unknown='ignore') for Ridge baseline and
    OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan)
    for HistGradientBoostingRegressor with native categorical splits
  - Trains on log1p(Yield) so high-scale crops (e.g. Coconut) don't wreck
    grain/pulse accuracy, and clips predictions at >= 0
  - Evaluates on a chronological split by Crop_Year (newest ~20% of years)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

CAT_COLS = ["State", "District", "Crop", "Season"]
NUM_COLS = ["Crop_Year", "Area", "Log_Area"]


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray, crops: pd.Series) -> dict:
    y_pred = np.clip(y_pred, 0.0, None)
    non_coco = crops.str.lower() != "coconut"
    out = {
        "model": name,
        "r2_log": round(float(r2_score(np.log1p(y_true), np.log1p(y_pred))), 4),
        "r2_all": round(float(r2_score(y_true, y_pred)), 4),
        "rmse_all": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "mae_all": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "min_pred": round(float(y_pred.min()), 4),
    }
    if non_coco.sum() > 0:
        out["r2_ex_coconut"] = round(float(r2_score(y_true[non_coco], y_pred[non_coco])), 4)
        out["rmse_ex_coconut"] = round(float(np.sqrt(mean_squared_error(y_true[non_coco], y_pred[non_coco]))), 3)
        out["mae_ex_coconut"] = round(float(mean_absolute_error(y_true[non_coco], y_pred[non_coco])), 3)
    return out


def train_apy(csv_path: Path, out_dir: Path) -> dict:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    required = set(CAT_COLS + ["Crop_Year", "Area", "Yield"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    for col in CAT_COLS:
        df[col] = df[col].astype("string").str.strip()

    df_clean = df.dropna(subset=CAT_COLS + ["Crop_Year", "Area", "Yield"]).copy()
    df_clean = df_clean[(df_clean["Area"] > 0) & (df_clean["Yield"] >= 0)].copy()
    df_clean["Log_Area"] = np.log1p(df_clean["Area"])

    # Trim extreme 0.05% data-entry errors per crop when enough rows exist
    if len(df_clean) >= 2000:
        q_hi = df_clean.groupby("Crop")["Yield"].transform(lambda s: s.quantile(0.9995))
        df_clean = df_clean[df_clean["Yield"] <= q_hi].reset_index(drop=True)

    years = sorted(df_clean["Crop_Year"].unique())
    if len(years) >= 2:
        cutoff_year = years[max(1, int(len(years) * 0.8)) - 1]
        train_df = df_clean[df_clean["Crop_Year"] <= cutoff_year].copy()
        test_df = df_clean[df_clean["Crop_Year"] > cutoff_year].copy()
    else:
        cutoff_year = years[0]
        split_pt = max(1, int(len(df_clean) * 0.8))
        train_df = df_clean.iloc[:split_pt].copy()
        test_df = df_clean.iloc[split_pt:].copy()

    X_train, y_train = train_df[NUM_COLS + CAT_COLS], train_df["Yield"].to_numpy(dtype=np.float64)
    X_test, y_test = test_df[NUM_COLS + CAT_COLS], test_df["Yield"].to_numpy(dtype=np.float64)

    # 1. Crop median baseline
    crop_medians = train_df.groupby("Crop")["Yield"].median()
    pred_med = test_df["Crop"].map(crop_medians).fillna(float(train_df["Yield"].median())).to_numpy()

    # 2. Ridge + OneHotEncoder (log1p target)
    ridge_pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
        ]
    )
    ridge_model = TransformedTargetRegressor(
        regressor=Pipeline([("pre", ridge_pre), ("reg", Ridge(alpha=5.0))]),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    ridge_model.fit(X_train, y_train)
    pred_ridge = np.clip(ridge_model.predict(X_test), 0.0, None)

    # 3. HistGradientBoostingRegressor (native categorical support, fast at 345k rows)
    hgb_pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)),
                ]),
                CAT_COLS,
            ),
        ],
        sparse_threshold=0.0,
    )
    cat_indices = list(range(len(NUM_COLS), len(NUM_COLS) + len(CAT_COLS)))
    # Note: HistGradientBoosting uses max_bins=255 for categorical cardinality per feature.
    # For high-cardinality columns like District (~650+ districts), use numeric ordinal codes
    # without declaring District as categorical_features if nunique > 255.
    low_card_cats = [
        len(NUM_COLS) + i
        for i, col in enumerate(CAT_COLS)
        if train_df[col].nunique() <= 255
    ]

    hgb_model = TransformedTargetRegressor(
        regressor=Pipeline([
            ("pre", hgb_pre),
            (
                "reg",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    max_depth=10,
                    learning_rate=0.08,
                    min_samples_leaf=25,
                    l2_regularization=1.0,
                    categorical_features=low_card_cats or None,
                    random_state=42,
                ),
            ),
        ]),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    hgb_model.fit(X_train, y_train)
    pred_hgb = np.clip(hgb_model.predict(X_test), 0.0, None)

    metrics = [
        evaluate("Crop Median Baseline", y_test, pred_med, test_df["Crop"]),
        evaluate("Ridge + OneHot (log1p)", y_test, pred_ridge, test_df["Crop"]),
        evaluate("HistGradientBoosting (log1p)", y_test, pred_hgb, test_df["Crop"]),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(hgb_model, out_dir / "apy_hgb_model.joblib")
    payload = {
        "rows_raw": int(len(df)),
        "rows_clean": int(len(df_clean)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "cutoff_year": int(cutoff_year),
        "models": metrics,
        "states": sorted(df_clean["State"].unique().tolist()),
        "crops": sorted(df_clean["Crop"].unique().tolist()),
        "seasons": sorted(df_clean["Season"].unique().tolist()),
    }
    (out_dir / "apy_metrics.json").write_text(json.dumps(payload, indent=2))
    print(f"Trained on {len(train_df):,} rows, tested on {len(test_df):,} rows (cutoff year: {cutoff_year})")
    for m in metrics:
        print(f"  {m['model']:30s} | R2(log)={m['r2_log']:.4f} | RMSE(ex-coco)={m.get('rmse_ex_coconut', m['rmse_all'])} | min_pred={m['min_pred']}")
    print(f"Saved artifacts -> {out_dir}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train leak-free crop yield model on APY.csv")
    parser.add_argument("--csv", type=Path, required=True, help="Path to Kaggle APY.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "artifacts_apy")
    args = parser.parse_args()
    train_apy(args.csv, args.out)


if __name__ == "__main__":
    main()
