"""Train, evaluate, and export crop yield ML models.

Trains and compares four genuine scikit-learn architectures on the held-out
20% test split (stratified by crop):
  1. Ridge Regression (global linear baseline)
  2. Global Random Forest Regressor (120 trees)
  3. Global Gradient Boosting Regressor (180 trees)
  4. Per-Crop Gradient Boosting + Random Forest Ensemble (primary model)

Per-crop specialization lets each crop learn its own temperature, rainfall,
soil pH, and NPK response surfaces cleanly without cross-crop split waste.
All models predict normalized yield ratio (yield / crop_base_potential) and
are evaluated in both ratio space and metric tonnes per hectare (t/ha).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

sys.path.insert(0, str(DATA_DIR))
import generate_dataset as gd  # noqa: E402

NUMERIC_FEATURES = [
    "rainfall_mm",
    "temperature_c",
    "humidity_pct",
    "soil_ph",
    "nitrogen_kg_ha",
    "phosphorus_kg_ha",
    "potassium_kg_ha",
    "irrigation_pct",
]

SHARED_CATEGORICAL = ["region", "soil_type", "season"]


def build_global_schema(profiles: dict) -> dict:
    crops = list(profiles["crops"].keys())
    regions = list(profiles["regions"])
    soils = list(profiles["soil_types"])
    seasons = list(profiles["seasons"])
    return {
        "numeric": NUMERIC_FEATURES,
        "categories": {
            "crop": crops,
            "region": regions,
            "soil_type": soils,
            "season": seasons,
        },
    }


def build_per_crop_schema(profiles: dict) -> dict:
    return {
        "numeric": NUMERIC_FEATURES,
        "categories": {
            "region": list(profiles["regions"]),
            "soil_type": list(profiles["soil_types"]),
            "season": list(profiles["seasons"]),
        },
    }


def encode_dataframe(df: pd.DataFrame, schema: dict) -> np.ndarray:
    parts = [df[schema["numeric"]].to_numpy(dtype=np.float64)]
    for col, values in schema["categories"].items():
        series = df[col].astype(str)
        mat = np.zeros((len(df), len(values)), dtype=np.float64)
        for idx, val in enumerate(values):
            mat[:, idx] = (series == val).to_numpy(dtype=np.float64)
        parts.append(mat)
    return np.hstack(parts)


def compute_metrics(y_true_t: np.ndarray, y_pred_t: np.ndarray, y_true_r: np.ndarray, y_pred_r: np.ndarray) -> dict:
    rmse_t = float(np.sqrt(mean_squared_error(y_true_t, y_pred_t)))
    mae_t = float(mean_absolute_error(y_true_t, y_pred_t))
    r2_t = float(r2_score(y_true_t, y_pred_t))
    r2_ratio = float(r2_score(y_true_r, y_pred_r))
    mape = float(np.mean(np.abs((y_true_t - y_pred_t) / np.maximum(y_true_t, 0.1))) * 100.0)
    return {
        "r2_tonnes": round(r2_t, 4),
        "r2_ratio": round(r2_ratio, 4),
        "rmse_t_ha": round(rmse_t, 3),
        "mae_t_ha": round(mae_t, 3),
        "mape_pct": round(mape, 2),
    }


def export_tree_compact(tree) -> list:
    """Compact flat serialization: [feature, threshold, left, right, value]."""
    t = tree.tree_
    return [
        [int(x) for x in t.feature.tolist()],
        [round(float(x), 3) for x in t.threshold.tolist()],
        [int(x) for x in t.children_left.tolist()],
        [int(x) for x in t.children_right.tolist()],
        [round(float(x[0][0]), 4) for x in t.value.tolist()],
    ]


def aggregate_feature_importance(importances: np.ndarray, schema: dict) -> list[dict]:
    label_map = {
        "rainfall_mm": "Rainfall (mm)",
        "temperature_c": "Temperature (°C)",
        "humidity_pct": "Humidity (%)",
        "soil_ph": "Soil pH",
        "nitrogen_kg_ha": "Nitrogen (N)",
        "phosphorus_kg_ha": "Phosphorus (P)",
        "potassium_kg_ha": "Potassium (K)",
        "irrigation_pct": "Irrigation (%)",
        "region": "Agro-Climatic Region",
        "soil_type": "Soil Texture",
        "season": "Growing Season",
    }
    grouped: dict[str, float] = {}
    idx = 0
    for col in schema["numeric"]:
        grouped[label_map[col]] = float(importances[idx])
        idx += 1
    for col, values in schema["categories"].items():
        grouped[label_map[col]] = float(np.sum(importances[idx : idx + len(values)]))
        idx += len(values)
    total = sum(grouped.values()) or 1.0
    return [
        {"feature": k, "importance": round(v / total * 100.0, 2)}
        for k, v in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    ]


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "crop_yield_data.csv"
    profiles_path = DATA_DIR / "crop_profiles.json"

    if not csv_path.exists() or not profiles_path.exists():
        gd.generate_dataset(DATA_DIR)

    df = pd.read_csv(csv_path)
    profiles = json.loads(profiles_path.read_text())
    global_schema = build_global_schema(profiles)
    crop_schema = build_per_crop_schema(profiles)

    base_pot = df["crop"].map({c: p["base_potential_t_ha"] for c, p in profiles["crops"].items()}).to_numpy(dtype=np.float64)
    X_global = encode_dataframe(df, global_schema)
    X_crop_all = encode_dataframe(df, crop_schema)
    y_ratio = df["yield_ratio"].to_numpy(dtype=np.float64)
    y_tonnes = df["yield_t_ha"].to_numpy(dtype=np.float64)
    crops_arr = df["crop"].to_numpy()

    idx_all = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx_all, test_size=0.2, random_state=42, stratify=crops_arr)

    yr_train, yr_test = y_ratio[idx_train], y_ratio[idx_test]
    yt_train, yt_test = y_tonnes[idx_train], y_tonnes[idx_test]
    pot_test = base_pot[idx_test]
    crop_train, crop_test = crops_arr[idx_train], crops_arr[idx_test]

    # 1. Global Linear Baseline (Ridge)
    scaler = StandardScaler()
    Xg_tr = scaler.fit_transform(X_global[idx_train])
    Xg_te = scaler.transform(X_global[idx_test])
    ridge = Ridge(alpha=2.0)
    ridge.fit(Xg_tr, yr_train)
    pred_r_ridge = np.clip(ridge.predict(Xg_te), 0.08, 1.25)
    metrics_ridge = compute_metrics(yt_test, pred_r_ridge * pot_test, yr_test, pred_r_ridge)

    # 2. Global Random Forest Regressor
    rf_global = RandomForestRegressor(n_estimators=120, max_depth=16, min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf_global.fit(X_global[idx_train], yr_train)
    pred_r_rf_g = np.clip(rf_global.predict(X_global[idx_test]), 0.08, 1.25)
    metrics_rf_g = compute_metrics(yt_test, pred_r_rf_g * pot_test, yr_test, pred_r_rf_g)

    # 3. Global Gradient Boosting Regressor
    gbr_global = GradientBoostingRegressor(n_estimators=180, max_depth=4, learning_rate=0.085, subsample=0.88, min_samples_leaf=6, random_state=42)
    gbr_global.fit(X_global[idx_train], yr_train)
    pred_r_gbr_g = np.clip(gbr_global.predict(X_global[idx_test]), 0.08, 1.25)
    metrics_gbr_g = compute_metrics(yt_test, pred_r_gbr_g * pot_test, yr_test, pred_r_gbr_g)

    # 4. Per-Crop Specialized Ensemble (75% GBR + 25% RF per crop)
    crop_models: dict[str, dict] = {}
    pred_r_ens = np.zeros_like(yr_test)
    pred_r_compact_all = np.zeros_like(yr_test)
    portable_crop_models: dict[str, dict] = {}
    imp_list = []
    per_crop_metrics = []
    crop_residual_std_ratio: dict[str, float] = {}
    cv_r2_all = []

    for crop, p in profiles["crops"].items():
        tr_mask = crop_train == crop
        te_mask = crop_test == crop
        full_mask = crops_arr == crop

        Xc_tr, yc_tr = X_crop_all[idx_train][tr_mask], yr_train[tr_mask]
        Xc_te, yc_te = X_crop_all[idx_test][te_mask], yr_test[te_mask]
        yt_c_te = yt_test[te_mask]
        pot_c = p["base_potential_t_ha"]

        gbr_c = GradientBoostingRegressor(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.095,
            subsample=0.88,
            min_samples_leaf=5,
            random_state=42,
        )
        gbr_c.fit(Xc_tr, yc_tr)

        rf_c = RandomForestRegressor(
            n_estimators=90,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )
        rf_c.fit(Xc_tr, yc_tr)

        p_gbr = np.clip(gbr_c.predict(Xc_te), 0.08, 1.25)
        p_rf = np.clip(rf_c.predict(Xc_te), 0.08, 1.25)
        p_ens = 0.78 * p_gbr + 0.22 * p_rf
        pred_r_ens[te_mask] = p_ens

        # 5-fold CV for this crop model
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.10, subsample=0.88, random_state=42),
            X_crop_all[full_mask],
            y_ratio[full_mask],
            cv=cv,
            scoring="r2",
        )
        cv_r2_all.append(float(np.mean(cv_scores)))

        imp_list.append(0.78 * gbr_c.feature_importances_ + 0.22 * rf_c.feature_importances_)

        err_r = yc_te - p_ens
        std_r = float(np.std(err_r))
        crop_residual_std_ratio[crop] = round(std_r, 4)
        yp_c_t = p_ens * pot_c
        per_crop_metrics.append(
            {
                "crop": crop,
                "test_samples": int(te_mask.sum()),
                "r2_ratio": round(float(r2_score(yc_te, p_ens)), 4),
                "cv_r2": round(float(np.mean(cv_scores)), 4),
                "rmse_t_ha": round(float(np.sqrt(mean_squared_error(yt_c_te, yp_c_t))), 3),
                "mae_t_ha": round(float(mean_absolute_error(yt_c_te, yp_c_t)), 3),
                "mape_pct": round(float(np.mean(np.abs((yt_c_te - yp_c_t) / np.maximum(yt_c_te, 0.1))) * 100.0), 2),
                "avg_yield_t_ha": round(float(np.mean(yt_c_te)), 2),
                "residual_std_ratio": crop_residual_std_ratio[crop],
            }
        )

        crop_models[crop] = {"gbr": gbr_c, "rf": rf_c}

        # Compact JS GBR export per crop (max_depth=3, 65 trees -> fast & tiny!)
        gbr_js = GradientBoostingRegressor(
            n_estimators=65,
            max_depth=3,
            learning_rate=0.125,
            subsample=0.90,
            min_samples_leaf=6,
            random_state=42,
        )
        gbr_js.fit(Xc_tr, yc_tr)
        pred_r_compact_all[te_mask] = np.clip(gbr_js.predict(Xc_te), 0.08, 1.25)
        portable_crop_models[crop] = {
            "init": round(float(gbr_js.init_.constant_[0, 0]), 5),
            "lr": round(float(gbr_js.learning_rate), 5),
            "trees": [export_tree_compact(est[0]) for est in gbr_js.estimators_],
        }

    metrics_ens = compute_metrics(yt_test, pred_r_ens * pot_test, yr_test, pred_r_ens)
    metrics_compact = compute_metrics(yt_test, pred_r_compact_all * pot_test, yr_test, pred_r_compact_all)

    avg_imp = np.mean(np.vstack(imp_list), axis=0)
    feature_importance = aggregate_feature_importance(avg_imp, crop_schema)

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(yt_test), size=min(120, len(yt_test)), replace=False)
    actual_vs_pred_sample = [
        {
            "crop": str(crop_test[i]),
            "actual_ratio": round(float(yr_test[i]), 3),
            "pred_ratio": round(float(pred_r_ens[i]), 3),
            "actual_t": round(float(yt_test[i]), 2),
            "pred_t": round(float(pred_r_ens[i] * pot_test[i]), 2),
        }
        for i in sample_idx
    ]

    bundle = {
        "global_schema": global_schema,
        "crop_schema": crop_schema,
        "profiles": profiles,
        "ridge": ridge,
        "scaler": scaler,
        "rf_global": rf_global,
        "gbr_global": gbr_global,
        "crop_models": crop_models,
        "crop_residual_std_ratio": crop_residual_std_ratio,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib")

    metrics_payload = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(idx_train)),
            "test_rows": int(len(idx_test)),
            "crops_count": len(profiles["crops"]),
            "source_note": "Agronomically calibrated synthetic dataset (8 crops, 5 soil types, 6 regions, 4 seasons). Replace data/crop_yield_data.csv to retrain on custom field or FAO data.",
        },
        "models": [
            {"id": "ridge", "name": "Ridge Regression (Linear Baseline)", **metrics_ridge},
            {"id": "rf", "name": "Global Random Forest (120 trees)", **metrics_rf_g},
            {"id": "gbr", "name": "Global Gradient Boosting (180 trees)", **metrics_gbr_g},
            {"id": "ensemble", "name": "Per-Crop GBR + RF Ensemble", **metrics_ens},
        ],
        "cv_5fold_r2_mean": round(float(np.mean(cv_r2_all)), 4),
        "cv_5fold_r2_std": round(float(np.std(cv_r2_all)), 4),
        "feature_importance": feature_importance,
        "per_crop_metrics": per_crop_metrics,
        "actual_vs_pred_sample": actual_vs_pred_sample,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    portable_model = {
        "schema": crop_schema,
        "crop_models": portable_crop_models,
        "compact_metrics": metrics_compact,
        "crop_residual_std_ratio": crop_residual_std_ratio,
        "profiles": profiles,
        "metrics_summary": {
            "dataset": metrics_payload["dataset"],
            "models": metrics_payload["models"],
            "cv_5fold_r2_mean": metrics_payload["cv_5fold_r2_mean"],
            "cv_5fold_r2_std": metrics_payload["cv_5fold_r2_std"],
            "feature_importance": feature_importance,
            "per_crop_metrics": per_crop_metrics,
            "actual_vs_pred_sample": actual_vs_pred_sample[:80],
        },
    }
    portable_text = json.dumps(portable_model, separators=(",", ":"))
    (ARTIFACTS_DIR / "portable_model.json").write_text(portable_text)

    print("=== Model Evaluation (Held-out 20% Test Set) ===")
    for m in metrics_payload["models"]:
        print(f"  {m['name']:38s} | R2(ratio)={m['r2_ratio']:.4f} | R2(t)={m['r2_tonnes']:.4f} | RMSE={m['rmse_t_ha']:.3f} | MAPE={m['mape_pct']:.2f}%")
    print(f"  Per-Crop 5-Fold CV R2(ratio)           | mean={metrics_payload['cv_5fold_r2_mean']:.4f} (+/- {metrics_payload['cv_5fold_r2_std']:.4f})")
    print(f"  Portable JS Per-Crop GBR (65x3/crop)   | R2(ratio)={metrics_compact['r2_ratio']:.4f} | R2(t)={metrics_compact['r2_tonnes']:.4f} | MAPE={metrics_compact['mape_pct']:.2f}% | size={len(portable_text)/1024:.1f} KB")
    print("Top features:", ", ".join(f"{f['feature']} ({f['importance']}%)" for f in feature_importance[:6]))


if __name__ == "__main__":
    main()
