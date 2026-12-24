"""Inference and counterfactual agronomic recommendation engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


class CropYieldEngine:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.bundle = joblib.load(artifacts_dir / "model_bundle.joblib")
        self.metrics = json.loads((artifacts_dir / "metrics.json").read_text())
        self.global_schema = self.bundle["global_schema"]
        self.crop_schema = self.bundle["crop_schema"]
        self.profiles = self.bundle["profiles"]
        self.crop_models = self.bundle["crop_models"]
        self.crop_residual_std = self.bundle["crop_residual_std_ratio"]

    def _encode_rows(self, records: list[dict[str, Any]], schema: dict) -> np.ndarray:
        df = pd.DataFrame(records)
        parts = [df[schema["numeric"]].to_numpy(dtype=np.float64)]
        for col, values in schema["categories"].items():
            series = df[col].astype(str)
            mat = np.zeros((len(df), len(values)), dtype=np.float64)
            for idx, val in enumerate(values):
                mat[:, idx] = (series == val).to_numpy(dtype=np.float64)
            parts.append(mat)
        return np.hstack(parts)

    def _predict_ratio_batch(self, records: list[dict[str, Any]], model_id: str = "ensemble") -> tuple[np.ndarray, np.ndarray]:
        n = len(records)
        if model_id in ("ridge", "rf", "gbr"):
            Xg = self._encode_rows(records, self.global_schema)
            if model_id == "ridge":
                preds = np.clip(self.bundle["ridge"].predict(self.bundle["scaler"].transform(Xg)), 0.08, 1.25)
                return preds, np.full(n, 0.08)
            if model_id == "rf":
                rf = self.bundle["rf_global"]
                preds = np.clip(rf.predict(Xg), 0.08, 1.25)
                tree_preds = np.array([t.predict(Xg) for t in rf.estimators_])
                return preds, np.std(tree_preds, axis=0)
            preds = np.clip(self.bundle["gbr_global"].predict(Xg), 0.08, 1.25)
            return preds, np.full(n, 0.06)

        # Primary: Per-crop specialized 78% GBR + 22% RF ensemble
        preds = np.zeros(n, dtype=np.float64)
        stds = np.zeros(n, dtype=np.float64)
        by_crop: dict[str, list[int]] = {}
        for i, rec in enumerate(records):
            by_crop.setdefault(rec["crop"], []).append(i)

        for crop, indices in by_crop.items():
            sub_recs = [records[i] for i in indices]
            Xc = self._encode_rows(sub_recs, self.crop_schema)
            cm = self.crop_models[crop]
            p_gbr = np.clip(cm["gbr"].predict(Xc), 0.08, 1.25)
            p_rf = np.clip(cm["rf"].predict(Xc), 0.08, 1.25)
            tree_preds = np.array([t.predict(Xc) for t in cm["rf"].estimators_])
            t_std = np.std(tree_preds, axis=0)
            for pos, orig_idx in enumerate(indices):
                preds[orig_idx] = 0.78 * p_gbr[pos] + 0.22 * p_rf[pos]
                stds[orig_idx] = t_std[pos]
        return preds, stds

    def normalize_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        crops = list(self.profiles["crops"].keys())
        regions = self.profiles["regions"]
        soils = self.profiles["soil_types"]
        seasons = self.profiles["seasons"]

        crop = str(payload.get("crop", "Rice"))
        if crop not in crops:
            raise ValueError(f"Unsupported crop '{crop}'. Expected one of: {', '.join(crops)}")
        region = str(payload.get("region", regions[0]))
        if region not in regions:
            region = regions[0]
        soil_type = str(payload.get("soil_type", soils[0]))
        if soil_type not in soils:
            soil_type = soils[0]
        season = str(payload.get("season", seasons[0]))
        if season not in seasons:
            season = seasons[0]

        def f(key: str, default: float, lo: float, hi: float) -> float:
            val = float(payload.get(key, default))
            return float(np.clip(val, lo, hi))

        return {
            "crop": crop,
            "region": region,
            "soil_type": soil_type,
            "season": season,
            "rainfall_mm": f("rainfall_mm", 900.0, 50.0, 2600.0),
            "temperature_c": f("temperature_c", 25.0, 5.0, 45.0),
            "humidity_pct": f("humidity_pct", 65.0, 15.0, 98.0),
            "soil_ph": f("soil_ph", 6.5, 4.0, 9.0),
            "nitrogen_kg_ha": f("nitrogen_kg_ha", 100.0, 0.0, 320.0),
            "phosphorus_kg_ha": f("phosphorus_kg_ha", 50.0, 0.0, 150.0),
            "potassium_kg_ha": f("potassium_kg_ha", 50.0, 0.0, 180.0),
            "irrigation_pct": f("irrigation_pct", 60.0, 0.0, 100.0),
        }

    def predict_batch(self, items: list[dict[str, Any]], model_id: str = "ensemble") -> list[dict[str, Any]]:
        normalized = [self.normalize_record(it) for it in items]
        areas = [float(max(0.05, float(it.get("area_ha", 1.0)))) for it in items]
        ratios, tree_stds = self._predict_ratio_batch(normalized, model_id=model_id)

        results = []
        for rec, area, ratio, t_std in zip(normalized, areas, ratios, tree_stds):
            p = self.profiles["crops"][rec["crop"]]
            pot = p["base_potential_t_ha"]
            pred_t = float(ratio * pot)
            emp_std = float(self.crop_residual_std.get(rec["crop"], 0.06))
            sigma = float(np.sqrt(emp_std ** 2 + (0.45 * t_std) ** 2))
            ci_low_t = max(0.05 * pot, float((ratio - 1.2816 * sigma) * pot))
            ci_high_t = min(1.25 * pot, float((ratio + 1.2816 * sigma) * pot))
            results.append(
                {
                    **rec,
                    "area_ha": round(area, 2),
                    "predicted_yield_t_ha": round(pred_t, 2),
                    "total_harvest_tonnes": round(pred_t * area, 2),
                    "ci80_low_t_ha": round(ci_low_t, 2),
                    "ci80_high_t_ha": round(ci_high_t, 2),
                    "yield_potential_pct": round(float(ratio * 100.0), 1),
                    "regional_avg_t_ha": p["regional_avg_t_ha"],
                    "vs_regional_avg_pct": round((pred_t / p["regional_avg_t_ha"] - 1.0) * 100.0, 1),
                    "est_revenue_inr": round(pred_t * area * p["price_inr_per_t"]),
                    "est_revenue_usd": round(pred_t * area * p["price_usd_per_t"]),
                }
            )
        return results

    def predict_detailed(self, payload: dict[str, Any], model_id: str = "ensemble") -> dict[str, Any]:
        rec = self.normalize_record(payload)
        area_ha = float(max(0.05, float(payload.get("area_ha", 2.0))))
        base_out = self.predict_batch([{**rec, "area_ha": area_ha}], model_id=model_id)[0]
        p = self.profiles["crops"][rec["crop"]]
        pot = p["base_potential_t_ha"]
        base_yield = base_out["predicted_yield_t_ha"]

        best_soil = max(p["preferred_soils"].items(), key=lambda kv: kv[1])[0]
        best_season = max(p["preferred_seasons"].items(), key=lambda kv: kv[1])[0]
        candidates = [
            ("Nitrogen (N)", {"nitrogen_kg_ha": p["n_opt"]}, f"Adjust Nitrogen toward {int(p['n_opt'])} kg/ha"),
            ("Phosphorus (P)", {"phosphorus_kg_ha": p["p_opt"]}, f"Target Phosphorus near {int(p['p_opt'])} kg/ha"),
            ("Potassium (K)", {"potassium_kg_ha": p["k_opt"]}, f"Balance Potassium near {int(p['k_opt'])} kg/ha"),
            ("Irrigation", {"irrigation_pct": 95.0}, "Increase irrigation coverage toward 95%"),
            ("Soil pH", {"soil_ph": p["ph_opt"]}, f"Amend soil pH closer to {p['ph_opt']:.1f}"),
            ("Growing Season", {"season": best_season}, f"Shift planting window to {best_season} season"),
            ("Soil Match", {"soil_type": best_soil}, f"Crop performs best in {best_soil} soil"),
        ]

        cf_records = [{**rec, **patch} for _, patch, _ in candidates]
        cf_ratios, _ = self._predict_ratio_batch(cf_records, model_id=model_id)

        recommendations = []
        for (factor, patch, action), cf_ratio in zip(candidates, cf_ratios):
            delta_t = float(cf_ratio * pot - base_yield)
            delta_pct = (delta_t / max(base_yield, 0.1)) * 100.0
            if delta_pct >= 1.5:
                recommendations.append(
                    {
                        "factor": factor,
                        "action": action,
                        "gain_t_ha": round(delta_t, 2),
                        "gain_pct": round(delta_pct, 1),
                        "target_patch": patch,
                    }
                )
        recommendations.sort(key=lambda r: r["gain_pct"], reverse=True)

        def gaussian_score(val: float, opt: float, tol: float) -> int:
            return int(round(np.clip(np.exp(-0.5 * ((val - opt) / tol) ** 2) * 100.0, 12.0, 100.0)))

        rain_eff = rec["rainfall_mm"] + (rec["irrigation_pct"] / 100.0) * max(0.0, p["rain_opt"] - rec["rainfall_mm"]) * 0.82
        factor_scores = [
            {"label": "Temperature", "score": gaussian_score(rec["temperature_c"], p["temp_opt"], p["temp_tol"]), "detail": f"{rec['temperature_c']:.1f}°C (opt {p['temp_opt']:.1f}°C)"},
            {"label": "Water Supply", "score": gaussian_score(rain_eff, p["rain_opt"], p["rain_tol"]), "detail": f"{int(round(rain_eff))} mm eff. (opt {int(p['rain_opt'])} mm)"},
            {"label": "Soil pH", "score": gaussian_score(rec["soil_ph"], p["ph_opt"], p["ph_tol"]), "detail": f"pH {rec['soil_ph']:.1f} (opt {p['ph_opt']:.1f})"},
            {"label": "Nitrogen (N)", "score": int(round(np.clip((1 - np.exp(-np.log(2) * rec["nitrogen_kg_ha"] / p["n_half"])) / (1 - np.exp(-np.log(2) * p["n_opt"] / p["n_half"])) * 100.0, 10.0, 100.0))), "detail": f"{int(rec['nitrogen_kg_ha'])} kg/ha (opt {int(p['n_opt'])})"},
            {"label": "P & K Balance", "score": int(round(np.clip(((min(rec["phosphorus_kg_ha"] / p["p_opt"], 1.0) + min(rec["potassium_kg_ha"] / p["k_opt"], 1.0)) / 2.0) * 100.0, 10.0, 100.0))), "detail": f"P {int(rec['phosphorus_kg_ha'])} / K {int(rec['potassium_kg_ha'])} kg/ha"},
            {"label": "Season & Soil", "score": int(round(np.clip(p["preferred_soils"].get(rec["soil_type"], 0.9) * p["preferred_seasons"].get(rec["season"], 0.9) * 90.0, 20.0, 100.0))), "detail": f"{rec['season']} · {rec['soil_type']}"},
        ]

        curves = {}
        sweep_specs = {
            "rainfall_mm": np.linspace(200, 2000, 19),
            "temperature_c": np.linspace(10, 40, 19),
            "nitrogen_kg_ha": np.linspace(0, 260, 19),
        }
        for key, grid in sweep_specs.items():
            sweep_recs = [{**rec, key: float(v)} for v in grid]
            sweep_ratios, _ = self._predict_ratio_batch(sweep_recs, model_id=model_id)
            curves[key] = [
                {"x": round(float(v), 1), "y": round(float(r * pot), 2)}
                for v, r in zip(grid, sweep_ratios)
            ]

        return {
            "prediction": base_out,
            "model_used": model_id,
            "crop_profile": {
                "base_potential_t_ha": pot,
                "regional_avg_t_ha": p["regional_avg_t_ha"],
                "temp_opt": p["temp_opt"],
                "rain_opt": p["rain_opt"],
                "ph_opt": p["ph_opt"],
                "n_opt": p["n_opt"],
                "p_opt": p["p_opt"],
                "k_opt": p["k_opt"],
                "best_soil": best_soil,
                "best_season": best_season,
            },
            "factor_scores": factor_scores,
            "recommendations": recommendations[:4],
            "sensitivity_curves": curves,
        }
