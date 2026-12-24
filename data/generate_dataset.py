"""Generate a realistic agronomic crop yield dataset for ML training.

Note: This script synthesizes physically grounded crop-response records using
crop-specific optimal temperature, rainfall, soil pH, NPK Mitscherlich curves,
soil-texture compatibility, humidity/pest interactions, and seasonal factors
so the ML pipeline learns genuine non-linear interactions across 8 major crops.
Replace data/crop_yield_data.csv with field/FAO records to retrain on custom data.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
ROWS_PER_CROP = 550

# Agronomic crop profiles calibrated around real-world Indian & global averages
# Yield units: metric tonnes per hectare (t/ha)
CROP_PROFILES: dict[str, dict] = {
    "Rice": {
        "base_potential_t_ha": 6.4,
        "regional_avg_t_ha": 4.1,
        "temp_opt": 26.5,
        "temp_tol": 6.0,
        "rain_opt": 1350.0,
        "rain_tol": 480.0,
        "ph_opt": 6.0,
        "ph_tol": 1.1,
        "hum_opt": 78.0,
        "n_half": 55.0,
        "p_half": 24.0,
        "k_half": 28.0,
        "n_opt": 135.0,
        "p_opt": 60.0,
        "k_opt": 55.0,
        "preferred_soils": {"Clay": 1.05, "Alluvial": 1.04, "Loamy": 0.98, "Black": 0.92, "Sandy Loam": 0.84},
        "preferred_seasons": {"Kharif": 1.05, "Rabi": 0.96, "Zaid": 0.86, "Annual": 0.95},
        "water_sensitivity": 0.92,
        "price_usd_per_t": 340,
        "price_inr_per_t": 23200,
    },
    "Wheat": {
        "base_potential_t_ha": 5.8,
        "regional_avg_t_ha": 3.55,
        "temp_opt": 18.0,
        "temp_tol": 5.5,
        "rain_opt": 520.0,
        "rain_tol": 230.0,
        "ph_opt": 6.7,
        "ph_tol": 1.0,
        "hum_opt": 55.0,
        "n_half": 52.0,
        "p_half": 25.0,
        "k_half": 24.0,
        "n_opt": 130.0,
        "p_opt": 60.0,
        "k_opt": 45.0,
        "preferred_soils": {"Alluvial": 1.06, "Loamy": 1.03, "Clay": 0.96, "Black": 0.94, "Sandy Loam": 0.88},
        "preferred_seasons": {"Rabi": 1.08, "Kharif": 0.72, "Zaid": 0.76, "Annual": 0.90},
        "water_sensitivity": 0.78,
        "price_usd_per_t": 285,
        "price_inr_per_t": 24250,
    },
    "Maize": {
        "base_potential_t_ha": 8.6,
        "regional_avg_t_ha": 5.1,
        "temp_opt": 24.5,
        "temp_tol": 6.5,
        "rain_opt": 760.0,
        "rain_tol": 290.0,
        "ph_opt": 6.4,
        "ph_tol": 1.0,
        "hum_opt": 62.0,
        "n_half": 60.0,
        "p_half": 26.0,
        "k_half": 26.0,
        "n_opt": 150.0,
        "p_opt": 65.0,
        "k_opt": 55.0,
        "preferred_soils": {"Loamy": 1.06, "Alluvial": 1.03, "Sandy Loam": 0.96, "Black": 0.95, "Clay": 0.86},
        "preferred_seasons": {"Kharif": 1.04, "Rabi": 1.02, "Zaid": 0.91, "Annual": 0.96},
        "water_sensitivity": 0.75,
        "price_usd_per_t": 230,
        "price_inr_per_t": 22250,
    },
    "Cotton": {
        "base_potential_t_ha": 3.1,
        "regional_avg_t_ha": 1.85,
        "temp_opt": 28.0,
        "temp_tol": 6.0,
        "rain_opt": 680.0,
        "rain_tol": 280.0,
        "ph_opt": 7.0,
        "ph_tol": 1.2,
        "hum_opt": 52.0,
        "n_half": 46.0,
        "p_half": 20.0,
        "k_half": 24.0,
        "n_opt": 110.0,
        "p_opt": 50.0,
        "k_opt": 55.0,
        "preferred_soils": {"Black": 1.08, "Alluvial": 1.0, "Loamy": 0.98, "Sandy Loam": 0.92, "Clay": 0.88},
        "preferred_seasons": {"Kharif": 1.06, "Zaid": 0.86, "Rabi": 0.80, "Annual": 0.95},
        "water_sensitivity": 0.68,
        "price_usd_per_t": 1520,
        "price_inr_per_t": 71200,
    },
    "Sugarcane": {
        "base_potential_t_ha": 102.0,
        "regional_avg_t_ha": 71.5,
        "temp_opt": 28.5,
        "temp_tol": 6.2,
        "rain_opt": 1480.0,
        "rain_tol": 470.0,
        "ph_opt": 6.6,
        "ph_tol": 1.1,
        "hum_opt": 72.0,
        "n_half": 75.0,
        "p_half": 32.0,
        "k_half": 42.0,
        "n_opt": 220.0,
        "p_opt": 80.0,
        "k_opt": 110.0,
        "preferred_soils": {"Alluvial": 1.06, "Loamy": 1.04, "Black": 1.01, "Clay": 0.93, "Sandy Loam": 0.86},
        "preferred_seasons": {"Annual": 1.08, "Kharif": 0.96, "Rabi": 0.94, "Zaid": 0.88},
        "water_sensitivity": 0.90,
        "price_usd_per_t": 44,
        "price_inr_per_t": 3400,
    },
    "Soybean": {
        "base_potential_t_ha": 3.4,
        "regional_avg_t_ha": 1.95,
        "temp_opt": 25.0,
        "temp_tol": 5.8,
        "rain_opt": 780.0,
        "rain_tol": 270.0,
        "ph_opt": 6.3,
        "ph_tol": 0.95,
        "hum_opt": 65.0,
        "n_half": 24.0,  # nitrogen-fixing legume
        "p_half": 26.0,
        "k_half": 26.0,
        "n_opt": 45.0,
        "p_opt": 65.0,
        "k_opt": 50.0,
        "preferred_soils": {"Black": 1.06, "Loamy": 1.03, "Alluvial": 1.0, "Sandy Loam": 0.90, "Clay": 0.88},
        "preferred_seasons": {"Kharif": 1.06, "Rabi": 0.88, "Zaid": 0.86, "Annual": 0.94},
        "water_sensitivity": 0.72,
        "price_usd_per_t": 460,
        "price_inr_per_t": 48920,
    },
    "Potato": {
        "base_potential_t_ha": 33.5,
        "regional_avg_t_ha": 22.8,
        "temp_opt": 17.5,
        "temp_tol": 5.0,
        "rain_opt": 580.0,
        "rain_tol": 240.0,
        "ph_opt": 5.6,
        "ph_tol": 0.85,
        "hum_opt": 68.0,
        "n_half": 58.0,
        "p_half": 30.0,
        "k_half": 40.0,
        "n_opt": 145.0,
        "p_opt": 75.0,
        "k_opt": 110.0,
        "preferred_soils": {"Sandy Loam": 1.07, "Loamy": 1.05, "Alluvial": 1.0, "Black": 0.88, "Clay": 0.78},
        "preferred_seasons": {"Rabi": 1.07, "Zaid": 0.86, "Kharif": 0.80, "Annual": 0.92},
        "water_sensitivity": 0.84,
        "price_usd_per_t": 195,
        "price_inr_per_t": 16500,
    },
    "Groundnut": {
        "base_potential_t_ha": 3.5,
        "regional_avg_t_ha": 2.05,
        "temp_opt": 27.0,
        "temp_tol": 5.5,
        "rain_opt": 640.0,
        "rain_tol": 260.0,
        "ph_opt": 6.2,
        "ph_tol": 0.95,
        "hum_opt": 58.0,
        "n_half": 22.0,  # nitrogen-fixing legume
        "p_half": 24.0,
        "k_half": 24.0,
        "n_opt": 40.0,
        "p_opt": 60.0,
        "k_opt": 50.0,
        "preferred_soils": {"Sandy Loam": 1.08, "Loamy": 1.03, "Alluvial": 0.98, "Black": 0.93, "Clay": 0.76},
        "preferred_seasons": {"Kharif": 1.05, "Zaid": 0.98, "Rabi": 0.92, "Annual": 0.95},
        "water_sensitivity": 0.66,
        "price_usd_per_t": 780,
        "price_inr_per_t": 67830,
    },
}

SOIL_TYPES = ["Alluvial", "Loamy", "Black", "Clay", "Sandy Loam"]
SEASONS = ["Kharif", "Rabi", "Zaid", "Annual"]
REGIONS = [
    "Indo-Gangetic Plain",
    "Deccan Plateau",
    "Coastal Delta",
    "Semi-Arid West",
    "Central Highlands",
    "Southern Uplands",
]

REGION_MODIFIERS = {
    "Indo-Gangetic Plain": 1.04,
    "Deccan Plateau": 0.98,
    "Coastal Delta": 1.03,
    "Semi-Arid West": 0.93,
    "Central Highlands": 0.99,
    "Southern Uplands": 1.01,
}


def compute_expected_yield(
    crop: str,
    soil_type: str,
    season: str,
    region: str,
    rainfall_mm: np.ndarray,
    temperature_c: np.ndarray,
    humidity_pct: np.ndarray,
    soil_ph: np.ndarray,
    nitrogen: np.ndarray,
    phosphorus: np.ndarray,
    potassium: np.ndarray,
    irrigation_pct: np.ndarray,
) -> np.ndarray:
    """Compute agronomically grounded crop yield (t/ha) from field inputs."""
    p = CROP_PROFILES[crop]

    # Temperature bell curve (sharper drop under extreme heat stress)
    temp_diff = temperature_c - p["temp_opt"]
    temp_scale = np.where(temp_diff > 0, p["temp_tol"] * 0.88, p["temp_tol"] * 1.12)
    f_temp = np.exp(-0.5 * (temp_diff / temp_scale) ** 2)
    f_temp = np.clip(f_temp, 0.22, 1.0)

    # Effective water combines rainfall + irrigation buffering drought deficits
    irr_frac = np.clip(irrigation_pct / 100.0, 0.0, 1.0)
    rain_deficit = np.maximum(0.0, p["rain_opt"] - rainfall_mm)
    effective_water = rainfall_mm + irr_frac * rain_deficit * 0.82
    water_diff = effective_water - p["rain_opt"]
    # Flood/waterlogging hurts less abruptly than severe drought
    water_scale = np.where(water_diff < 0, p["rain_tol"] * 0.82, p["rain_tol"] * 1.32)
    f_water_raw = np.exp(-0.5 * (water_diff / water_scale) ** 2)
    f_water = (1.0 - p["water_sensitivity"]) * 0.65 + p["water_sensitivity"] * f_water_raw + (1.0 - p["water_sensitivity"]) * 0.35 * f_water_raw
    f_water = np.clip(f_water, 0.25, 1.0)

    # Soil pH availability curve
    f_ph = np.exp(-0.5 * ((soil_ph - p["ph_opt"]) / p["ph_tol"]) ** 2)
    f_ph = np.clip(0.45 + 0.55 * f_ph, 0.35, 1.0)

    # Mitscherlich diminishing returns + slight toxicity/lodging penalty if massively over-applied
    f_n = (1.0 - np.exp(-np.log(2) * np.maximum(nitrogen, 0) / p["n_half"])) * 1.12
    n_excess = np.maximum(0.0, nitrogen - p["n_opt"] * 1.55) / p["n_opt"]
    f_n = np.clip(f_n - 0.08 * n_excess, 0.25, 1.04)

    f_p = np.clip((1.0 - np.exp(-np.log(2) * np.maximum(phosphorus, 0) / p["p_half"])) * 1.10, 0.35, 1.03)
    f_k = np.clip((1.0 - np.exp(-np.log(2) * np.maximum(potassium, 0) / p["k_half"])) * 1.10, 0.35, 1.03)

    # Nutrient blend (weighted geometric + Liebig minimum blend)
    nut_geom = (f_n ** 0.48) * (f_p ** 0.26) * (f_k ** 0.26)
    nut_min = np.minimum(np.minimum(f_n, f_p), f_k)
    f_npk = 0.68 * nut_geom + 0.32 * nut_min

    # Humidity & fungal disease stress interaction
    hum_diff = np.abs(humidity_pct - p["hum_opt"])
    disease_penalty = np.where(
        (humidity_pct > 82) & (temperature_c > 23),
        0.008 * (humidity_pct - 82),
        0.0,
    )
    f_hum = np.clip(1.0 - 0.004 * np.maximum(0.0, hum_diff - 12.0) - disease_penalty, 0.72, 1.0)

    # Soil, season, and region modifiers
    s_mod = np.array([p["preferred_soils"].get(s, 0.92) for s in soil_type]) if isinstance(soil_type, np.ndarray) else p["preferred_soils"].get(soil_type, 0.92)
    sea_mod = np.array([p["preferred_seasons"].get(s, 0.92) for s in season]) if isinstance(season, np.ndarray) else p["preferred_seasons"].get(season, 0.92)
    reg_mod = np.array([REGION_MODIFIERS.get(r, 1.0) for r in region]) if isinstance(region, np.ndarray) else REGION_MODIFIERS.get(region, 1.0)

    # Subtle irrigation boost on nutrient uptake efficiency
    irr_bonus = 0.92 + 0.12 * irr_frac

    raw_ratio = f_temp * f_water * f_ph * f_npk * f_hum * s_mod * sea_mod * reg_mod * irr_bonus
    return np.clip(raw_ratio * p["base_potential_t_ha"], 0.12 * p["base_potential_t_ha"], 1.18 * p["base_potential_t_ha"])


def generate_dataset(output_dir: Path) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    frames = []

    for crop, p in CROP_PROFILES.items():
        n = ROWS_PER_CROP

        # Sample realistic conditions centered loosely around crop zone with wide variance
        temperature = np.clip(rng.normal(p["temp_opt"], 6.0, n), 7.0, 42.0)
        rainfall = np.clip(rng.normal(p["rain_opt"] * 0.92, p["rain_tol"] * 0.85, n), 120.0, 2400.0)
        humidity = np.clip(rng.normal(p["hum_opt"], 15.0, n), 22.0, 96.0)
        soil_ph = np.clip(rng.normal(p["ph_opt"], 0.95, n), 4.2, 8.8)

        nitrogen = np.clip(rng.normal(p["n_opt"] * 0.88, p["n_opt"] * 0.42, n), 0.0, 320.0)
        phosphorus = np.clip(rng.normal(p["p_opt"] * 0.88, p["p_opt"] * 0.40, n), 0.0, 140.0)
        potassium = np.clip(rng.normal(p["k_opt"] * 0.88, p["k_opt"] * 0.40, n), 0.0, 180.0)
        irrigation = np.clip(rng.uniform(0.0, 100.0, n), 0.0, 100.0)

        soil_type = rng.choice(SOIL_TYPES, size=n)
        season_weights = np.array([p["preferred_seasons"][s] for s in SEASONS])
        season_probs = (season_weights ** 3) / np.sum(season_weights ** 3)
        season = rng.choice(SEASONS, size=n, p=season_probs)
        region = rng.choice(REGIONS, size=n)

        expected = compute_expected_yield(
            crop=crop,
            soil_type=soil_type,
            season=season,
            region=region,
            rainfall_mm=rainfall,
            temperature_c=temperature,
            humidity_pct=humidity,
            soil_ph=soil_ph,
            nitrogen=nitrogen,
            phosphorus=phosphorus,
            potassium=potassium,
            irrigation_pct=irrigation,
        )

        # Realistic field-to-field noise (seed genetics, pest outbreaks, timing) ~5.5%
        noise = rng.normal(1.0, 0.055, n)
        yield_t_ha = np.round(np.clip(expected * noise, 0.08 * p["base_potential_t_ha"], 1.25 * p["base_potential_t_ha"]), 2)

        df_crop = pd.DataFrame(
            {
                "crop": crop,
                "region": region,
                "soil_type": soil_type,
                "season": season,
                "rainfall_mm": np.round(rainfall, 1),
                "temperature_c": np.round(temperature, 1),
                "humidity_pct": np.round(humidity, 1),
                "soil_ph": np.round(soil_ph, 2),
                "nitrogen_kg_ha": np.round(nitrogen, 1),
                "phosphorus_kg_ha": np.round(phosphorus, 1),
                "potassium_kg_ha": np.round(potassium, 1),
                "irrigation_pct": np.round(irrigation, 1),
                "yield_t_ha": yield_t_ha,
                "yield_ratio": np.round(yield_t_ha / p["base_potential_t_ha"], 4),
            }
        )
        frames.append(df_crop)

    full_df = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "crop_yield_data.csv"
    full_df.to_csv(csv_path, index=False)

    profiles_path = output_dir / "crop_profiles.json"
    profiles_path.write_text(
        json.dumps(
            {
                "crops": CROP_PROFILES,
                "soil_types": SOIL_TYPES,
                "seasons": SEASONS,
                "regions": REGIONS,
                "region_modifiers": REGION_MODIFIERS,
            },
            indent=2,
        )
    )
    print(f"Generated {len(full_df)} rows across {len(CROP_PROFILES)} crops -> {csv_path}")
    return full_df


if __name__ == "__main__":
    generate_dataset(Path(__file__).resolve().parent)
