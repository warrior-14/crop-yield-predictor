from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "artifacts_apy" / "apy_hgb_model.joblib"


class APYYieldEngine:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

    def predict(self, payload: dict) -> dict:
        area = float(payload["Area"])

        row = {
            "State": payload["State"],
            "District": payload["District"],
            "Crop_Year": int(payload["Crop_Year"]),
            "Season": payload["Season"],
            "Crop": payload["Crop"],
            "Area": area,
            "Log_Area": np.log1p(area),
        }

        prediction = float(self.model.predict(pd.DataFrame([row]))[0])

        return {
            "predicted_yield": max(0.0, prediction),
            "unit": "yield per area",
            "model": "Kaggle APY HistGradientBoosting",
        }