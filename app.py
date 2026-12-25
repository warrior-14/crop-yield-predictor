"""FastAPI server for the AgriYield AI crop yield prediction website."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any
from ml.apy_predictor import APYYieldEngine

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml.advisor import CropYieldEngine

ROOT = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT / "public"

app = FastAPI(title="AgriYield AI — Crop Yield Prediction API", version="1.0.0")
engine: CropYieldEngine | None = None
app = FastAPI(title="AgriYield AI — Crop Yield Prediction API", version="1.0.0")
engine: CropYieldEngine | None = None
apy_engine: APYYieldEngine | None = None


def get_engine() -> CropYieldEngine:
    global engine
    if engine is None:
        engine = CropYieldEngine()
    return engine
apy_engine: APYYieldEngine | None = None


def get_apy_engine() -> APYYieldEngine:
    global apy_engine
    if apy_engine is None:
        apy_engine = APYYieldEngine()
    return apy_engine

class APYPredictionRequest(BaseModel):
    State: str
    District: str
    Crop_Year: int
    Season: str
    Crop: str
    Area: float = Field(gt=0)


class PredictionRequest(BaseModel):
    crop: str = Field(default="Rice")
    region: str = Field(default="Indo-Gangetic Plain")
    soil_type: str = Field(default="Alluvial")
    season: str = Field(default="Kharif")
    area_ha: float = Field(default=2.5, ge=0.05, le=100000.0)
    rainfall_mm: float = Field(default=1150.0, ge=50.0, le=2600.0)
    temperature_c: float = Field(default=27.0, ge=5.0, le=45.0)
    humidity_pct: float = Field(default=74.0, ge=15.0, le=98.0)
    soil_ph: float = Field(default=6.2, ge=4.0, le=9.0)
    nitrogen_kg_ha: float = Field(default=110.0, ge=0.0, le=320.0)
    phosphorus_kg_ha: float = Field(default=48.0, ge=0.0, le=150.0)
    potassium_kg_ha: float = Field(default=45.0, ge=0.0, le=180.0)
    irrigation_pct: float = Field(default=65.0, ge=0.0, le=100.0)
    model_id: str = Field(default="ensemble")


class BatchJsonRequest(BaseModel):
    records: list[dict[str, Any]]
    model_id: str = Field(default="ensemble")


@app.get("/api/health")
def health() -> dict[str, str]:
    get_engine()
    return {"status": "ok"}


@app.get("/api/metadata")
def metadata() -> dict[str, Any]:
    eng = get_engine()
    return {
        "crops": list(eng.profiles["crops"].keys()),
        "crop_profiles": eng.profiles["crops"],
        "regions": eng.profiles["regions"],
        "soil_types": eng.profiles["soil_types"],
        "seasons": eng.profiles["seasons"],
        "metrics": eng.metrics,
    }


@app.post("/api/predict")
def predict(req: PredictionRequest) -> dict[str, Any]:
    eng = get_engine()
    try:
        return eng.predict_detailed(req.model_dump(), model_id=req.model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict-apy")
def predict_apy(req: APYPredictionRequest) -> dict[str, Any]:
    try:
        return get_apy_engine().predict(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
@app.post("/api/batch-predict")
def batch_predict(req: BatchJsonRequest) -> dict[str, Any]:
    eng = get_engine()
    if not req.records:
        raise HTTPException(status_code=400, detail="Provide at least one record.")
    if len(req.records) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 records per request.")
    try:
        rows = eng.predict_batch(req.records, model_id=req.model_id)
        return {"count": len(rows), "results": rows}
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/batch-csv")
async def batch_csv(file: UploadFile = File(...), model_id: str = "ensemble") -> JSONResponse:
    eng = get_engine()
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(text))
    records = [row for row in reader if row.get("crop")]
    if not records:
        raise HTTPException(status_code=400, detail="No valid rows found. Ensure a 'crop' column is present.")
    if len(records) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 rows per upload.")

    try:
        rows = eng.predict_batch(records, model_id=model_id)
        return JSONResponse({"count": len(rows), "results": rows})
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/sample-csv")
def sample_csv() -> StreamingResponse:
    buf = io.StringIO()
    cols = [
        "crop", "region", "soil_type", "season", "area_ha",
        "rainfall_mm", "temperature_c", "humidity_pct", "soil_ph",
        "nitrogen_kg_ha", "phosphorus_kg_ha", "potassium_kg_ha", "irrigation_pct",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    writer.writerows([
        {"crop": "Rice", "region": "Indo-Gangetic Plain", "soil_type": "Alluvial", "season": "Kharif", "area_ha": 4.0, "rainfall_mm": 1220, "temperature_c": 27, "humidity_pct": 78, "soil_ph": 6.1, "nitrogen_kg_ha": 120, "phosphorus_kg_ha": 50, "potassium_kg_ha": 48, "irrigation_pct": 80},
        {"crop": "Wheat", "region": "Indo-Gangetic Plain", "soil_type": "Loamy", "season": "Rabi", "area_ha": 6.5, "rainfall_mm": 480, "temperature_c": 18, "humidity_pct": 54, "soil_ph": 6.7, "nitrogen_kg_ha": 115, "phosphorus_kg_ha": 55, "potassium_kg_ha": 40, "irrigation_pct": 85},
        {"crop": "Cotton", "region": "Deccan Plateau", "soil_type": "Black", "season": "Kharif", "area_ha": 5.0, "rainfall_mm": 640, "temperature_c": 29, "humidity_pct": 52, "soil_ph": 7.1, "nitrogen_kg_ha": 95, "phosphorus_kg_ha": 42, "potassium_kg_ha": 48, "irrigation_pct": 45},
        {"crop": "Sugarcane", "region": "Southern Uplands", "soil_type": "Alluvial", "season": "Annual", "area_ha": 3.0, "rainfall_mm": 1350, "temperature_c": 28, "humidity_pct": 72, "soil_ph": 6.6, "nitrogen_kg_ha": 200, "phosphorus_kg_ha": 70, "potassium_kg_ha": 95, "irrigation_pct": 90},
        {"crop": "Soybean", "region": "Central Highlands", "soil_type": "Black", "season": "Kharif", "area_ha": 8.0, "rainfall_mm": 740, "temperature_c": 25, "humidity_pct": 66, "soil_ph": 6.4, "nitrogen_kg_ha": 40, "phosphorus_kg_ha": 58, "potassium_kg_ha": 45, "irrigation_pct": 35},
        {"crop": "Potato", "region": "Indo-Gangetic Plain", "soil_type": "Sandy Loam", "season": "Rabi", "area_ha": 2.0, "rainfall_mm": 520, "temperature_c": 17, "humidity_pct": 68, "soil_ph": 5.7, "nitrogen_kg_ha": 135, "phosphorus_kg_ha": 70, "potassium_kg_ha": 100, "irrigation_pct": 88},
    ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_fields.csv"},
    )


app.mount("/assets", StaticFiles(directory=str(PUBLIC_DIR / "assets")), name="assets")
app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(PUBLIC_DIR / "index.html"))
