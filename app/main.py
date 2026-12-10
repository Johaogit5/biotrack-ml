"""API de BioTrack ML (FastAPI).

Ejecutar:  uvicorn app.main:app --reload   ->  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

app = FastAPI(
    title="BioTrack ML",
    description="Predice la especie amenazada más probable y la zona de avistamiento para un punto de Panamá.",
    version="1.0.0",
)


class Consulta(BaseModel):
    lat: float = Field(..., ge=7.0, le=9.8, description="Latitud (Panamá)", examples=[8.4])
    lon: float = Field(..., ge=-83.2, le=-77.1, description="Longitud (Panamá)", examples=[-77.8])
    month: int = Field(..., ge=1, le=12, description="Mes del avistamiento", examples=[3])
    year: int = Field(2026, ge=2000, le=2030, description="Año del avistamiento")


class Probabilidad(BaseModel):
    especie: str
    probabilidad: float


class Prediccion(BaseModel):
    especie: str
    top3: list[Probabilidad]
    zona: int


@lru_cache
def modelos():
    clf = joblib.load(MODELS_DIR / "clasificador.joblib")
    zonas = joblib.load(MODELS_DIR / "zonas.joblib")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return clf, zonas, metrics


@app.get("/health")
def health() -> dict:
    _, _, metrics = modelos()
    return {"status": "ok", "modelo": metrics["clasificacion"]["test"]["modelo"]}


@app.get("/metrics")
def metricas() -> dict:
    _, _, metrics = modelos()
    test = metrics["clasificacion"]["test"]
    return {"registros": metrics["registros"], "modelo": test["modelo"], "accuracy": test["accuracy"],
            "f1_macro": test["f1_macro"], "zonas": metrics["clustering"]["k_elegido"]}


@app.post("/predict", response_model=Prediccion)
def predecir(q: Consulta) -> Prediccion:
    clf, zonas, _ = modelos()
    x = pd.DataFrame([{
        "lat": q.lat, "lon": q.lon, "year": q.year,
        "mes_sin": np.sin(2 * np.pi * q.month / 12), "mes_cos": np.cos(2 * np.pi * q.month / 12),
    }])[["lat", "lon", "mes_sin", "mes_cos", "year"]]
    proba = clf.predict_proba(x)[0]
    orden = np.argsort(proba)[::-1][:3]
    top3 = [Probabilidad(especie=str(clf.classes_[i]), probabilidad=round(float(proba[i]), 3)) for i in orden]
    zona = int(zonas.predict(pd.DataFrame([{"lat": q.lat, "lon": q.lon}]))[0])
    return Prediccion(especie=top3[0].especie, top3=top3, zona=zona)
