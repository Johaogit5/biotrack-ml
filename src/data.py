"""Descarga y limpieza de avistamientos de 8 especies amenazadas en Panamá (API pública de GBIF).

Uso:  python -m src.data          -> genera data/avistamientos.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL_GBIF = "https://api.gbif.org/v1/occurrence/search"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "avistamientos.csv"

ESPECIES = {
    "Águila Harpía": "Harpia harpyja",
    "Rana Dorada": "Atelopus zeteki",
    "Jaguar": "Panthera onca",
    "Tortuga Carey": "Eretmochelys imbricata",
    "Tapir Centroamericano": "Tapirus bairdii",
    "Quetzal Resplandeciente": "Pharomachrus mocinno",
    "Manatí Antillano": "Trichechus manatus",
    "Guacamaya Verde": "Ara ambiguus",
}

# Caja aproximada del territorio de Panamá (incluye aguas costeras): descarta coordenadas erróneas.
LAT_RANGO = (7.0, 9.8)
LON_RANGO = (-83.2, -77.1)

COLUMNAS = ["gbifID", "species", "decimalLatitude", "decimalLongitude", "year", "month", "basisOfRecord"]


def descargar(max_por_especie: int = 1200, page: int = 300) -> pd.DataFrame:
    filas = []
    for comun, cientifico in ESPECIES.items():
        offset = 0
        while offset < max_por_especie:
            r = requests.get(URL_GBIF, timeout=30, params={
                "country": "PA", "scientificName": cientifico, "hasCoordinate": "true",
                "hasGeospatialIssue": "false", "limit": page, "offset": offset,
            })
            r.raise_for_status()
            payload = r.json()
            for rec in payload.get("results", []):
                fila = {c: rec.get(c) for c in COLUMNAS}
                fila["especie"] = comun
                filas.append(fila)
            if payload.get("endOfRecords", True):
                break
            offset += page
        print(f"{comun}: {sum(f['especie'] == comun for f in filas)} registros")
    return pd.DataFrame(filas)


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["decimalLatitude", "decimalLongitude", "year", "month"]).copy()
    df = df.drop_duplicates(subset="gbifID")
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df = df[(df["year"] >= 2000) & (df["year"] <= 2026)]
    dentro = (
        df["decimalLatitude"].between(*LAT_RANGO) & df["decimalLongitude"].between(*LON_RANGO)
    )
    df = df[dentro]
    # Codificación cíclica del mes (diciembre y enero quedan cerca)
    df["mes_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["mes_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df = df.rename(columns={"decimalLatitude": "lat", "decimalLongitude": "lon"})
    return df[["gbifID", "especie", "lat", "lon", "year", "month", "mes_sin", "mes_cos", "basisOfRecord"]].reset_index(drop=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    crudo = descargar()
    limpio = limpiar(crudo)
    limpio.to_csv(CSV_PATH, index=False, encoding="utf-8")
    print(f"Crudos: {len(crudo)} | limpios: {len(limpio)} -> {CSV_PATH}")
    print(limpio["especie"].value_counts().to_string())
