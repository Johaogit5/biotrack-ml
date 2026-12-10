import numpy as np
import pandas as pd

from src.data import limpiar


def _crudo():
    return pd.DataFrame([
        {"gbifID": 1, "species": "a", "decimalLatitude": 8.5, "decimalLongitude": -80.0, "year": 2020, "month": 12,
         "basisOfRecord": "HUMAN_OBSERVATION", "especie": "Jaguar"},
        {"gbifID": 1, "species": "a", "decimalLatitude": 8.5, "decimalLongitude": -80.0, "year": 2020, "month": 12,
         "basisOfRecord": "HUMAN_OBSERVATION", "especie": "Jaguar"},  # duplicado
        {"gbifID": 2, "species": "b", "decimalLatitude": 40.4, "decimalLongitude": -3.7, "year": 2020, "month": 5,
         "basisOfRecord": "HUMAN_OBSERVATION", "especie": "Jaguar"},  # fuera de Panamá
        {"gbifID": 3, "species": "c", "decimalLatitude": 9.0, "decimalLongitude": -79.5, "year": 1995, "month": 5,
         "basisOfRecord": "HUMAN_OBSERVATION", "especie": "Jaguar"},  # antes de 2000
        {"gbifID": 4, "species": "d", "decimalLatitude": None, "decimalLongitude": -79.5, "year": 2021, "month": 5,
         "basisOfRecord": "HUMAN_OBSERVATION", "especie": "Jaguar"},  # sin coordenadas
    ])


def test_limpiar_filtra_registros_invalidos():
    df = limpiar(_crudo())
    assert df["gbifID"].tolist() == [1]


def test_mes_ciclico():
    df = limpiar(_crudo())
    fila = df.iloc[0]
    assert np.isclose(fila["mes_sin"] ** 2 + fila["mes_cos"] ** 2, 1.0)
    assert np.isclose(fila["mes_cos"], 1.0)  # diciembre = 12/12 -> ángulo 2π
