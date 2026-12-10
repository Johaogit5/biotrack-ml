"""Entrena y evalúa los modelos de BioTrack ML.

1. Clasificación: ¿qué especie es más probable en un punto (lat, lon) y mes dados?
   Compara Regresión Logística vs Random Forest con validación cruzada estratificada (F1 macro).
2. Clustering: KMeans sobre coordenadas para encontrar zonas de avistamiento (k elegido por silhouette).

Uso:  python -m src.train   -> models/clasificador.joblib, models/zonas.joblib, models/metrics.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import CSV_PATH

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FEATURES = ["lat", "lon", "mes_sin", "mes_cos", "year"]
SEED = 42


def candidatos() -> dict[str, Pipeline]:
    return {
        "baseline_clase_mayoritaria": Pipeline([("modelo", DummyClassifier(strategy="most_frequent"))]),
        "regresion_logistica": Pipeline([
            ("escalar", StandardScaler()),
            ("modelo", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("modelo", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                              class_weight="balanced", random_state=SEED, n_jobs=-1)),
        ]),
    }


def entrenar_clasificador(df: pd.DataFrame) -> tuple[Pipeline, dict]:
    X, y = df[FEATURES], df["especie"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    resultados_cv = {}
    for nombre, pipe in candidatos().items():
        scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro")
        resultados_cv[nombre] = {"f1_macro_media": round(float(scores.mean()), 3),
                                 "f1_macro_std": round(float(scores.std()), 3)}
        print(f"CV {nombre}: F1 macro {scores.mean():.3f} ± {scores.std():.3f}")

    mejor_nombre = max((n for n in resultados_cv if n != "baseline_clase_mayoritaria"),
                       key=lambda n: resultados_cv[n]["f1_macro_media"])
    mejor = candidatos()[mejor_nombre].fit(X_tr, y_tr)
    pred = mejor.predict(X_te)
    etiquetas = sorted(y.unique())
    test = {
        "modelo": mejor_nombre,
        "accuracy": round(float(accuracy_score(y_te, pred)), 3),
        "f1_macro": round(float(f1_score(y_te, pred, average="macro")), 3),
        "f1_ponderado": round(float(f1_score(y_te, pred, average="weighted")), 3),
        "etiquetas": etiquetas,
        "matriz_confusion": confusion_matrix(y_te, pred, labels=etiquetas).tolist(),
        "reporte": classification_report(y_te, pred, output_dict=True, zero_division=0),
    }
    print(f"Test ({mejor_nombre}): accuracy {test['accuracy']} | F1 macro {test['f1_macro']}")
    print(classification_report(y_te, pred, zero_division=0))
    # Modelo final: se reentrena con todos los datos
    final = candidatos()[mejor_nombre].fit(X, y)
    return final, {"validacion_cruzada": resultados_cv, "test": test,
                   "n_train": int(len(X_tr)), "n_test": int(len(X_te))}


def entrenar_zonas(df: pd.DataFrame) -> tuple[Pipeline, dict]:
    coords = df[["lat", "lon"]]
    escalado = StandardScaler().fit_transform(coords)
    muestra = np.random.default_rng(SEED).choice(len(escalado), size=min(2000, len(escalado)), replace=False)
    sil = {}
    for k in range(3, 9):
        etiquetas = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(escalado)
        sil[k] = round(float(silhouette_score(escalado[muestra], etiquetas[muestra])), 3)
    mejor_k = max(sil, key=sil.get)
    print(f"Silhouette por k: {sil} -> k = {mejor_k}")
    zonas = Pipeline([("escalar", StandardScaler()),
                      ("kmeans", KMeans(n_clusters=mejor_k, n_init=10, random_state=SEED))]).fit(coords)
    df = df.assign(zona=zonas.predict(coords))
    resumen = []
    for z, g in df.groupby("zona"):
        resumen.append({
            "zona": int(z), "registros": int(len(g)),
            "centro_lat": round(float(g["lat"].mean()), 3), "centro_lon": round(float(g["lon"].mean()), 3),
            "especie_principal": g["especie"].mode().iat[0], "especies_distintas": int(g["especie"].nunique()),
        })
    return zonas, {"silhouette_por_k": sil, "k_elegido": mejor_k, "zonas": resumen}


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    MODELS_DIR.mkdir(exist_ok=True)
    clf, m_clf = entrenar_clasificador(df)
    zonas, m_zonas = entrenar_zonas(df)
    joblib.dump(clf, MODELS_DIR / "clasificador.joblib")
    joblib.dump(zonas, MODELS_DIR / "zonas.joblib")
    metrics = {"registros": int(len(df)), "especies": df["especie"].value_counts().to_dict(),
               "features": FEATURES, "clasificacion": m_clf, "clustering": m_zonas}
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Modelos y métricas guardados en {MODELS_DIR}")


if __name__ == "__main__":
    main()
