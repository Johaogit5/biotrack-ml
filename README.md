# BioTrack ML — especies amenazadas de Panamá

Continuación con machine learning de **BioTrack Panamá** (Samsung Innovation Campus 2026).
Toma avistamientos públicos de **8 especies amenazadas** en Panamá desde la API de [GBIF](https://www.gbif.org/),
entrena dos modelos con **scikit-learn** y los sirve como API con **FastAPI** dentro de **Docker**.

| Pregunta | Técnica | Resultado (test, datos reales) |
|---|---|---|
| ¿Qué especie es más probable en un punto y mes dados? | Clasificación: Regresión Logística vs Random Forest | Random Forest: **accuracy 0.939**, **F1 macro 0.686** (línea base: 0.073) |
| ¿Dónde se concentran los avistamientos? | Clustering: KMeans sobre coordenadas | **7 zonas** (silhouette 0.811) |

## Flujo

```
API GBIF ──> src/data.py ──> data/avistamientos.csv ──> src/train.py ──> models/*.joblib + metrics.json ──> app/main.py (FastAPI)
 (requests)   limpieza con Pandas/NumPy                  Pipeline, CV estratificada         versionado del modelo          /predict
```

1. **Datos** (`src/data.py`): hasta 1,200 registros por especie con coordenadas, sin problemas geoespaciales marcados por GBIF.
   Limpieza: duplicados, años 2000–2026, coordenadas fuera de Panamá. El mes se codifica de forma cíclica (seno/coseno)
   para que diciembre y enero queden cerca. Quedan **2,887 registros**.
2. **Clasificación** (`src/train.py`): variables `lat`, `lon`, `mes_sin`, `mes_cos`, `year`.
   División 80/20 estratificada y validación cruzada de 5 pliegues sobre el 80 %:

   | Modelo | F1 macro (CV) |
   |---|---|
   | Clase mayoritaria (línea base) | 0.073 |
   | Regresión logística (escalada, `class_weight="balanced"`) | 0.602 ± 0.011 |
   | Random Forest (300 árboles, `class_weight="balanced"`) | **0.671 ± 0.033** |

   Se usa **F1 macro** y no solo accuracy porque las clases están muy desbalanceadas (1,200 registros de águila harpía
   y quetzal frente a 17 de tapir): un modelo que siempre dijera "águila harpía" tendría accuracy alto y no serviría.
3. **Clustering**: KMeans sobre coordenadas escaladas, probando k = 3…8 y eligiendo el de mayor silhouette (k = 7).
   Las zonas resultantes coinciden con regiones conocidas: tierras altas de Chiriquí (quetzal), Darién (águila harpía),
   El Valle de Antón (rana dorada), la costa de Bocas del Toro (manatí) y el Pacífico de Veraguas, cerca de Coiba (tortuga carey).

## Limitaciones (honestas)

- Las especies raras (tapir: 17 registros, jaguar: 26) se predicen mal: F1 de 0.00 y 0.42 en test. Con tan pocos datos
  el modelo no tiene de dónde aprender; harían falta más fuentes (cámaras trampa, MiAmbiente).
- Los datos de GBIF reflejan **dónde se busca**, no solo dónde viven las especies (sesgo de muestreo, ciencia ciudadana).
- Se descargó un máximo de 1,200 registros por especie para no desbalancear aún más las clases.

## Cómo ejecutarlo

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt

python -m src.data                  # descarga y limpia (opcional: el CSV ya está en data/)
python -m src.train                 # entrena y guarda models/
pytest -q                           # 6 pruebas: limpieza de datos y API
uvicorn app.main:app --reload       # http://127.0.0.1:8000/docs
```

Con Docker:

```bash
docker build -t biotrack-ml .
docker run -p 8000:8000 biotrack-ml
```

Ejemplo:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"lat": 8.4, "lon": -77.8, "month": 3, "year": 2025}'
```

```json
{"especie": "Águila Harpía",
 "top3": [{"especie": "Águila Harpía", "probabilidad": 0.531},
          {"especie": "Jaguar", "probabilidad": 0.238},
          {"especie": "Guacamaya Verde", "probabilidad": 0.223}],
 "zona": 5}
```

La API valida la entrada con Pydantic: coordenadas fuera de Panamá o un mes 13 devuelven `422`.

## Estructura

```
src/data.py        descarga (requests) y limpieza (Pandas, NumPy)
src/train.py       clasificación + clustering (scikit-learn), métricas en models/metrics.json
app/main.py        API FastAPI: /health, /metrics, /predict
tests/             pytest
Dockerfile         imagen de la API (usuario sin privilegios)
```

Datos: GBIF.org, ocurrencias de *Harpia harpyja*, *Atelopus zeteki*, *Panthera onca*, *Eretmochelys imbricata*,
*Tapirus bairdii*, *Pharomachrus mocinno*, *Trichechus manatus* y *Ara ambiguus* en Panamá.

Autor: Johao Santos — Ingeniería de Software, UTP.
