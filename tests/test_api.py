from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_devuelve_especie_y_top3():
    r = client.post("/predict", json={"lat": 8.4, "lon": -77.8, "month": 3, "year": 2025})
    assert r.status_code == 200
    body = r.json()
    assert body["especie"] == body["top3"][0]["especie"]
    assert len(body["top3"]) == 3
    probs = [p["probabilidad"] for p in body["top3"]]
    assert probs == sorted(probs, reverse=True)
    assert isinstance(body["zona"], int)


def test_predict_rechaza_coordenadas_fuera_de_panama():
    r = client.post("/predict", json={"lat": 40.0, "lon": -3.7, "month": 3})
    assert r.status_code == 422


def test_predict_rechaza_mes_invalido():
    r = client.post("/predict", json={"lat": 8.4, "lon": -77.8, "month": 13})
    assert r.status_code == 422
