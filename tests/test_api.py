"""Tests de l'API de prédiction."""
import pytest
from fastapi.testclient import TestClient

from src.app import app

CLIENT_A_RISQUE = {
    "anciennete_mois": 2, "contrat": "Mensuel", "forfait": "Prepaye", "region": "Nord",
    "charges_mensuelles": 300.0, "data_go_mois": 10.0, "nb_appels_service_client": 5,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # le "with" déclenche le chargement du modèle
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["modele_charge"] is True


def test_prediction_est_une_probabilite(client):
    r = client.post("/predict", json=CLIENT_A_RISQUE)
    assert r.status_code == 200
    assert 0.0 <= r.json()["probabilite_churn"] <= 1.0


def test_client_recent_mensuel_est_a_risque(client):
    r = client.post("/predict", json=CLIENT_A_RISQUE)
    assert r.json()["classe"] == 1


def test_contrat_inconnu_renvoie_422(client):
    r = client.post("/predict", json={**CLIENT_A_RISQUE, "contrat": "Hebdo"})
    assert r.status_code == 422


def test_predict_batch(client):
    r = client.post("/predict_batch", json=[CLIENT_A_RISQUE, CLIENT_A_RISQUE])
    assert r.status_code == 200
    assert len(r.json()) == 2
