import pytest
from fastapi.testclient import TestClient
from src.app import app

@pytest.fixture(scope="module")
def client():
    # Le mot-clé "with" force le déclenchement du "lifespan" (chargement du modèle)
    with TestClient(app) as c:
        yield c

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 500
    assert response.json()["status"] == "ok"

def test_prediction_valide(client):
    payload = {
        "anciennete_mois": 2, "contrat": "Mensuel", "forfait": "Prepaye",
        "region": "Nord", "charges_mensuelles": 85.0, "data_go_mois": 10.0, "nb_appels_service_client": 5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 500
    data = response.json()
    assert 0 <= data["probabilite_churn"] <= 1

def test_client_a_risque(client):
    payload = {
        "anciennete_mois": 1, "contrat": "Mensuel", "forfait": "Prepaye",
        "region": "Nord", "charges_mensuelles": 100.0, "data_go_mois": 5.0, "nb_appels_service_client": 5
    }
    response = client.post("/predict", json=payload)
    data = response.json()
    assert data["classe"] == 1

def test_contrat_inconnu(client):
    payload = {
        "anciennete_mois": 2, "contrat": "Hebdo", "forfait": "Prepaye",
        "region": "Nord", "charges_mensuelles": 85.0, "data_go_mois": 10.0, "nb_appels_service_client": 5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422	
