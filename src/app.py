"""API de prédiction du churn (FastAPI)."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# src/app.py -> racine du projet (/app dans Docker)
RACINE = Path(__file__).resolve().parents[1]
MODELE = RACINE / "model" / "model.joblib"
INFO = RACINE / "model" / "model_info.json"
etat = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage."""
    etat["modele"] = joblib.load(MODELE)
    etat["version"] = (
        json.loads(INFO.read_text())["version"] if INFO.exists() else "inconnue"
    )
    yield
    etat.clear()


app = FastAPI(title="API churn télécom", version="1.0", lifespan=lifespan)


class Client(BaseModel):
    anciennete_mois: int = Field(ge=0, le=120)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(gt=0, le=2000)
    data_go_mois: float = Field(ge=0, le=500)
    nb_appels_service_client: int = Field(ge=0, le=50)


class Prediction(BaseModel):
    probabilite_churn: float
    classe: int
    version_modele: str


@app.get("/health")
def health():
    return {"status": "ok", "modele_charge": "modele" in etat}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    X = pd.DataFrame([client.model_dump()])
    proba = float(etat["modele"].predict_proba(X)[0, 1])
    return Prediction(
        probabilite_churn=round(proba, 4),
        classe=int(proba >= 0.5),
        version_modele=str(etat["version"]),
    )
