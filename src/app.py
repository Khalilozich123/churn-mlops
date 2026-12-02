"""API de prédiction du churn : sert le modèle champion exporté."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DOSSIER_MODELE = Path(__file__).resolve().parents[1] / "model"
SEUIL = 0.5
ressources = {}


class Client(BaseModel):
    """Données d'un client, validées avant d'atteindre le modèle."""
    anciennete_mois: int = Field(ge=0, le=120, description="Ancienneté en mois")
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Nord", "Centre", "Sud", "Oriental"]
    charges_mensuelles: float = Field(gt=0, le=2000, description="Facture mensuelle (MAD)")
    data_go_mois: float = Field(ge=0, le=500, description="Consommation de données (Go)")
    nb_appels_service_client: int = Field(ge=0, le=50)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "anciennete_mois": 3, "contrat": "Mensuel", "forfait": "Prepaye",
                "region": "Nord", "charges_mensuelles": 350.0, "data_go_mois": 12.5,
                "nb_appels_service_client": 5,
            }]
        }
    }


class Prediction(BaseModel):
    probabilite_churn: float
    classe: int  # 1 = client à risque de départ
    version_modele: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage de l'API."""
    ressources["modele"] = joblib.load(DOSSIER_MODELE / "model.joblib")
    fichier_version = DOSSIER_MODELE / "version.txt"
    ressources["version"] = (fichier_version.read_text().strip()
                             if fichier_version.exists() else "inconnue")
    yield
    ressources.clear()


app = FastAPI(title="API churn télécom", version="1.0", lifespan=lifespan)


def predire(clients: list[Client]) -> list[Prediction]:
    X = pd.DataFrame([c.model_dump() for c in clients])
    probas = ressources["modele"].predict_proba(X)[:, 1]
    return [Prediction(probabilite_churn=round(float(p), 4), classe=int(p >= SEUIL),
                       version_modele=ressources["version"]) for p in probas]


@app.get("/health")
def health():
    return {"status": "ok", "modele_charge": "modele" in ressources,
            "version_modele": ressources.get("version")}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    return predire([client])[0]


@app.post("/predict_batch", response_model=list[Prediction])
def predict_batch(clients: list[Client]):
    """Bonus : plusieurs clients en une seule requête."""
    if not 1 <= len(clients) <= 1000:
        raise HTTPException(status_code=422, detail="Envoyez entre 1 et 1000 clients.")
    return predire(clients)
