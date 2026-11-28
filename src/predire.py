"""Étape 5 : consommer le modèle champion depuis le registre MLflow."""
import mlflow
import pandas as pd

from src.train import COLONNES_CAT, COLONNES_NUM, DONNEES, NOM_MODELE, configurer_mlflow

configurer_mlflow()
modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")

clients = pd.read_csv(DONNEES).sample(3, random_state=1)
clients["proba_churn"] = modele.predict_proba(clients[COLONNES_NUM + COLONNES_CAT])[:, 1]

colonnes = ["client_id", "anciennete_mois", "contrat", "charges_mensuelles",
            "nb_appels_service_client", "churn", "proba_churn"]
print(clients[colonnes].round(3).to_string(index=False))
