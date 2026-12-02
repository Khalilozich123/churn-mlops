"""Étape 2 : registre MLflow — promotion et export du champion."""
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

from src.train import NOM_MODELE, PROJET, configurer_mlflow

EXPORT = PROJET / "model" / "model.joblib"


def promouvoir_meilleur():
    """Donne l'alias 'champion' à la version de churn-model qui a la meilleure AUC."""
    configurer_mlflow()
    client = MlflowClient()

    meilleure_version, meilleure_auc = None, -1.0
    for version in client.search_model_versions(f"name='{NOM_MODELE}'"):
        auc = client.get_run(version.run_id).data.metrics["auc"]
        print(f"version {version.version} : AUC = {auc:.4f}")
        if auc > meilleure_auc:
            meilleure_version, meilleure_auc = version.version, auc

    client.set_registered_model_alias(NOM_MODELE, "champion", meilleure_version)
    print(f"Champion : version {meilleure_version} (AUC = {meilleure_auc:.4f})")
    return {"version": meilleure_version, "auc": meilleure_auc}


def exporter_champion():
    """Sauvegarde le modèle champion dans model/model.joblib."""
    configurer_mlflow()
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")
    version = MlflowClient().get_model_version_by_alias(NOM_MODELE, "champion").version
    EXPORT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, EXPORT)
    # version du champion, lue par l'API (src/app.py)
    (EXPORT.parent / "version.txt").write_text(f"{NOM_MODELE} v{version}\n")
    print(f"Champion exporté : {EXPORT}")
    return str(EXPORT)


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
