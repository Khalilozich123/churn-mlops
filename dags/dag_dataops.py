"""DAG DataOps : extraire -> nettoyer -> valider -> publier."""
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

# Racine du projet (le dossier qui contient dags/, src/, data/)
PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET))

BRUT = PROJET / "data" / "raw" / "clients.csv"
TRAVAIL = PROJET / "data" / "interim"
PUBLIE = PROJET / "data" / "processed" / "clients_propres.csv"


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["dataops", "churn"],
)
def dataops_preparation():

    @task
    def extraire(ds=None) -> str:
        """Copie le lot brut du jour dans une zone de travail."""
        dossier = TRAVAIL / ds
        dossier.mkdir(parents=True, exist_ok=True)
        cible = dossier / "brut.csv"
        shutil.copy(BRUT, cible)
        print(f"Lot extrait : {cible}")
        return str(cible)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        import pandas as pd
        from src.pipeline import nettoyer

        df = pd.read_csv(chemin_brut)
        propre = nettoyer(df)
        cible = Path(chemin_brut).with_name("nettoye.csv")
        propre.to_csv(cible, index=False)
        print(f"{len(df)} lignes brutes -> {len(propre)} lignes nettoyées")
        return str(cible)

    @task
    def valider_donnees(chemin_nettoye: str) -> str:
        import pandas as pd
        from src.schema import schema_clients

        df = pd.read_csv(chemin_nettoye)
        schema_clients.validate(df, lazy=True)  # lève une erreur si le contrat est violé
        print(f"Contrat respecté : {len(df)} lignes valides")
        return chemin_nettoye

    @task
    def publier(chemin_valide: str) -> str:
        PUBLIE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(chemin_valide, PUBLIE)
        print(f"Données publiées : {PUBLIE}")
        return str(PUBLIE)

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
