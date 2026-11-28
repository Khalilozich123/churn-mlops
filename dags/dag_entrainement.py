"""DAG MLOps : vérifier -> entraîner x4 en parallèle -> porte qualité -> promouvoir -> exporter."""
import sys
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET))

DONNEES = PROJET / "data" / "processed" / "clients_propres.csv"
AUC_MINIMALE = 0.75

CONFIGURATIONS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,  # déclenché à la main
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=10)},
    tags=["mlops", "churn"],
)
def mlops_entrainement():

    @task
    def verifier_donnees() -> str:
        """Vérifie que les données publiées existent et respectent le contrat."""
        import pandas as pd
        from src.schema import schema_clients
        from src.train import configurer_mlflow

        if not DONNEES.exists():
            raise FileNotFoundError(f"{DONNEES} introuvable : lancez d'abord dataops_preparation")
        df = pd.read_csv(DONNEES)
        schema_clients.validate(df, lazy=True)
        print(f"Données valides : {len(df)} lignes")
        # Crée mlflow.db et l'expérience AVANT les entraînements parallèles :
        # 4 tâches qui créent la base en même temps entreraient en conflit
        configurer_mlflow()
        return str(DONNEES)

    @task
    def entrainer_modele(chemin: str, config: dict) -> dict:
        from src.train import entrainer
        return entrainer(data=chemin, **config)

    @task
    def porte_qualite(resultats: list) -> float:
        """Bonus : fait échouer le DAG si aucun modèle n'atteint l'AUC minimale."""
        resultats = list(resultats)
        for r in resultats:
            print(f"{r['nom']} : AUC = {r['auc']:.4f}")
        meilleure = max(r["auc"] for r in resultats)
        if meilleure < AUC_MINIMALE:
            raise ValueError(f"Meilleure AUC {meilleure:.4f} < {AUC_MINIMALE} : promotion refusée")
        print(f"Porte qualité franchie : meilleure AUC = {meilleure:.4f}")
        return meilleure

    @task
    def promouvoir() -> dict:
        from src.promote import promouvoir_meilleur
        return promouvoir_meilleur()

    @task
    def exporter() -> str:
        from src.promote import exporter_champion
        return exporter_champion()

    chemin = verifier_donnees()
    resultats = entrainer_modele.partial(chemin=chemin).expand(config=CONFIGURATIONS)
    porte_qualite(resultats) >> promouvoir() >> exporter()


mlops_entrainement()
