"""Étape 1 : entraînement d'un modèle de churn, tracé dans MLflow."""
import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJET = Path(__file__).resolve().parents[1]
DONNEES = PROJET / "data" / "processed" / "clients_propres.csv"
TRACKING_URI = f"sqlite:///{PROJET / 'mlflow.db'}"
EXPERIENCE = "churn-telecom"
NOM_MODELE = "churn-model"

COLONNES_NUM = ["anciennete_mois", "charges_mensuelles",
                "data_go_mois", "nb_appels_service_client"]
COLONNES_CAT = ["contrat", "forfait", "region"]


def configurer_mlflow():
    """Base mlflow.db et expérience churn-telecom (artefacts dans mlruns/)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(EXPERIENCE,
                                 artifact_location=(PROJET / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIENCE)


def construire_pipeline(model, C, n_estimators, max_depth):
    preparation = ColumnTransformer([
        ("num", StandardScaler(), COLONNES_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLONNES_CAT),
    ])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
    elif model == "rf":
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                     random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Modèle inconnu : {model}")
    return Pipeline([("preparation", preparation), ("modele", clf)])


def entrainer(data=DONNEES, model="logreg", C=1.0, n_estimators=100, max_depth=None):
    configurer_mlflow()

    df = pd.read_csv(data)
    X = df[COLONNES_NUM + COLONNES_CAT]
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pipeline = construire_pipeline(model, C, n_estimators, max_depth)
    nom_run = f"logreg_C{C}" if model == "logreg" else f"rf_{n_estimators}_d{max_depth}"

    with mlflow.start_run(run_name=nom_run) as run:
        mlflow.log_param("model", model)
        if model == "logreg":
            mlflow.log_param("C", C)
        else:
            mlflow.log_params({"n_estimators": n_estimators, "max_depth": max_depth})

        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = pipeline.predict(X_test)
        metriques = {
            "auc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, pred),
            "accuracy": accuracy_score(y_test, pred),
            # AUC sur les données d'entraînement : sert à détecter le surapprentissage
            "auc_train": roc_auc_score(y_train, pipeline.predict_proba(X_train)[:, 1]),
        }
        mlflow.log_metrics(metriques)

        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            registered_model_name=NOM_MODELE,
            # MLflow sauvegarde au format skops : on déclare la structure des arbres
            # (forêt aléatoire) comme type de confiance, car c'est notre propre modèle
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    print(f"{nom_run} : AUC={metriques['auc']:.4f}  F1={metriques['f1']:.4f}  "
          f"accuracy={metriques['accuracy']:.4f}")
    return {"run_id": run.info.run_id, "nom": nom_run, **metriques}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n_estimators", type=int, default=100)
    p.add_argument("--max_depth", type=int, default=None)
    a = p.parse_args()
    entrainer(model=a.model, C=a.C, n_estimators=a.n_estimators, max_depth=a.max_depth)
