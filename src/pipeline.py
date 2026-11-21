"""Logique de nettoyage des données clients."""
from pathlib import Path

import pandas as pd

COLONNES_NUMERIQUES = ["anciennete_mois", "charges_mensuelles",
                       "data_go_mois", "nb_appels_service_client"]


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Fonction pure : ne modifie pas df, renvoie une nouvelle table nettoyée."""
    propre = df.drop_duplicates(subset="client_id", keep="first").copy()

    for col in COLONNES_NUMERIQUES:
        # valeurs négatives -> manquantes
        propre[col] = propre[col].mask(propre[col] < 0)
        # valeurs manquantes -> médiane de la colonne
        propre[col] = propre[col].fillna(propre[col].median())

    return propre.reset_index(drop=True)


if __name__ == "__main__":
    # Utilisé par DVC (bonus) : brut -> nettoyé -> validé -> publié
    from src.schema import schema_clients

    brut = pd.read_csv("data/raw/clients.csv")
    propre = schema_clients.validate(nettoyer(brut), lazy=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    propre.to_csv("data/processed/clients_propres.csv", index=False)
    print(f"{len(propre)} lignes publiées dans data/processed/clients_propres.csv")
