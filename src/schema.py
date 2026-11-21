"""Contrat de données : ce que doivent respecter des données clients PROPRES."""
import pandera.pandas as pa

schema_clients = pa.DataFrameSchema(
    {
        "client_id": pa.Column(str, unique=True, nullable=False),
        "anciennete_mois": pa.Column(int, pa.Check.ge(0), nullable=False),
        "contrat": pa.Column(str, pa.Check.isin(["Mensuel", "Annuel", "Biennal"]), nullable=False),
        "forfait": pa.Column(str, pa.Check.isin(["Prepaye", "Postpaye", "Pro"]), nullable=False),
        "region": pa.Column(str, pa.Check.isin(["Nord", "Centre", "Sud", "Oriental"]), nullable=False),
        "charges_mensuelles": pa.Column(float, pa.Check.gt(0), nullable=False),
        "data_go_mois": pa.Column(float, pa.Check.ge(0), nullable=False),
        "nb_appels_service_client": pa.Column(int, pa.Check.ge(0), nullable=False),
        "churn": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=True,  # aucune colonne en trop
)


if __name__ == "__main__":
    import pandas as pd

    brut = pd.read_csv("data/raw/clients.csv")
    try:
        schema_clients.validate(brut, lazy=True)
        print("Les données respectent le contrat.")
    except pa.errors.SchemaErrors as err:
        print("Règles violées :")
        print(err.failure_cases[["column", "check", "failure_case"]]
              .groupby(["column", "check"]).size().rename("nb_erreurs"))
