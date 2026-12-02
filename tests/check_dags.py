"""Vérifie que tous les DAGs du dossier dags/ se chargent sans erreur (utilisé par la CI)."""
import sys
from pathlib import Path

from airflow.dag_processing.dagbag import DagBag

DOSSIER_DAGS = Path(__file__).resolve().parents[1] / "dags"

dagbag = DagBag(dag_folder=str(DOSSIER_DAGS))

for fichier, erreur in dagbag.import_errors.items():
    print(f"ERREUR dans {fichier} :\n{erreur}")

print(f"DAGs chargés : {sorted(dagbag.dag_ids)}")
for dag_id, dag in sorted(dagbag.dags.items()):
    print(f"  {dag_id} : {len(dag.tasks)} tâches")

if dagbag.import_errors or not dagbag.dags:
    sys.exit(1)
print("Tous les DAGs se chargent sans erreur.")
