"""Vérifie que tous les DAGs du dossier dags/ se chargent sans erreur."""
import inspect
import sys
from pathlib import Path

try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:
    from airflow.models import DagBag

dossier = Path("dags").resolve()
params = inspect.signature(DagBag.__init__).parameters

kw = {}
if "dag_folder" in params:
    kw["dag_folder"] = str(dossier)
if "include_examples" in params:
    kw["include_examples"] = False
if "bundle_path" in params:
    kw["bundle_path"] = dossier
if "bundle_name" in params:
    kw["bundle_name"] = "ci"
print("Paramètres DagBag utilisés :", sorted(kw))

bag = DagBag(**kw)
print("DAGs chargés :", sorted(bag.dag_ids))
for fichier, erreur in bag.import_errors.items():
    print("ERREUR D'IMPORT :", fichier, "\n", erreur)

if bag.import_errors:
    sys.exit("au moins un DAG ne se charge pas")
if not bag.dag_ids:
    sys.exit("aucun DAG trouvé")
print(f"OK : {len(bag.dag_ids)} DAG(s) chargé(s) sans erreur")
