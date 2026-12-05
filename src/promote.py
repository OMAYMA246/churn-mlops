"""Gestion du registre MLflow : promotion et export du champion."""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

PROJET = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{PROJET / 'mlflow.db'}"
NOM_MODELE = "churn-model"


def promouvoir_meilleur():
    """Donne l'alias 'champion' à la version du modèle ayant la meilleure AUC."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{NOM_MODELE}'")
    meilleure_auc = -1
    meilleure_version = None
    for v in versions:
        run = client.get_run(v.run_id)
        auc = run.data.metrics.get("auc", 0)
        if auc > meilleure_auc:
            meilleure_auc = auc
            meilleure_version = v.version
    if meilleure_version:
        client.set_registered_model_alias(NOM_MODELE, "champion", meilleure_version)
        print(f"Modèle promu : Version {meilleure_version} (AUC: {meilleure_auc:.4f})")
    else:
        print("Aucun modèle trouvé.")


def exporter_champion():
    """Exporte le champion (model.joblib) et sa fiche d'identité (model_info.json)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(NOM_MODELE, "champion")
    auc = client.get_run(mv.run_id).data.metrics.get("auc", 0)
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@champion")
    dossier = PROJET / "model"
    dossier.mkdir(exist_ok=True)
    joblib.dump(modele, dossier / "model.joblib")
    (dossier / "model_info.json").write_text(
        json.dumps({"nom": NOM_MODELE, "version": str(mv.version), "auc": round(auc, 4)})
    )
    print(f"Champion exporté : version {mv.version} -> {dossier}")


if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
