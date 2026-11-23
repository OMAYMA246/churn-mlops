"""Gestion du registre MLflow : promotion et export du champion."""
import os
import joblib
import mlflow
from mlflow.tracking import MlflowClient
from pathlib import Path

PROJET = Path(__file__).resolve().parents[1]
TRACKING_URI = f"sqlite:///{PROJET / 'mlflow.db'}"
NOM_MODELE = "churn-model"

def promouvoir_meilleur():
    """Donne l'alias 'champion' à la version du modèle ayant la meilleure AUC."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    
    # Récupérer toutes les versions du modèle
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
    """Charge le modèle champion et le sauvegarde en local (.joblib)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    model_uri = f"models:/{NOM_MODELE}@champion"
    
    print(f"Chargement du modèle depuis {model_uri}...")
    modele = mlflow.sklearn.load_model(model_uri)
    
    # Créer le dossier 'model' s'il n'existe pas
    os.makedirs(PROJET / "model", exist_ok=True)
    chemin_sortie = PROJET / "model" / "model.joblib"
    
    joblib.dump(modele, chemin_sortie)
    print(f"Modèle exporté avec succès dans {chemin_sortie}")

if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()
