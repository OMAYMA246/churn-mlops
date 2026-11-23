"""Script pour consommer le modèle champion depuis le registre MLflow."""
import mlflow
import pandas as pd
from pathlib import Path

PROJET = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(f"sqlite:///{PROJET / 'mlflow.db'}")

print("Chargement du modèle champion depuis le registre...")
# On charge directement via l'alias @champion
modele = mlflow.sklearn.load_model("models:/churn-model@champion")

# On charge les données propres
df = pd.read_csv(PROJET / "data/processed/clients_propres.csv")

# On prend 3 clients au hasard
clients = df.sample(3, random_state=42).copy()
client_ids = clients["client_id"].tolist()

# On prépare les features (on enlève la cible et l'ID)
# ET on renomme la colonne avec la faute de frappe
X = clients.drop(columns=["churn", "client_id"])
X = X.rename(columns={"ancientne_mois": "anciennete_mois"})

# Prédiction des probabilités
probas = modele.predict_proba(X)[:, 1]

print("\n--- PRÉDICTIONS DE CHURN ---")
for cid, proba in zip(client_ids, probas):
    print(f"Client {cid} : Probabilité de churn = {proba:.2%}")
