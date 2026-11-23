"""Entraînement d'un modèle de churn avec suivi MLflow."""
import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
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
TRACKING_URI = f"sqlite:///{PROJET / 'mlflow.db'}"
EXPERIENCE = "churn-telecom"
NOM_MODELE = "churn-model"
NUM = ["anciennete_mois", "charges_mensuelles", "data_go_mois", "nb_appels_service_client"]
CAT = ["contrat", "forfait", "region"]
SEED = 42


def entrainer(data, model="logreg", C=1.0, n_estimators=200, max_depth=None):
    """Entraîne un pipeline, trace le run dans MLflow et inscrit le modèle au registre."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIENCE)

    # On renomme la colonne avec la faute de frappe
    df = pd.read_csv(data).rename(columns={"ancientne_mois": "anciennete_mois"})
    
    X, y = df[NUM + CAT], df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
        params = {"model": "logreg", "C": C}
    else:
        clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=SEED, n_jobs=-1
        )
        params = {"model": "rf", "n_estimators": n_estimators, "max_depth": max_depth}
    pipe = Pipeline([("prep", prep), ("clf", clf)])

    with mlflow.start_run(run_name=f"{params['model']}") as run:
        mlflow.log_params({**params, "data": str(data), "random_state": SEED, "test_size": 0.2})
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = pipe.predict(X_te)
        metriques = {
            "auc": roc_auc_score(y_te, proba),
            "f1": f1_score(y_te, pred),
            "accuracy": accuracy_score(y_te, pred),
        }
        mlflow.log_metrics(metriques)
        
        # Ajout de skops_trusted_types pour autoriser RandomForest
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=infer_signature(X_te, pred),
            registered_model_name=NOM_MODELE,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    print(f"run_id={run.info.run_id}", {k: round(v, 4) for k, v in metriques.items()})
    return float(metriques["auc"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJET / "data/processed/clients_propres.csv"))
    ap.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=None)
    a = ap.parse_args()
    entrainer(a.data, a.model, a.C, a.n_estimators, a.max_depth)
