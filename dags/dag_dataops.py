"""DAG dataops_preparation : extraire -> nettoyer -> valider -> publier."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET))


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["dataops", "churn"],
)
def dataops_preparation():
    @task
    def extraire() -> str:
        chemin = PROJET / "data/raw/clients.csv"
        assert chemin.exists(), "données brutes absentes"
        return str(chemin)

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        from src.pipeline import nettoyer

        sortie = PROJET / "data/interim/clients_propres.csv"
        sortie.parent.mkdir(parents=True, exist_ok=True)
        nettoyer(pd.read_csv(chemin_brut)).to_csv(sortie, index=False)
        return str(sortie)

    @task
    def valider_donnees(chemin: str) -> str:
        from src.schema import schema

        schema.validate(pd.read_csv(chemin), lazy=True)
        return chemin

    @task
    def publier(chemin: str) -> str:
        sortie = PROJET / "data/processed/clients_propres.csv"
        sortie.parent.mkdir(parents=True, exist_ok=True)
        sortie.write_bytes(Path(chemin).read_bytes())
        return str(sortie)

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
