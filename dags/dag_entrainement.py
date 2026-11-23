import sys
from datetime import datetime
from pathlib import Path

from airflow.sdk import dag, task

PROJET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJET))

@dag(
    dag_id="mlops_entrainement",
    schedule=None,  # Déclenchement manuel uniquement
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["mlops", "churn"],
)
def mlops_entrainement():
    
    @task
    def verifier_donnees() -> str:
        chemin = PROJET / "data/processed/clients_propres.csv"
        if not chemin.exists():
            raise FileNotFoundError(f"Fichier introuvable : {chemin}")
        return str(chemin)

    @task
    def entrainer_modele(chemin_data: str, config: dict):
        from src.train import entrainer
        
        # Appel de la fonction de src/train.py
        auc = entrainer(
            data=chemin_data,
            model=config["model"],
            C=config.get("C", 1.0),
            n_estimators=config.get("n_estimators", 200),
            max_depth=config.get("max_depth", None)
        )
        return auc

    @task
    def promouvoir(auc_list: list):
        # On récupère la meilleure AUC parmi les 4 runs
        meilleure_auc = max([float(a) for a in auc_list])
        
        # 🚨 LA PORTE QUALITÉ 🚨
        if meilleure_auc < 0.75:
            raise ValueError(f"PORTE QUALITÉ : AUC trop faible ({meilleure_auc:.4f} < 0.75). Promotion annulée.")
            
        from src.promote import promouvoir_meilleur
        promouvoir_meilleur()


    @task
    def exporter():
        from src.promote import exporter_champion
        exporter_champion()

    # Définition des configurations à tester en parallèle
    configurations = [
        {"model": "logreg", "C": 0.1},
        {"model": "logreg", "C": 1.0},
        {"model": "rf", "n_estimators": 200, "max_depth": 6},
        {"model": "rf", "n_estimators": 300, "max_depth": None}
    ]

    # Orchestration
    path_data = verifier_donnees()
    
    # Dynamic Task Mapping (expand)
    aucs = entrainer_modele.partial(chemin_data=path_data).expand(config=configurations)
    
    promu = promouvoir(aucs)
    export = exporter()
    
    aucs >> promu >> export

mlops_entrainement()
