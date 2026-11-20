"""Contrat de données : règles que doit respecter un lot de clients propre."""
import pandera.pandas as pa
from pandera import Check

schema = pa.DataFrameSchema(
    {
        "client_id": pa.Column(str, unique=True),
        "ancientne_mois": pa.Column(int, Check.ge(0)),
        "contrat": pa.Column(str, Check.isin(["Mensuel", "Annuel", "Biennal"])),
        "forfait": pa.Column(str, Check.isin(["Prepaye", "Postpaye", "Pro"])),
        "region": pa.Column(str, Check.isin(["Nord", "Centre", "Sud", "Oriental"])),
        "charges_mensuelles": pa.Column(float, Check.gt(0), nullable=False),
        "data_go_mois": pa.Column(float, Check.ge(0), nullable=False),
        "nb_appels_service_client": pa.Column(int, Check.ge(0)),
        "churn": pa.Column(int, Check.isin([0, 1])),
    },
    strict=True,
    coerce=True,
)
