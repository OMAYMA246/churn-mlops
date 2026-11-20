"""Logique de nettoyage des données clients (fonction pure)."""
import numpy as np
import pandas as pd


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les doublons, convertit les négatifs en manquants, impute par la médiane."""
    out = df.drop_duplicates(subset="client_id").copy()
    out.loc[out["data_go_mois"] < 0, "data_go_mois"] = np.nan
    for col in ["charges_mensuelles", "data_go_mois"]:
        out[col] = out[col].fillna(out[col].median())
    return out.reset_index(drop=True)
