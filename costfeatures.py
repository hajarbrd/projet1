# -*- coding: utf-8 -*-
"""Variables dérivées partagées entre l'entraînement et l'application (nécessaire au chargement du pipeline joblib)."""
import numpy as np
import pandas as pd

def add_features(X):
    X = pd.DataFrame(X).copy()
    L = pd.to_numeric(X["longueur_mm"], errors="coerce")/1000
    W = pd.to_numeric(X["largeur_mm"], errors="coerce")/1000
    H = pd.to_numeric(X["hauteur_mm"], errors="coerce")/1000
    g = pd.to_numeric(X["grammage_g_m2"], errors="coerce")/1000
    q = pd.to_numeric(X["quantite_serie"], errors="coerce").clip(lower=1)
    X["surface_m2"] = 2*(L*W + L*H + W*H)
    X["volume_dm3"] = L*W*H*1000
    X["masse_carton_kg"] = X["surface_m2"]*g
    X["log_quantite"] = np.log(q)
    X["inv_quantite"] = 1.0/q
    return X
