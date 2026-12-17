# -*- coding: utf-8 -*-
"""Entraînement des modèles de coût (utilisé par train_model.py et par le bouton « Entraîner » de l'app)."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from costfeatures import add_features

REQUIRED = ["longueur_mm","largeur_mm","hauteur_mm","grammage_g_m2","quantite_serie"]
DERIVED = ["surface_m2","volume_dm3","masse_carton_kg","log_quantite","inv_quantite"]
IGNORED = ["source_donnee","source","id","reference","date","numero_commande"]

def can_use(df):
    return all(c in df.columns for c in REQUIRED)

def _log(est):  # coûts multiplicatifs -> cible en logarithme
    return TransformedTargetRegressor(est, func=np.log, inverse_func=np.exp)

def train_bundle(df, target):
    X = df.drop(columns=[target]).drop(columns=[c for c in df.columns if c.lower() in IGNORED], errors="ignore")
    y = pd.to_numeric(df[target], errors="coerce")
    ok = y.notna() & (y > 0)
    X, y = X.loc[ok].copy(), y.loc[ok]
    if len(X) < 20: raise ValueError("Il faut au minimum 20 lignes avec un coût unitaire positif.")
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    num_cols = X.select_dtypes(include=np.number).columns.tolist() + DERIVED
    def prep(scale):
        num = [("imputer", SimpleImputer(strategy="median"))] + ([("scaler", StandardScaler())] if scale else [])
        return ColumnTransformer([
            ("num", Pipeline(num), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ], remainder="drop")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
    cands = {
        "Régression linéaire": (_log(LinearRegression()), True),
        "Random Forest": (_log(RandomForestRegressor(n_estimators=120, min_samples_leaf=5, max_features=.5, n_jobs=-1, random_state=42)), False),
        "Gradient Boosting": (_log(HistGradientBoostingRegressor(max_iter=600, learning_rate=.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=42)), False),
        "Modèle de référence": (DummyRegressor(strategy="mean"), True),
    }
    res, fitted = {}, {}
    for name, (est, scale) in cands.items():
        pipe = Pipeline([("features", FunctionTransformer(add_features)), ("preprocessor", prep(scale)), ("model", est)])
        pipe.fit(Xtr, ytr); pr = pipe.predict(Xte)
        res[name] = {"MAE": float(mean_absolute_error(yte, pr)), "RMSE": float(np.sqrt(mean_squared_error(yte, pr))),
                     "R²": float(r2_score(yte, pr)), "MAPE %": float(np.mean(np.abs((yte - pr) / yte)) * 100), "n_test": int(len(yte))}
        fitted[name] = pipe
    best = min(["Régression linéaire", "Random Forest", "Gradient Boosting"], key=lambda k: res[k]["MAE"])
    bundle = {"models": fitted, "best_model": best, "features": X.columns.tolist(), "target": target,
              "metrics": res, "categorical": cat_cols, "numeric": X.select_dtypes(include=np.number).columns.tolist()}
    return bundle, res
