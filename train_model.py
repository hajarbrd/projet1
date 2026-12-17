# -*- coding: utf-8 -*-
"""Entraîne les modèles sur data/historique_industriel.csv -> models/costpredict_pipeline.joblib
Usage : python train_model.py"""
import json
from pathlib import Path
import pandas as pd, joblib
from costtrain import train_bundle

ROOT = Path(__file__).parent
df = pd.read_csv(ROOT/"data"/"historique_industriel.csv")
bundle, res = train_bundle(df, "cout_unitaire_dh")
(ROOT/"models").mkdir(exist_ok=True)
joblib.dump(bundle, ROOT/"models"/"costpredict_pipeline.joblib", compress=3)
(ROOT/"models"/"metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{len(df)} lignes | Modèle retenu : {bundle['best_model']}")
for k, v in res.items():
    print(f"{k:22s} MAE={v['MAE']:.3f}  RMSE={v['RMSE']:.3f}  R²={v['R²']:.3f}  MAPE={v['MAPE %']:.1f}%")
