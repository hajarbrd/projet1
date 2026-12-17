# -*- coding: utf-8 -*-
"""
COSTPREDICT AI — CARTONPACK INDUSTRIES
Application Streamlit d'estimation du coût unitaire des emballages carton.
Lancer avec : streamlit run app.py

IMPORTANT :
- Le mode démonstration utilise des exemples synthétiques clairement signalés.
- Pour une prédiction industrielle, importer un historique réel CSV/XLSX,
  mapper les colonnes, puis entraîner le modèle depuis la page "Modèles IA".
"""
from __future__ import annotations

import os
import base64
import io
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import costfeatures  # noqa: F401  (variables dérivées requises par le pipeline joblib)
import costtrain
import generate_dataset

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
MODEL_DIR = APP_DIR / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "costpredict_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
DATA_PATH = DATA_DIR / "historique_industriel.csv"

st.set_page_config(
    page_title="CostPredict AI | CartonPack Industries",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------ ASSET LIBRARY ------------------------------
# Tous les visuels du dossier assets/ sont chargés et encodés en base64.
ASSET_DATA = {}
for _asset_path in (APP_DIR / "assets").glob("*"):
    if _asset_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        _mime = "image/png" if _asset_path.suffix.lower() == ".png" else (
            "image/webp" if _asset_path.suffix.lower() == ".webp" else "image/jpeg"
        )
        try:
            ASSET_DATA[_asset_path.name] = f"data:{_mime};base64," + base64.b64encode(_asset_path.read_bytes()).decode("ascii")
        except OSError:
            pass

_FALLBACK_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="700" viewBox="0 0 1200 700"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#052D21"/><stop offset=".62" stop-color="#0B402E"/><stop offset="1" stop-color="#C79A4A"/></linearGradient><pattern id="p" width="44" height="44" patternUnits="userSpaceOnUse"><path d="M0 22H44M22 0V44" stroke="#E9CD91" stroke-opacity=".10"/></pattern></defs><rect width="1200" height="700" fill="url(#g)"/><rect width="1200" height="700" fill="url(#p)"/><text x="70" y="590" fill="#F6F0E7" font-family="Georgia,serif" font-size="38">CartonPack Industries</text></svg>"""
_FALLBACK_URI = "data:image/svg+xml;base64," + base64.b64encode(_FALLBACK_SVG.encode("utf-8")).decode("ascii")

def asset_uri(relative_path: str) -> str:
    """Retourne une image locale en base64, avec un fallback graphique premium."""
    return ASSET_DATA.get(Path(relative_path).name, _FALLBACK_URI)

# ------------------------------ DESIGN SYSTEM ------------------------------
GREEN = "#0B402E"
GREEN2 = "#145B40"
GOLD = "#C79A4A"
CREAM = "#F6F0E7"
INK = "#17251F"
MUTED = "#718078"
WHITE = "#FFFCF7"

st.markdown("""
<style>
/* =========================================================
   COSTPREDICT AI — LUXE INDUSTRIEL MODERNE
   Personnalisation globale : variables CSS dans :root.
   ========================================================= */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&family=Space+Grotesk:wght@400;500;600;700&family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500;1,600&family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Sora:wght@400;500;600;700&family=Orbitron:wght@400;500;600&family=Great+Vibes&display=swap');

:root {
  --forest:#0B402E; --forest-deep:#052D21; --gold:#C79A4A;
  --champagne:#E9CD91; --gold-dark:#C99B4F; --cream:#F6F0E7;
  --paper:#FFFCF7; --ink:#17251F; --muted:#718078;
  --line:rgba(120,100,65,.16); --glass:rgba(255,252,247,.72);
  --sector-accent:#C79A4A; --sector-accent-2:#E9CD91;
  --sector-soft:rgba(199,154,74,.12); --sector-font:'Playfair Display',serif;
  --shadow-lg:0 24px 70px rgba(20,35,27,.13);
  --shadow-md:0 12px 34px rgba(20,35,27,.09);
  --radius-xl:28px; --radius-lg:22px; --transition:all .25s cubic-bezier(.2,.75,.25,1);
}
* { box-sizing:border-box; }
html { scroll-behavior:smooth; }
html,body,[class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; }
::selection { background:#E9CD91; color:#052D21; }
::-webkit-scrollbar { width:9px; height:9px; }
::-webkit-scrollbar-track { background:#EDE6DA; }
::-webkit-scrollbar-thumb { background:linear-gradient(#C79A4A,#0B402E); border-radius:99px; border:2px solid #EDE6DA; }

.stApp {
  background:
    radial-gradient(ellipse at 92% 0%,rgba(201,154,74,.12),transparent 26%),
    radial-gradient(ellipse at 0% 44%,rgba(11,64,46,.055),transparent 28%),
    linear-gradient(135deg,#F8F4ED 0%,#F1EADF 52%,#F8F5EF 100%);
}
[data-testid="stHeader"] { background:rgba(246,240,231,.78); backdrop-filter:blur(18px); }
.block-container { max-width:1580px; padding-top:1.25rem; padding-bottom:3rem; }
[data-testid="stMainBlockContainer"] { animation:pageIn .55s ease both; }
@keyframes pageIn { from {opacity:0;transform:translateY(10px);filter:blur(3px)} to {opacity:1;transform:none;filter:none} }
@keyframes fadeUp { from {opacity:0;transform:translateY(18px);filter:blur(5px)} to {opacity:1;transform:none;filter:none} }
@keyframes goldShimmer { 0%{background-position:0% 50%} 100%{background-position:200% 50%} }
@keyframes shine { 0%{transform:translateX(-150%) skewX(-18deg)} 100%{transform:translateX(250%) skewX(-18deg)} }
@keyframes priceIn { from{opacity:0;transform:translateY(14px) scale(.97);filter:blur(5px)} to{opacity:1;transform:none;filter:none} }
@keyframes pulseGlow { 0%,100%{box-shadow:0 0 0 0 rgba(201,155,79,.18)} 50%{box-shadow:0 0 0 7px rgba(201,155,79,0)} }

/* ------------------------------ SIDEBAR ------------------------------ */
section[data-testid="stSidebar"] {
  background:
    radial-gradient(ellipse at 8% 0%,rgba(233,205,145,.20),transparent 28%),
    repeating-linear-gradient(0deg,rgba(255,255,255,.018) 0px,rgba(255,255,255,.018) 1px,transparent 1px,transparent 7px),
    linear-gradient(155deg,#052D21 0%,#0B402E 54%,#031F18 100%);
  border-right:1px solid rgba(233,205,145,.23);
  box-shadow:12px 0 42px rgba(5,35,25,.16);
}
section[data-testid="stSidebar"] * { color:#F8F2E7; }
section[data-testid="stSidebar"] .block-container { padding:1.2rem .95rem 1.5rem; }
.sidebar-brand { text-align:center; padding:8px 3px 4px; }
.sidebar-brand img { width:100%; max-width:218px; height:auto; object-fit:contain; display:block; margin:0 auto; border-radius:17px; filter:drop-shadow(0 12px 22px rgba(0,0,0,.17)); }
.sidebar-brand-name { font-family:'Cormorant Garamond',serif; font-size:16px; font-style:italic; letter-spacing:2.5px; color:#E9CD91!important; margin-top:9px; }
.sidebar-separator { height:1px; background:linear-gradient(90deg,transparent,rgba(233,205,145,.8),transparent); margin:21px 3px 17px; }
section[data-testid="stSidebar"] [data-testid="stRadio"] > label {
  color:#C9D8CF!important; font-size:9px; font-weight:800; letter-spacing:2.2px;
  text-transform:uppercase; padding-left:9px; margin:12px 0;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap:9px; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
  padding:14px 15px; border-radius:15px; border:1px solid rgba(255,255,255,.035);
  background:rgba(255,255,255,.025); transition:var(--transition);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background:rgba(255,255,255,.09); border-color:rgba(233,205,145,.28); transform:translateX(3px);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background:linear-gradient(112deg,#E9CD91,#C99B4F 58%,#EBD9AE);
  border-color:#F3DFAE; box-shadow:0 9px 25px rgba(0,0,0,.23),inset 0 1px rgba(255,255,255,.55);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) * { color:#103A2A!important; font-weight:800; }
section[data-testid="stSidebar"] [data-testid="stRadio"] input { display:none; }
.sidebar-status {
  text-align:center; color:#E9CD91!important; font-size:9px; letter-spacing:1.4px;
  font-weight:800; margin-top:15px; padding:10px 8px; border:1px solid rgba(233,205,145,.22);
  border-radius:12px; background:rgba(255,255,255,.045);
}
.sidebar-mini { margin-top:22px; overflow:hidden; border-radius:17px; border:1px solid rgba(233,205,145,.25); height:105px; }
.sidebar-mini img { width:100%; height:105px; object-fit:cover; opacity:.78; display:block; }
.sidebar-foot { color:#B7C9BD!important; text-align:center; font-size:9px; letter-spacing:1.6px; margin-top:14px; }

/* ------------------------------ HERO ------------------------------ */
.hero {
  position:relative; isolation:isolate; overflow:hidden; min-height:490px;
  display:flex; flex-direction:column; justify-content:center;
  padding:clamp(34px,5vw,76px); border-radius:30px;
  border:1px solid rgba(233,205,145,.34);
  background-size:cover; background-position:center 48%;
  box-shadow:0 28px 75px rgba(5,45,33,.22),inset 0 1px rgba(255,255,255,.18);
  animation:fadeUp .75s ease both;
}
.hero:before {
  content:""; position:absolute; inset:0; z-index:-1;
  background:linear-gradient(100deg,rgba(5,35,26,.97) 0%,rgba(5,45,33,.90) 40%,rgba(5,45,33,.50) 70%,rgba(5,45,33,.10) 100%);
}
.hero:after {
  content:""; position:absolute; inset:0; z-index:-1; pointer-events:none;
  background:radial-gradient(ellipse at 82% 18%,rgba(233,205,145,.22),transparent 32%),linear-gradient(0deg,rgba(3,28,20,.25),transparent 48%);
}
.hero .eyebrow { color:#E9CD91; font-size:10px; letter-spacing:3px; }
.hero h1 {
  color:#FFF9EF; font-family:'Playfair Display',serif;
  font-size:clamp(54px,7.1vw,88px); font-weight:700; line-height:.98;
  letter-spacing:-3px; margin:20px 0 18px; text-shadow:0 8px 35px rgba(0,0,0,.24);
}
.hero h1 span {
  background:linear-gradient(110deg,#E9CD91,#FFF2C9,#C99B4F,#F3DEAA);
  background-size:220% auto; -webkit-background-clip:text; background-clip:text; color:transparent!important;
  animation:goldShimmer 7s linear infinite;
}
.hero p { color:rgba(255,249,239,.88); font-size:clamp(15px,1.45vw,19px); line-height:1.65; max-width:650px; }
.hero-pills { display:flex; flex-wrap:wrap; gap:9px; margin-top:25px; }
.pill {
  color:#F8EEDB; background:rgba(255,255,255,.10); border:1px solid rgba(233,205,145,.32);
  border-radius:999px; padding:9px 14px; font-size:10px; font-weight:700;
  backdrop-filter:blur(14px); box-shadow:inset 0 1px rgba(255,255,255,.12);
}
.hero-cta { display:flex; gap:10px; flex-wrap:wrap; margin-top:27px; }
div[data-testid="stHorizontalBlock"]:has(button[kind="primary"]) { align-items:stretch; }
.hero-cta a {
  display:inline-flex; align-items:center; justify-content:center; min-height:46px;
  padding:0 19px; border-radius:13px; text-decoration:none!important; font-weight:800;
  font-size:12px; transition:var(--transition); border:1px solid rgba(233,205,145,.35);
}
.hero-cta a.primary { color:#173B2B!important; background:linear-gradient(110deg,#E9CD91,#C99B4F,#F3DDAA); box-shadow:0 9px 26px rgba(201,155,79,.24); }
.hero-cta a.secondary { color:#FFF9EF!important; background:rgba(255,255,255,.10); backdrop-filter:blur(12px); }
.hero-cta a:hover { transform:translateY(-3px); box-shadow:0 12px 30px rgba(0,0,0,.24); }

/* ------------------------------ HEADERS / RIBBON ------------------------------ */
.eyebrow { color:#A47C3E; font-weight:800; font-size:9px; letter-spacing:2.5px; text-transform:uppercase; }
.section-title { font-family:'Manrope',sans-serif; font-size:clamp(21px,2vw,28px); font-weight:800; color:#17251F; letter-spacing:-.8px; margin:2px 0 5px; }
.section-sub { color:#718078; font-size:13px; margin-bottom:16px; line-height:1.6; }
.gold-ribbon { width:118px; height:4px; border-radius:99px; margin:13px 0 20px; background:linear-gradient(90deg,#E9CD91,#C99B4F,#F4E2B9); background-size:200% 100%; animation:goldShimmer 5s linear infinite; box-shadow:0 3px 12px rgba(199,154,74,.23); }
.sector-banner {
  position:relative; isolation:isolate; min-height:190px; overflow:hidden; border-radius:25px;
  padding:30px 34px; margin:14px 0 22px; background-size:cover; background-position:center;
  border:1px solid color-mix(in srgb,var(--sector-accent) 50%,white);
  box-shadow:var(--shadow-md); display:flex; align-items:flex-end;
}
.sector-banner:before { content:""; position:absolute; inset:0; z-index:-1; background:linear-gradient(90deg,rgba(5,32,24,.91),rgba(5,32,24,.50) 58%,rgba(5,32,24,.12)); backdrop-filter:blur(1px); }
.sector-banner:after { content:""; position:absolute; inset:0; z-index:-1; background:linear-gradient(0deg,rgba(0,0,0,.22),transparent 55%); }
.sector-banner h2 { color:white; font-family:var(--sector-font); font-size:clamp(32px,4vw,52px); margin:0 0 5px; letter-spacing:-.6px; }
.sector-banner p { color:rgba(255,255,255,.84); margin:0; font-size:13px; max-width:660px; }
.sector-kicker { color:var(--sector-accent-2); text-transform:uppercase; font-size:9px; letter-spacing:2.5px; font-weight:800; margin-bottom:8px; }

/* ------------------------------ GLASS PANELS / KPI ------------------------------ */
.panel {
  position:relative; background:linear-gradient(145deg,rgba(255,254,251,.88),rgba(249,244,235,.76));
  border:1px solid rgba(255,255,255,.86); border-radius:24px; padding:23px;
  box-shadow:var(--shadow-md),inset 0 1px rgba(255,255,255,.9);
  backdrop-filter:blur(18px); animation:fadeUp .55s ease both;
}
.kpi {
  position:relative; overflow:hidden; min-height:132px; padding:19px 19px 17px;
  border-radius:20px; border:1px solid rgba(255,255,255,.92);
  background:linear-gradient(145deg,rgba(255,255,255,.82),rgba(249,244,235,.72));
  box-shadow:0 14px 32px rgba(35,43,34,.07),inset 0 1px rgba(255,255,255,.9);
  backdrop-filter:blur(18px); transition:var(--transition);
}
.kpi:before { content:""; position:absolute; width:100px; height:100px; right:-35px; top:-42px; border-radius:50%; background:var(--sector-soft); }
.kpi:hover { transform:translateY(-5px); box-shadow:0 20px 38px rgba(35,43,34,.12); }
.kpi-label { font-size:9px; color:#77837A; font-weight:800; letter-spacing:1.15px; }
.kpi-value { font-family:'Space Grotesk',monospace; font-size:clamp(22px,2.1vw,30px); font-weight:700; color:var(--forest); margin-top:12px; letter-spacing:-1px; }
.kpi-note { font-family:'Cormorant Garamond',serif; font-style:italic; font-size:14px; color:#A17A3F; margin-top:5px; }

/* ------------------------------ SECTOR CARDS ------------------------------ */
.sector-card {
  position:relative; height:320px; isolation:isolate; overflow:hidden;
  border-radius:25px; border:1px solid rgba(255,255,255,.75);
  box-shadow:0 17px 42px rgba(20,32,25,.13),0 3px 9px rgba(20,32,25,.06);
  transition:var(--transition); animation:fadeUp .65s ease both;
  transform-style:preserve-3d; perspective:900px; margin-bottom:4px;
}
.sector-card:before {
  content:""; position:absolute; inset:0; z-index:0;
  background:linear-gradient(180deg,rgba(5,25,18,.02) 8%,rgba(5,25,18,.14) 42%,rgba(3,24,17,.92) 100%);
}
.sector-card:after {
  content:""; position:absolute; inset:0; z-index:1; border-radius:inherit;
  border:1px solid color-mix(in srgb,var(--sector-accent) 60%,transparent);
  box-shadow:inset 0 0 28px color-mix(in srgb,var(--sector-accent) 15%,transparent); pointer-events:none;
}
.sector-card img { position:absolute; inset:0; z-index:-1; width:100%; height:100%; object-fit:cover; display:block; transition:transform .8s cubic-bezier(.2,.75,.25,1),filter .5s; }
.sector-card:hover { transform:translateY(-7px) rotateX(1deg); box-shadow:0 28px 58px rgba(20,32,25,.22),0 0 0 1px var(--sector-accent); }
.sector-card:hover img { transform:scale(1.08); filter:saturate(1.1); }
.sector-card-body { position:absolute; z-index:2; left:0; right:0; bottom:0; padding:22px 22px 23px; color:white; }
.sector-card h3 { color:#FFFDF7; font-family:'Manrope',sans-serif; font-size:20px; font-weight:800; margin:0 0 7px; letter-spacing:-.5px; }
.sector-card p { color:rgba(255,255,255,.82); font-size:11px; line-height:1.5; margin:0; min-height:33px; }
.sector-badge { display:inline-flex; padding:6px 10px; margin-bottom:12px; border-radius:999px; color:#FFF9EB; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.28); backdrop-filter:blur(12px); font-size:8px; font-weight:800; letter-spacing:1.3px; text-transform:uppercase; }
.sector-arrow { position:absolute; right:20px; bottom:24px; z-index:3; color:#F4D99F; font-size:23px; transition:var(--transition); }
.sector-card:hover .sector-arrow { transform:translateX(6px); }

/* ------------------------------ FORMS ------------------------------ */
.estimate-accent { display:flex; align-items:center; gap:11px; margin:2px 0 17px; color:#0B402E; font-family:'Manrope',sans-serif; font-size:16px; font-weight:800; letter-spacing:-.35px; }
.estimate-accent .step {
  display:inline-flex; align-items:center; justify-content:center; width:31px; height:31px; flex:0 0 31px;
  border-radius:10px; background:linear-gradient(135deg,#E9CD91,#C99B4F); color:#153C2C;
  font-family:'Space Grotesk',monospace; font-size:12px; box-shadow:0 5px 13px rgba(199,154,74,.25);
}
.estimate-note { background:rgba(241,244,236,.88); border-left:3px solid var(--sector-accent); border-radius:12px; padding:11px 14px; color:#58665C; font-size:12px; margin:8px 0 14px; }
div[data-testid="stForm"] { background:rgba(255,252,247,.72); border:1px solid rgba(255,255,255,.9); border-radius:22px; padding:20px; box-shadow:var(--shadow-md); backdrop-filter:blur(16px); }
.stSelectbox label,.stNumberInput label,.stTextInput label,.stTextArea label,.stMultiSelect label,.stDateInput label { color:#31483A!important; font-weight:700!important; font-size:11px!important; letter-spacing:.1px; }
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"],.stMultiSelect div[data-baseweb="select"],.stTextArea textarea {
  border-radius:12px!important; background:rgba(255,255,255,.88)!important; border-color:#E7DDCF!important;
  transition:var(--transition)!important;
}
.stTextInput input:focus,.stNumberInput input:focus,.stTextArea textarea:focus,
.stSelectbox div[data-baseweb="select"]:focus-within,.stMultiSelect div[data-baseweb="select"]:focus-within {
  border-color:var(--gold)!important; box-shadow:0 0 0 3px rgba(199,154,74,.18)!important;
}
.print-swatches { display:flex; flex-wrap:wrap; gap:8px; margin:9px 0 12px; }
.print-swatch { display:inline-flex; align-items:center; gap:7px; padding:6px 10px 6px 7px; border:1px solid #E6DED2; background:rgba(255,252,247,.9); border-radius:999px; color:#435148; font-size:10px; font-weight:700; box-shadow:0 3px 9px rgba(30,40,30,.04); }
.print-dot { width:15px; height:15px; border-radius:50%; display:inline-block; border:1px solid rgba(0,0,0,.15); box-shadow:0 0 0 3px rgba(199,154,74,.12),0 0 12px rgba(199,154,74,.25); }
div[data-testid="stMultiSelect"] [data-baseweb="tag"] { background:var(--sector-soft)!important; border:1px solid color-mix(in srgb,var(--sector-accent) 38%,white)!important; border-radius:999px!important; }
div[data-testid="stMultiSelect"] [data-baseweb="tag"] * { color:var(--forest)!important; }

/* ------------------------------ BUTTONS ------------------------------ */
div.stButton > button,div[data-testid="stFormSubmitButton"] button,div[data-testid="stDownloadButton"] button {
  position:relative; overflow:hidden; color:#173B2B; border:1px solid rgba(255,255,255,.48);
  border-radius:14px; padding:.72rem 1.15rem; font-family:'Manrope',sans-serif; font-size:11px;
  font-weight:800; letter-spacing:.25px;
  background:linear-gradient(110deg,#E9CD91 0%,#C99B4F 44%,#EBD8A9 76%,#C99B4F 100%);
  background-size:220% 100%; box-shadow:0 8px 19px rgba(150,111,45,.18),inset 0 1px rgba(255,255,255,.48);
  transition:var(--transition);
}
div.stButton > button:before,div[data-testid="stFormSubmitButton"] button:before {
  content:""; position:absolute; top:-40%; left:0; width:38%; height:180%;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.52),transparent);
  transform:translateX(-150%) skewX(-18deg);
}
div.stButton > button:hover,div[data-testid="stFormSubmitButton"] button:hover,div[data-testid="stDownloadButton"] button:hover {
  color:#102F23; transform:translateY(-3px); background-position:100% 0;
  box-shadow:0 14px 28px rgba(150,111,45,.25),0 0 0 3px rgba(201,155,79,.10);
}
div.stButton > button:hover:before,div[data-testid="stFormSubmitButton"] button:hover:before { animation:shine .8s ease; }
div.stButton > button:active { transform:translateY(-1px) scale(.99); }

/* ------------------------------ RESULTS ------------------------------ */
.result-card {
  position:relative; isolation:isolate; overflow:hidden; border:1px solid rgba(233,205,145,.48);
  border-radius:27px; min-height:220px; padding:30px 34px;
  background-size:cover; background-position:center; box-shadow:0 22px 55px rgba(5,45,33,.18);
  animation:priceIn .65s ease both;
}
.result-card:before { content:""; position:absolute; inset:0; z-index:-1; background:linear-gradient(100deg,rgba(5,37,27,.95),rgba(5,45,33,.78) 60%,rgba(5,45,33,.48)); backdrop-filter:blur(8px); }
.result-label { color:#E9CD91; font-size:10px; font-weight:800; letter-spacing:2px; }
.result-value { font-family:'Space Grotesk',monospace; font-size:clamp(42px,5.5vw,66px); font-weight:700; color:#FFF7E7; letter-spacing:-2px; line-height:1.15; margin-top:12px; animation:priceIn .8s ease both; text-shadow:0 8px 30px rgba(0,0,0,.2); }
.result-meta { color:rgba(255,250,239,.82); font-size:12px; margin-top:9px; }
.gold-line { width:94px; height:4px; background:linear-gradient(90deg,#E9CD91,#C99B4F,#F4E2B9); border-radius:9px; margin:16px 0; }
.tag { display:inline-block; padding:6px 10px; background:var(--sector-soft); color:var(--forest); border:1px solid color-mix(in srgb,var(--sector-accent) 28%,white); border-radius:999px; font-size:10px; font-weight:800; }
.warning-box,.success-box { padding:13px 16px; border-radius:14px; font-size:12px; backdrop-filter:blur(12px); }
.warning-box { background:rgba(255,245,228,.86); border:1px solid #EBD7AE; color:#765A26; }
.success-box { background:rgba(234,243,233,.88); border:1px solid #D2E3D0; color:#20563A; }

/* ------------------------------ TABLES / TABS / CHARTS ------------------------------ */
div[data-testid="stMetric"] { background:rgba(255,252,247,.78); border:1px solid rgba(255,255,255,.9); padding:15px 17px; border-radius:17px; box-shadow:var(--shadow-md); }
div[data-testid="stDataFrame"],div[data-testid="stTable"] { border-radius:16px; overflow:hidden; border:1px solid rgba(255,255,255,.85); }
.stTabs [data-baseweb="tab-list"] { gap:8px; background:rgba(226,216,200,.55); padding:7px; border:1px solid rgba(255,255,255,.7); border-radius:16px; backdrop-filter:blur(12px); }
.stTabs [data-baseweb="tab"] { border-radius:11px; padding:10px 16px; font-family:'Manrope',sans-serif; font-size:11px; font-weight:700; }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,#FFFCF7,#F5EBDD)!important; color:#0B402E!important; font-weight:800; box-shadow:0 5px 13px rgba(30,40,30,.08); }
.mini-photo-head { display:flex; align-items:center; gap:15px; padding:10px; margin:4px 0 17px; background:rgba(255,255,255,.55); border:1px solid rgba(255,255,255,.85); border-radius:17px; }
.mini-photo-head img { width:94px; height:62px; object-fit:cover; border-radius:11px; }
.mini-photo-head strong { display:block; color:#0B402E; font-family:'Manrope',sans-serif; font-size:13px; }
.mini-photo-head span { color:#788078; font-size:10px; }
.small-muted { font-size:11px; color:#7C857F; }
hr { border-color:rgba(120,100,65,.16); }
div[data-testid="stAlert"] { border-radius:15px; }

/* ------------------------------ DARK MODE ------------------------------ */
body.cp-dark .stApp { background:radial-gradient(ellipse at 90% 0%,rgba(199,154,74,.10),transparent 28%),linear-gradient(145deg,#071C15,#0A281D 60%,#071C15); }
body.cp-dark [data-testid="stMainBlockContainer"] { color:#F4EBDD; }
body.cp-dark .section-title,body.cp-dark .estimate-accent,body.cp-dark .panel,body.cp-dark .panel strong { color:#F4EBDD; }
body.cp-dark .panel,body.cp-dark .kpi,body.cp-dark div[data-testid="stForm"] { background:rgba(13,42,31,.82); border-color:rgba(233,205,145,.16); }
body.cp-dark .section-sub,body.cp-dark .small-muted,body.cp-dark .stCaption { color:#C0C9C1!important; }
body.cp-dark .kpi-label,body.cp-dark .kpi-note { color:#D5C49D; }
body.cp-dark .kpi-value { color:#E9CD91; }
body.cp-dark .stTextInput input,body.cp-dark .stNumberInput input,body.cp-dark .stTextArea textarea { background:#102D22!important; color:#F6F0E7!important; }
body.cp-dark .stSelectbox div[data-baseweb="select"],body.cp-dark .stMultiSelect div[data-baseweb="select"] { background:#102D22!important; }
body.cp-dark .mini-photo-head { background:rgba(255,255,255,.06); border-color:rgba(233,205,145,.16); }
body.cp-dark .mini-photo-head strong { color:#E9CD91; }

/* ------------------------------ RESPONSIVE ------------------------------ */
@media (max-width:1100px) {
  .hero { min-height:410px; }
  .sector-card { height:285px; }
}
@media (max-width:760px) {
  .block-container { padding-left:1rem; padding-right:1rem; }
  .hero { min-height:390px; padding:27px 22px; border-radius:22px; background-position:62% center; }
  .hero h1 { font-size:clamp(45px,12vw,66px); letter-spacing:-2px; }
  .sector-card { height:275px; }
  .sector-banner { min-height:160px; padding:23px; border-radius:20px; }
  .panel { padding:17px; border-radius:19px; }
  .result-card { padding:24px 21px; }
  .result-value { font-size:clamp(37px,10vw,54px); }
  .mini-photo-head img { width:76px; height:56px; }
}
@media (prefers-reduced-motion:reduce) {
  *,*:before,*:after { animation-duration:.01ms!important; animation-iteration-count:1!important; scroll-behavior:auto!important; transition:none!important; }
}
</style>
""", unsafe_allow_html=True)

# ------------------------------ CONFIGURATION ------------------------------
SECTORS = {
    "Cosmétique / Makeup": {
        "description": "Étuis, coffrets, boîtes à parfum et emballages skincare.",
        "image": "assets/cosmetique_packaging.jpg",
        "products": ["Étui cosmétique", "Boîte à parfum", "Coffret cadeau", "Packaging skincare", "Boîte maquillage", "Emballage premium"],
        "specific": ["Nombre de couleurs", "Pelliculage", "Vernis", "Impression intérieure", "Découpe spéciale", "Assemblage manuel"],
    },
    "Fruits et légumes": {
        "description": "Caisses, plateaux et emballages de transport alimentaire.",
        "image": "assets/fruits_legumes_packaging.jpg",
        "products": ["Caisse à fruits", "Caisse à légumes", "Plateau alimentaire", "Barquette carton", "Caisse ventilée", "Caisse de transport"],
        "specific": ["Nombre d'ouvertures", "Résistance renforcée", "Traitement humidité", "Impression", "Renfort des coins", "Montage manuel"],
    },
    "E-commerce": {
        "description": "Caisses américaines, boîtes postales et emballages d'expédition.",
        "image": "assets/ecommerce_packaging.jpg",
        "products": ["Caisse américaine", "Boîte postale", "Boîte d'expédition", "Boîte à fermeture intégrée", "Emballage de protection", "Packaging personnalisé"],
        "specific": ["Type de fermeture", "Nombre de rabats", "Renfort intérieur", "Impression", "Découpe spéciale", "Montage manuel"],
    },
    "Électroménager": {
        "description": "Emballages renforcés, caisses de transport et calages de protection pour appareils.",
        "image": "assets/electromenager_packaging.jpg",
        "products": ["Carton pour réfrigérateur", "Carton pour lave-linge", "Carton pour four / micro-ondes", "Carton pour téléviseur", "Emballage petit électroménager", "Caisse de transport renforcée"],
        "specific": ["Poids de l'appareil", "Fragilité du produit", "Calage intérieur", "Renfort des angles", "Poignées de manutention", "Palettisation"],
    },
    "Cadeaux & emballage cadeau": {
        "description": "Coffrets premium, boîtes personnalisées et emballages pour cadeaux et événements.",
        "image": "assets/cadeau_packaging.jpg",
        "products": ["Boîte cadeau rigide", "Coffret avec couvercle", "Boîte cadeau à fermeture aimantée", "Boîte à fenêtre", "Étui cadeau pliant", "Packaging événementiel personnalisé"],
        "specific": ["Finition premium", "Ruban / fermeture décorative", "Calage ou insert intérieur", "Fenêtre transparente", "Impression personnalisée", "Assemblage manuel"],
    },
}
CARTON_TYPES = ["Carton ondulé", "Carton compact", "Kraft"]
FLUTES = ["Micro-cannelure E", "Cannelure B", "Cannelure C", "Double cannelure BC", "Non applicable"]
OPERATIONS = ["Découpe", "Impression", "Pliage", "Collage", "Pelliculage", "Vernis", "Agrafage", "Assemblage manuel"]

def money(x):
    try:
        return f"{float(x):,.2f} DH".replace(",", " ").replace(".", ",")
    except Exception:
        return "—"

def init_state():
    defaults = {
        "page": "Accueil", "history": [], "sector": "E-commerce",
        "product": "Caisse américaine", "estimate_result": None,
        "uploaded_df": None, "trained": False, "model_metrics": None,
        "scenario_rows": [], "active_model": "Random Forest", "last_model_comparison": None, "last_model_comparison_best": None,
    }
    for k,v in defaults.items():
        if k not in st.session_state: st.session_state[k] = v
init_state()

def synthetic_dataset(n=650, seed=42):
    """Données de démonstration synthétiques : ne représentent pas des coûts réels."""
    rng=np.random.default_rng(seed)
    sector=rng.choice(list(SECTORS),n)
    carton=rng.choice(CARTON_TYPES,n,p=[.58,.25,.17])
    product=np.array([rng.choice(SECTORS[sector_name]["products"]) for sector_name in sector])
    length=rng.uniform(80,600,n); width=rng.uniform(60,450,n); height=rng.uniform(30,350,n)
    grammage=rng.choice([250,300,350,400,450,500,600],n)
    qty=rng.choice([500,1000,2000,5000,10000],n)
    colors=rng.integers(0,6,n)
    flute=rng.choice(FLUTES,n)
    area=(length*width+2*length*height+2*width*height)/1e6
    material_factor=np.select([np.array(carton)=="Carton ondulé",np.array(carton)=="Carton compact"],[1.0,1.12],default=1.06)
    flute_factor=np.select([np.array(flute)=="Double cannelure BC",np.array(flute)=="Cannelure C",np.array(flute)=="Cannelure B"],[1.35,1.16,1.08],default=1.0)
    unit=0.75 + area*grammage*0.0062*material_factor*flute_factor + colors*.085 + rng.normal(0,.22,n)
    unit=np.maximum(unit,0.35)
    return pd.DataFrame({
        "secteur":sector,"type_emballage":product,"type_carton":carton,"longueur_mm":length.round(1),
        "largeur_mm":width.round(1),"hauteur_mm":height.round(1),"grammage_g_m2":grammage,
        "cannelure":flute,"nombre_couleurs":colors,"quantite_serie":qty,"cout_unitaire_dh":unit.round(3),
        "source_donnee":"SIMULÉE — démonstration"
    })

def get_training_data():
    if DATA_PATH.exists():
        try:
            df=pd.read_csv(DATA_PATH)
            if len(df)>15: return df, "Fichier local importé"
        except Exception: pass
    return synthetic_dataset(), "Démonstration synthétique"

def find_target(df):
    candidates=["cout_unitaire_dh","cout_unitaire","cout_unitaire_dh_mad","unit_cost","unit_cost_dh","cout_dh"]
    lower={c.lower():c for c in df.columns}
    for c in candidates:
        if c in lower: return lower[c]
    return None

def train_models(df, target):
    if costtrain.can_use(df):  # historique complet (dimensions, grammage, quantité) -> pipeline enrichi
        return costtrain.train_bundle(df, target)
    X=df.drop(columns=[target]).copy()
    # Retirer colonnes de traçabilité évidentes et identifiants
    drop_cols=[c for c in X.columns if c.lower() in ["source_donnee","source","id","reference","date","numero_commande"]]
    X=X.drop(columns=drop_cols, errors="ignore")
    y=pd.to_numeric(df[target],errors="coerce")
    valid=y.notna() & (y>0)
    X=X.loc[valid].copy(); y=y.loc[valid]
    if len(X)<20: raise ValueError("Il faut au minimum 20 lignes avec un coût unitaire positif.")
    cat_cols=X.select_dtypes(include=["object","category","bool"]).columns.tolist()
    num_cols=X.select_dtypes(include=np.number).columns.tolist()
    transformers=[]
    if num_cols:
        transformers.append(("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),num_cols))
    if cat_cols:
        transformers.append(("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat_cols))
    if not transformers: raise ValueError("Aucune variable explicative exploitable.")
    prep=ColumnTransformer(transformers,remainder="drop")
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    candidates={
        "Régression linéaire":LinearRegression(),
        "Random Forest":RandomForestRegressor(n_estimators=240,max_depth=14,min_samples_leaf=2,random_state=42,n_jobs=-1),
        "Modèle de référence":DummyRegressor(strategy="mean"),
    }
    results={}; fitted={}
    for name,est in candidates.items():
        pipe=Pipeline([("preprocessor",prep),("model",est)])
        pipe.fit(X_train,y_train)
        pred=pipe.predict(X_test)
        results[name]={
            "MAE":float(mean_absolute_error(y_test,pred)),
            "RMSE":float(np.sqrt(mean_squared_error(y_test,pred))),
            "R²":float(r2_score(y_test,pred)) if len(y_test)>1 else 0.0,
            "n_test":int(len(y_test))
        }
        fitted[name]=pipe
    best=min(["Régression linéaire","Random Forest"],key=lambda k:results[k]["MAE"])
    bundle={"models":fitted,"best_model":best,"features":X.columns.tolist(),"target":target,
            "metrics":results,"categorical":cat_cols,"numeric":num_cols}
    return bundle,results

@st.cache_resource(show_spinner=False)
def bootstrap_model():
    """Premier lancement : génère la base simulée (si absente) et entraîne le modèle (si absent).
    Évite de versionner le CSV (7 Mo) et le .joblib (30 Mo) sur GitHub."""
    if MODEL_PATH.exists():
        return
    if not DATA_PATH.exists():
        generate_dataset.generate(12000, out=DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    bundle_new, metrics = costtrain.train_bundle(df, "cout_unitaire_dh")
    joblib.dump(bundle_new, MODEL_PATH, compress=3)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

if not MODEL_PATH.exists():
    with st.spinner("Premier lancement : génération de la base et entraînement du modèle (≈ 1 min)…"):
        bootstrap_model()

def load_model_bundle():
    if MODEL_PATH.exists():
        try: return joblib.load(MODEL_PATH)
        except Exception: return None
    return None

# ------------------------------ SIDEBAR ------------------------------
with st.sidebar:
    logo_uri = asset_uri("cartonpack_logo.jpg")
    st.markdown(
        f'<div class="sidebar-brand"><img src="{logo_uri}" alt="CartonPack Industries">'
        '<div class="sidebar-brand-name">COSTPREDICT AI · INDUSTRIAL INTELLIGENCE</div></div><div class="sidebar-separator"></div>',
        unsafe_allow_html=True,
    )
    nav_items = ["Accueil", "Nouvelle estimation", "Analyse des coûts"]
    nav_labels = {
        "Accueil": "01   Accueil",
        "Nouvelle estimation": "02   Estimation du coût",
        "Analyse des coûts": "03   Pilotage industriel",
    }
    current = st.session_state.page
    if current not in nav_items:
        current = "Accueil"
        st.session_state.page = current
    chosen = st.radio(
        "ESPACE DE TRAVAIL",
        nav_items,
        index=nav_items.index(current),
        label_visibility="visible",
        format_func=lambda item: nav_labels[item],
    )
    st.session_state.page = chosen
    st.markdown('<div class="sidebar-separator"></div>', unsafe_allow_html=True)
    st.session_state.dark_mode = st.checkbox("Mode sombre élégant", value=st.session_state.get("dark_mode", False), key="dark_mode_toggle")
    bundle = load_model_bundle()
    status = "MODÈLE INDUSTRIEL DISPONIBLE" if bundle else "MODE DÉMONSTRATION"
    st.markdown(f'<div class="sidebar-status">{status}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sidebar-mini"><img src="{asset_uri("hero_packaging.jpg")}" alt="Atelier et emballages CartonPack"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-foot">CARTONPACK INDUSTRIES · COSTPREDICT AI</div>',unsafe_allow_html=True)

page=st.session_state.page


# Thème chromatique dynamique par secteur sélectionné.
SECTOR_THEMES = {
    "Cosmétique / Makeup": {"accent":"#E8B4B8","accent2":"#7A1F3D","soft":"rgba(232,180,184,.16)","font":"'Cormorant Garamond',serif"},
    "Fruits et légumes": {"accent":"#6BBF3A","accent2":"#F28C28","soft":"rgba(107,191,58,.16)","font":"'Fraunces',serif"},
    "E-commerce": {"accent":"#C9A27A","accent2":"#2F6BFF","soft":"rgba(47,107,255,.12)","font":"'Sora',sans-serif"},
    "Électroménager": {"accent":"#23272E","accent2":"#4F8CFF","soft":"rgba(79,140,255,.14)","font":"'Orbitron',sans-serif"},
    "Cadeaux & emballage cadeau": {"accent":"#B3122E","accent2":"#D4AF37","soft":"rgba(179,18,46,.12)","font":"'Great Vibes',cursive"},
}
active_theme = SECTOR_THEMES.get(st.session_state.get("sector"), {"accent":"#C79A4A","accent2":"#E9CD91","soft":"rgba(199,154,74,.12)","font":"'Playfair Display',serif"})
DARK_MODE_CSS = """
.stApp { background:radial-gradient(ellipse at 90% 0%,rgba(199,154,74,.10),transparent 28%),linear-gradient(145deg,#071C15,#0A281D 60%,#071C15)!important; }
.stApp .section-title,.stApp .estimate-accent,.stApp p,.stApp label,.stApp .stMarkdown { color:#F4EBDD; }
.stApp .panel,.stApp .kpi,.stApp div[data-testid="stForm"] { background:rgba(13,42,31,.88)!important; border-color:rgba(233,205,145,.18)!important; color:#F4EBDD; }
.stApp .section-sub,.stApp .small-muted,.stApp .stCaption { color:#C0C9C1!important; }
.stApp .kpi-label,.stApp .kpi-note { color:#D5C49D; }
.stApp .kpi-value { color:#E9CD91; }
.stApp .stTextInput input,.stApp .stNumberInput input,.stApp .stTextArea textarea { background:#102D22!important; color:#F6F0E7!important; }
.stApp .stSelectbox div[data-baseweb="select"],.stApp .stMultiSelect div[data-baseweb="select"] { background:#102D22!important; }
.stApp .mini-photo-head { background:rgba(255,255,255,.06); border-color:rgba(233,205,145,.16); }
.stApp .mini-photo-head strong { color:#E9CD91; }
"""
st.markdown(f"""
<style>
:root {{
 --sector-accent:{active_theme["accent"]};
 --sector-accent-2:{active_theme["accent2"]};
 --sector-soft:{active_theme["soft"]};
 --sector-font:{active_theme["font"]};
}}
{DARK_MODE_CSS if st.session_state.get("dark_mode", False) else ""}
</style>
""", unsafe_allow_html=True)

def header(title, subtitle):
    st.markdown(
        f'<div style="margin:5px 0 18px;"><div class="eyebrow">CARTONPACK INDUSTRIES / COSTPREDICT AI</div>'
        f'<div class="section-title" style="font-size:clamp(27px,3vw,38px);margin-top:8px;">{title}</div>'
        f'<div class="section-sub" style="margin:7px 0 0;">{subtitle}</div><div class="gold-ribbon"></div></div>',
        unsafe_allow_html=True,
    )

def hero():
    image_uri = asset_uri("hero_packaging.jpg")
    st.markdown(f"""
    <div class="hero" style="background-image:url('{image_uri}');">
      <div class="eyebrow">CARTONPACK INDUSTRIES · INTELLIGENCE INDUSTRIELLE</div>
      <h1>CostPredict <span>AI</span></h1>
      <p>La précision industrielle rencontre l'élégance du packaging. Estimez le coût unitaire de vos emballages carton, secteur par secteur, avec une expérience conçue pour les professionnels.</p>
      <div class="hero-pills"><span class="pill">Intelligence artificielle</span><span class="pill">5 univers industriels</span><span class="pill">Décision & performance</span></div>

    </div>
    """,unsafe_allow_html=True)

def kpi(label,value,note):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def photo_card(title,desc,url):
    image_uri = asset_uri(url)
    theme = SECTOR_THEMES.get(title, {"accent":"#C79A4A"})
    st.markdown(
        f'<div class="sector-card" style="--sector-accent:{theme["accent"]}">'
        f'<img src="{image_uri}" alt="{title}">'
        f'<div class="sector-card-body"><span class="sector-badge">UNIVERS INDUSTRIEL</span>'
        f'<h3>{title}</h3><p>{desc}</p></div><span class="sector-arrow">↗</span></div>',
        unsafe_allow_html=True,
    )

def sector_banner(title,desc,image_path):
    image_uri = asset_uri(image_path)
    st.markdown(
        f'<div class="sector-banner" style="background-image:url(\'{image_uri}\')">'
        f'<div><div class="sector-kicker">CONFIGURATION MÉTIER · COSTPREDICT AI</div>'
        f'<h2>{title}</h2><p>{desc}</p></div></div>',
        unsafe_allow_html=True,
    )

def mini_photo_head(title,subtitle,image_name):
    st.markdown(
        f'<div class="mini-photo-head"><img src="{asset_uri(image_name)}" alt="">'
        f'<div><strong>{title}</strong><span>{subtitle}</span></div></div>',
        unsafe_allow_html=True,
    )

def style_plotly(fig, sector=None):
    theme = SECTOR_THEMES.get(sector or st.session_state.get("sector"), {"accent":"#C79A4A","accent2":"#0B402E"})
    fig.update_layout(
        template="plotly_white",
        colorway=[theme["accent"],theme["accent2"],"#AEB8C4","#0B402E","#E9CD91","#D78A5B"],
        font=dict(family="DM Sans, sans-serif",color="#34443B",size=11),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12,r=12,t=42,b=12),
        title_font=dict(family="Manrope, sans-serif",size=14,color="#173B2B"),
        legend=dict(bgcolor="rgba(255,255,255,.35)",borderwidth=0),
        hoverlabel=dict(bgcolor="#052D21",font=dict(color="#F6F0E7",family="DM Sans",size=11),bordercolor=theme["accent"]),
    )
    fig.update_xaxes(showgrid=False,zeroline=False,linecolor="rgba(100,120,105,.15)")
    fig.update_yaxes(showgrid=True,gridcolor="rgba(100,120,105,.10)",zeroline=False)
    return fig

def apply_sector_theme(sector):
    theme = SECTOR_THEMES.get(sector, {"accent":"#C79A4A","accent2":"#E9CD91","soft":"rgba(199,154,74,.12)","font":"'Playfair Display',serif"})
    st.markdown(f"""
    <style>
    :root {{
      --sector-accent:{theme["accent"]};
      --sector-accent-2:{theme["accent2"]};
      --sector-soft:{theme["soft"]};
      --sector-font:{theme["font"]};
    }}
    </style>
    """, unsafe_allow_html=True)

# ------------------------------ HOME ------------------------------
if page=="Accueil":
    hero()
    cta_a,cta_b,cta_c=st.columns([1,1,1])
    with cta_a:
        if st.button("ESTIMER UN COÛT  ↗",key="hero_estimate",use_container_width=True):
            st.session_state.page="Nouvelle estimation"
            st.rerun()
    with cta_b:
        st.markdown('<div class="hero-cta" style="margin-top:0"><a class="secondary" href="#secteurs" style="color:#173B2B!important;background:rgba(255,252,247,.75);border-color:#E7D7B8;width:100%">EXPLORER LES SECTEURS&nbsp; ↘</a></div>',unsafe_allow_html=True)
    with cta_c:
        if st.button("PILOTAGE INDUSTRIEL  ↗",key="hero_pilotage",use_container_width=True):
            st.session_state.page="Analyse des coûts"
            st.rerun()
    st.write("")
    hist=pd.DataFrame(st.session_state.history)
    st.markdown("""<div id="secteurs" class="section-title">Explorez vos secteurs industriels</div><div class="section-sub">Choisissez une famille d'emballages pour démarrer une estimation adaptée à ses contraintes.</div>""", unsafe_allow_html=True)
    sector_items=list(SECTORS.items())
    for row_start in range(0,len(sector_items),3):
        row_items=sector_items[row_start:row_start+3]
        if len(row_items)==2:
            layout_cols=st.columns([0.5,1,1,0.5])
            cols=[layout_cols[1],layout_cols[2]]
        else:
            cols=st.columns(3)
        for col,(name,info) in zip(cols,row_items):
            with col:
                photo_card(name,info["description"],info["image"])
                st.caption(" · ".join(info["products"][:3]))
                if st.button("Configurer ce secteur  →",key=f"home_{name}",use_container_width=True):
                    st.session_state.sector=name
                    st.session_state.product=info["products"][0]
                    st.session_state.page="Nouvelle estimation"
                    st.rerun()
    st.write("")
    left,right=st.columns([1.15,1])
    with left:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("**Dernières estimations**")
        if hist.empty:
            st.info("Aucune simulation pour le moment. Lancez votre première estimation.")
        else:
            st.dataframe(hist.tail(5).iloc[::-1],use_container_width=True,hide_index=True)
        st.markdown('</div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("**Répartition des secteurs**")
        if hist.empty: st.caption("Le graphique apparaîtra après vos premières estimations.")
        else:
            fig=px.pie(hist,names="secteur",hole=.65)
            fig.update_layout(margin=dict(l=0,r=0,t=5,b=5),height=230,showlegend=True,paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(style_plotly(fig),use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)

# ------------------------------ ESTIMATION ------------------------------
elif page=="Nouvelle estimation":
    st.markdown('<div id="estimation"></div>',unsafe_allow_html=True)
    header("Nouvelle estimation","Configurez votre emballage selon son secteur et ses paramètres de fabrication.")
    st.markdown('<div class="panel">',unsafe_allow_html=True)
    st.markdown('<div class="estimate-accent"><span class="step">01</span> Secteur et famille d’emballage</div>',unsafe_allow_html=True)
    sectors=list(SECTORS)
    selected=st.selectbox("Sélectionner un secteur",sectors,index=sectors.index(st.session_state.sector) if st.session_state.sector in sectors else 0)
    st.session_state.sector=selected
    info=SECTORS[selected]
    apply_sector_theme(selected)
    sector_banner(selected, info["description"], info["image"])
    product=st.selectbox("02 · Type d'emballage",info["products"],index=info["products"].index(st.session_state.product) if st.session_state.product in info["products"] else 0)
    st.session_state.product=product
    st.markdown('</div>',unsafe_allow_html=True)
    st.write("")
    c1,c2=st.columns([1.15,1])
    with c1:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown('<div class="estimate-accent"><span class="step">02</span> Paramètres techniques du produit</div>',unsafe_allow_html=True)
        st.caption("Renseignez les caractéristiques réelles de l'emballage.")
        a,b,c=st.columns(3)
        with a: length=st.number_input("Longueur (mm)",min_value=1.0,value=300.0,step=10.0)
        with b: width=st.number_input("Largeur (mm)",min_value=1.0,value=200.0,step=10.0)
        with c: height=st.number_input("Hauteur (mm)",min_value=1.0,value=150.0,step=10.0)
        d,e=st.columns(2)
        with d: carton=st.selectbox("Structure / type de carton",CARTON_TYPES)
        with e: grammage=st.number_input("Grammage (g/m²)",min_value=80,value=450,step=10)
        flute=st.selectbox("Cannelure",FLUTES,index=1 if carton=="Carton ondulé" else 4)
        f,g=st.columns(2)
        with f: colors=st.number_input("Nombre de couleurs",min_value=0,max_value=8,value=2,step=1)
        with g: quantity=st.number_input("Quantité de référence (unités)",min_value=1,value=1000,step=100)
        st.markdown('<div class="estimate-accent"><span class="step">03</span> Impression et identité visuelle</div>',unsafe_allow_html=True)
        print_text = st.text_area(
            "Texte et éléments à reproduire sur l'emballage",
            placeholder="Ex. : marque, logo, nom du produit, référence, consignes de conservation, code-barres, pictogrammes…",
            height=85,
        )
        pr1, pr2 = st.columns(2)
        with pr1:
            print_position = st.selectbox("Faces à imprimer", ["Face extérieure principale", "Plusieurs faces extérieures", "Intérieur", "Extérieur et intérieur"])
        with pr2:
            print_method = st.selectbox("Procédé d'impression", ["Flexographie", "Offset", "Numérique", "À confirmer"])
        print_coverage = st.selectbox("Surface imprimée", ["Logo / texte localisé", "Partielle", "Grande surface", "Surface complète"])
        ink_palette = st.multiselect(
            "Encres / couleurs à utiliser",
            ["Noir", "Cyan", "Magenta", "Jaune", "Blanc", "Rouge Pantone", "Bleu Pantone", "Vert Pantone", "Or métallisé", "Argent métallisé"],
            default=["Noir", "Cyan", "Magenta", "Jaune"] if colors >= 4 else ["Noir", "Vert Pantone"][:max(1, colors)],
            help="Sélectionnez les encres prévues sur le fichier graphique.",
        )
        swatch_map = {
            "Noir":"#222222","Cyan":"#00AEEF","Magenta":"#EC008C","Jaune":"#FFD600",
            "Blanc":"#FFFFFF","Rouge Pantone":"#D62828","Bleu Pantone":"#174A8B",
            "Vert Pantone":"#16845B","Or métallisé":"#C6A04A","Argent métallisé":"#AEB5BA",
        }
        swatches = "".join(
            f'<span class="print-swatch"><i class="print-dot" style="background:{swatch_map[c]}"></i>{c}</span>'
            for c in ink_palette
        )
        if swatches:
            st.markdown(f'<div class="print-swatches">{swatches}</div>',unsafe_allow_html=True)
        st.markdown('<div class="gold-line"></div>',unsafe_allow_html=True)
        st.markdown('<div class="estimate-accent"><span class="step">04</span> Opérations de fabrication</div>',unsafe_allow_html=True)
        operations=st.multiselect("Opérations prévues",OPERATIONS,default=["Découpe","Impression","Pliage","Collage"])
        st.caption("Décrivez précisément le contenu graphique à fabriquer. Les mentions réglementaires, codes-barres et logos doivent être fournis par le client. Les champs de texte servent au brief de fabrication ; seuls les paramètres présents dans l'historique sont utilisés par le modèle.")
        st.markdown('<div class="estimate-accent"><span class="step">05</span> Contraintes spécifiques du secteur</div>',unsafe_allow_html=True)
        specific_values={}
        if selected=="Cosmétique / Makeup":
            p1,p2=st.columns(2)
            with p1: lamination=st.selectbox("Pelliculage",["Aucun","Mat","Brillant","Soft-touch"])
            with p2: varnish=st.selectbox("Vernis",["Aucun","Sélectif","Brillant","Mat"])
            specific_values={"pelliculage":lamination,"vernis":varnish}
        elif selected=="Fruits et légumes":
            p1,p2=st.columns(2)
            with p1: ventilation=st.number_input("Nombre d'ouvertures de ventilation",min_value=0,max_value=40,value=4)
            with p2: humidity=st.selectbox("Exigence humidité",["Standard","Renforcée","Traitement spécifique"])
            specific_values={"ouvertures_ventilation":ventilation,"exigence_humidite":humidity}
        elif selected=="E-commerce":
            p1,p2=st.columns(2)
            with p1: closure=st.selectbox("Type de fermeture",["Rabats classiques","Fermeture auto","Boîte postale verrouillable"])
            with p2: protection=st.selectbox("Protection intérieure",["Aucune","Cloisons carton","Calage carton"])
            specific_values={"fermeture":closure,"protection_interieure":protection}
        elif selected=="Électroménager":
            p1,p2=st.columns(2)
            with p1: appliance_weight=st.selectbox("Classe de poids de l'appareil",["Moins de 5 kg","5 à 15 kg","15 à 30 kg","30 à 60 kg","Plus de 60 kg"])
            with p2: fragility=st.selectbox("Niveau de fragilité",["Standard","Fragile","Très fragile"])
            p3,p4=st.columns(2)
            with p3: cushioning=st.selectbox("Solution de calage",["Aucun","Calage carton","Coins renforcés","Calage complet"])
            with p4: handling=st.selectbox("Manutention",["Manuelle","Poignées découpées","Prévue pour palette"])
            specific_values={
                "classe_poids_appareil":appliance_weight,
                "niveau_fragilite":fragility,
                "solution_calage":cushioning,
                "manutention":handling,
            }
        else:  # Cadeaux & emballage cadeau
            p1,p2=st.columns(2)
            with p1: gift_finish=st.selectbox("Finition extérieure",["Naturelle","Pelliculage mat","Pelliculage brillant","Soft-touch","Vernis sélectif"])
            with p2: gift_closure=st.selectbox("Fermeture / décoration",["Couvercle simple","Fermeture aimantée","Ruban décoratif","Fermeture à rabat"])
            p3,p4=st.columns(2)
            with p3: gift_insert=st.selectbox("Insert / calage intérieur",["Aucun","Insert carton","Berceau découpé","Calage personnalisé"])
            with p4: gift_assembly=st.selectbox("Niveau d'assemblage",["Pliage simple","Collage","Assemblage manuel premium"])
            specific_values={
                "finition_exterieure":gift_finish,
                "fermeture_decorative":gift_closure,
                "insert_interieur":gift_insert,
                "assemblage_coffret":gift_assembly,
            }
        st.markdown('</div>',unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("**Aperçu de votre emballage**")
        preview_uri = asset_uri(info["image"])
        if preview_uri:
            st.markdown(f'<div style="overflow:hidden;border-radius:17px;border:1px solid rgba(255,255,255,.9);box-shadow:0 12px 30px rgba(20,32,25,.12);"><img src="{preview_uri}" style="width:100%;height:225px;object-fit:cover;display:block;" alt="{product}"></div>',unsafe_allow_html=True)
        else:
            st.caption("Aperçu produit indisponible")
        st.markdown(f"**{product}**")
        st.caption(f"Secteur : {selected}")
        st.markdown(f'<span class="tag">{carton}</span> &nbsp; <span class="tag">{grammage} g/m²</span>',unsafe_allow_html=True)
        st.write("")
        st.markdown("**Résumé des dimensions**")
        st.write(f"{length:.0f} × {width:.0f} × {height:.0f} mm")
        st.write(f"**Opérations :** {', '.join(operations) if operations else 'Aucune sélection'}")
        st.markdown('</div>',unsafe_allow_html=True)
        st.write("")
        st.markdown("""<div class="warning-box">La quantité est conservée comme information de scénario. Le modèle ne l'utilise que si elle fait partie des variables de son dataset d'entraînement.</div>""", unsafe_allow_html=True)
    st.write("")
    if st.button("ESTIMER LE COÛT DE FABRICATION",use_container_width=True):
        if not operations:
            st.error("Sélectionnez au moins une opération de fabrication.")
        else:
            bundle=load_model_bundle()
            if bundle:
                row={
                    "secteur":selected,"type_emballage":product,"type_carton":carton,
                    "longueur_mm":length,"largeur_mm":width,"hauteur_mm":height,
                    "grammage_g_m2":grammage,"cannelure":flute,"nombre_couleurs":colors,
                    "quantite_serie":quantity,
                    "texte_impression":print_text,
                    "position_impression":print_position,
                    "type_impression":print_method,
                    "surface_impression":print_coverage,
                    "couleurs_impression":", ".join(ink_palette),
                }
                # Les champs spécifiques/operations ne sont ajoutés que si le modèle les attend.
                expected=bundle.get("features",[])
                for key,val in specific_values.items():
                    row[key]=val
                for op in OPERATIONS:
                    row[f"operation_{op.lower().replace(' ','_')}"]=int(op in operations)
                missing=[f for f in expected if f not in row]
                cat_expected=set(bundle.get("categorical",[]))
                for f in missing: row[f]="Non applicable" if f in cat_expected else 0  # champ d'un autre secteur
                X=pd.DataFrame([{f:row.get(f,np.nan) for f in expected}])
                try:
                    # Comparer les algorithmes entraînés sur exactement le même scénario.
                    model_predictions = {}
                    for candidate_name, candidate_pipe in bundle["models"].items():
                        try:
                            model_predictions[candidate_name] = float(candidate_pipe.predict(X)[0])
                        except Exception:
                            continue
                    if not model_predictions:
                        raise ValueError("Aucun des modèles entraînés n'a pu produire une estimation.")
                    # Le modèle retenu est celui qui présente la plus faible MAE sur le jeu de test.
                    model_name = bundle["best_model"]
                    prediction = model_predictions.get(model_name)
                    if prediction is None:
                        model_name = min(
                            (name for name in model_predictions if name in bundle.get("metrics", {})),
                            key=lambda name: bundle["metrics"][name]["MAE"],
                            default=next(iter(model_predictions))
                        )
                        prediction = model_predictions[model_name]
                    mode_label=f"Modèle retenu : {model_name}"
                    st.session_state.last_model_comparison = {
                        name: {
                            "Coût estimé (DH)": round(value, 3),
                            "MAE validation (DH)": round(bundle.get("metrics", {}).get(name, {}).get("MAE", float("nan")), 3),
                            "RMSE validation (DH)": round(bundle.get("metrics", {}).get(name, {}).get("RMSE", float("nan")), 3),
                            "R² validation": round(bundle.get("metrics", {}).get(name, {}).get("R²", float("nan")), 3),
                        }
                        for name, value in model_predictions.items()
                    }
                    st.session_state.last_model_comparison_best = model_name
                except Exception as ex:
                    st.error(f"Impossible de prédire avec le modèle actuel : {ex}")
                    prediction=None
            else:
                # Résultat de démonstration visuellement utile, explicitement non industriel.
                surface=(length*width+2*length*height+2*width*height)/1_000_000
                carton_factor={"Carton ondulé":1.0,"Carton compact":1.12,"Kraft":1.06}[carton]
                flute_factor={"Double cannelure BC":1.35,"Cannelure C":1.16,"Cannelure B":1.08,"Micro-cannelure E":.95,"Non applicable":1.0}[flute]
                op_factor=1+max(0,len(operations)-2)*.045+colors*.025
                prediction=max(.35,.65+surface*grammage*.006*carton_factor*flute_factor*op_factor)
                mode_label="Estimation illustrative — mode démonstration"
            if prediction is not None:
                result={"date":pd.Timestamp.now().strftime("%d/%m/%Y %H:%M"),"secteur":selected,"emballage":product,"type_carton":carton,"cout_estime_dh":round(prediction,2),"modele":mode_label}
                st.session_state.estimate_result=result
                st.session_state.history.append(result)
    if st.session_state.estimate_result:
        r=st.session_state.estimate_result
        st.write("")
        result_image = asset_uri(SECTORS.get(r["secteur"], {}).get("image", "hero_packaging.jpg"))
        st.markdown(f"""
        <div class="result-card" style="background-image:url('{result_image}')">
          <div class="result-label">COÛT UNITAIRE DE FABRICATION ESTIMÉ</div>
          <div class="result-value">{money(r['cout_estime_dh'])}</div>
          <div class="result-meta">{r['emballage']} · {r['secteur']} · {r['modele']}</div>
        </div>
        """,unsafe_allow_html=True)
        if "démonstration" in r["modele"].lower():
            st.warning("Résultat de démonstration uniquement : cette valeur n'est pas issue de votre historique industriel et ne doit pas servir à établir un devis.")
        else:
            st.success("Prédiction calculée avec le pipeline entraîné. Vérifiez le domaine de validité des variables.")
            comparison = st.session_state.get("last_model_comparison")
            if comparison:
                st.markdown("### Comparaison des algorithmes pour ce scénario")
                comparison_df = pd.DataFrame.from_dict(comparison, orient="index").rename_axis("Algorithme").reset_index()
                comparison_df["Sélection"] = comparison_df["Algorithme"].apply(
                    lambda name: "✓ Modèle retenu" if name == st.session_state.get("last_model_comparison_best") else ""
                )
                st.dataframe(comparison_df, use_container_width=True, hide_index=True)
                st.caption("Le coût affiché ci-dessus provient de l'algorithme ayant la plus faible MAE sur le jeu de test. Les autres coûts sont affichés pour comparaison.")
        st.caption("Il s'agit d'un coût unitaire estimé en DH, et non d'un prix de vente, d'un devis ou du coût total de la commande.")

# ------------------------------ SECTORS ------------------------------
elif page=="Secteurs industriels":
    header("Secteurs industriels","Une configuration métier adaptée aux contraintes de chaque famille d'emballages.")
    sector_items=list(SECTORS.items())
    for row_start in range(0,len(sector_items),3):
        row_items=sector_items[row_start:row_start+3]
        cols=st.columns(3)
        for col,(name,info) in zip(cols,row_items):
            with col:
                photo_card(name,info["description"],info["image"])
                st.write("")
                st.markdown("**Familles d'emballages**")
                for product_name in info["products"]:
                    st.markdown(f"• {product_name}")
                if st.button("Créer une estimation",key=f"sector_{name}",use_container_width=True):
                    st.session_state.sector=name
                    st.session_state.product=info["products"][0]
                    st.session_state.page="Nouvelle estimation"
                    st.rerun()
    st.info("Les champs spécifiques sont actuellement configurés comme base fonctionnelle. Ils doivent être ajustés selon vos fiches techniques et vos gammes de fabrication réelles.")

# ------------------------------ SCENARIOS ------------------------------
elif page=="Comparaison des scénarios":
    header("Comparaison des scénarios","Comparez plusieurs configurations d'un même emballage et identifiez le coût prédit le plus faible.")
    st.markdown('<div class="panel">',unsafe_allow_html=True)
    sector=st.selectbox("Secteur du produit",list(SECTORS),key="cmp_sector")
    product=st.selectbox("Type d'emballage",SECTORS[sector]["products"],key="cmp_product")
    st.caption("Ajoutez jusqu'à quatre scénarios. Les valeurs ci-dessous sont des exemples de configuration ; la comparaison utilise le mode de prédiction disponible.")
    if "scenario_rows" not in st.session_state: st.session_state.scenario_rows=[]
    with st.form("scenario_form"):
        sc1,sc2,sc3,sc4=st.columns(4)
        with sc1: sname=st.text_input("Nom du scénario",value=f"Scénario {len(st.session_state.scenario_rows)+1}")
        with sc2: sg=st.number_input("Grammage (g/m²)",min_value=80,value=450,step=10)
        with sc3: sl=st.number_input("Longueur (mm)",min_value=1,value=300)
        with sc4: sw=st.number_input("Largeur (mm)",min_value=1,value=200)
        ss1,ss2=st.columns(2)
        with ss1: scarton=st.selectbox("Carton",CARTON_TYPES)
        with ss2: sflute=st.selectbox("Cannelure",FLUTES)
        add=st.form_submit_button("＋ Ajouter ce scénario")
    if add:
        if len(st.session_state.scenario_rows)>=4: st.warning("Maximum de quatre scénarios.")
        else:
            area=(sl*sw+2*sl*150+2*sw*150)/1e6
            factor={"Carton ondulé":1.0,"Carton compact":1.12,"Kraft":1.06}[scarton]
            ff={"Double cannelure BC":1.35,"Cannelure C":1.16,"Cannelure B":1.08,"Micro-cannelure E":.95,"Non applicable":1}[sflute]
            cost=.65+area*sg*.006*factor*ff
            st.session_state.scenario_rows.append({"Scénario":sname,"Carton":scarton,"Grammage":sg,"Longueur":sl,"Largeur":sw,"Cannelure":sflute,"Coût illustratif (DH/unité)":round(cost,2),"Statut":"À valider"})
    if st.session_state.scenario_rows:
        dfsc=pd.DataFrame(st.session_state.scenario_rows)
        st.dataframe(dfsc,use_container_width=True,hide_index=True)
        fig=px.bar(dfsc,x="Scénario",y="Coût illustratif (DH/unité)",color="Scénario",text_auto=".2f")
        fig.update_layout(showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(style_plotly(fig),use_container_width=True)
        st.warning("Comparaison illustrative : les scénarios ne sont pas encore contrôlés par une table de compatibilité validée et les coûts ne proviennent pas du modèle industriel.")
        if st.button("Effacer les scénarios"): st.session_state.scenario_rows=[];st.rerun()
    else: st.info("Ajoutez votre premier scénario pour commencer la comparaison.")
    st.markdown('</div>',unsafe_allow_html=True)

# ------------------------------ MODELS ------------------------------
elif page=="Modèles IA":
    header("Modèles IA","Importez votre historique, entraînez les algorithmes et comparez leurs performances.")
    st.markdown('<div class="panel">',unsafe_allow_html=True)
    st.markdown("**01 · Importer les données industrielles**")
    uploaded=st.file_uploader("Fichier historique CSV ou Excel",type=["csv","xlsx"])
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                df=pd.read_csv(uploaded)
            else:
                df=pd.read_excel(uploaded)
            st.session_state.uploaded_df=df
            st.success(f"Fichier chargé : {len(df)} lignes et {len(df.columns)} colonnes.")
        except Exception as e: st.error(f"Lecture impossible : {e}")
    df=st.session_state.uploaded_df
    if df is not None:
        st.markdown("**Aperçu des données**")
        st.dataframe(df.head(8),use_container_width=True)
        target_guess=find_target(df)
        targets=list(df.columns)
        target=st.selectbox("Colonne représentant le coût unitaire en DH",targets,index=targets.index(target_guess) if target_guess in targets else 0)
        st.caption("Choisissez une colonne de coût unitaire comparable entre les lignes. Ne sélectionnez pas un prix de vente.")
        if st.button("⚙️  ENTRAÎNER ET COMPARER LES MODÈLES",use_container_width=True):
            try:
                bundle_new,metrics=train_models(df,target)
                joblib.dump(bundle_new,MODEL_PATH)
                with open(METRICS_PATH,"w",encoding="utf-8") as f: json.dump(metrics,f,ensure_ascii=False,indent=2)
                df.to_csv(DATA_PATH,index=False)
                st.session_state.model_metrics=metrics
                st.session_state.trained=True
                st.success(f"Entraînement terminé. Modèle retenu : {bundle_new['best_model']}")
            except Exception as e: st.error(f"Erreur pendant l'entraînement : {e}")
    else:
        st.info("Aucun fichier chargé. Vous pouvez importer l'historique de production depuis Excel ou CSV. Le mode démonstration ne remplace pas vos données réelles.")
    st.markdown('</div>',unsafe_allow_html=True)
    bundle=load_model_bundle()
    if bundle:
        st.write("")
        st.markdown("**02 · Résultats du dernier entraînement**")
        m=bundle["metrics"]
        metric_df=pd.DataFrame(m).T.reset_index().rename(columns={"index":"Modèle"})
        st.dataframe(metric_df,use_container_width=True,hide_index=True)
        fig=px.bar(metric_df,x="Modèle",y="MAE",color="Modèle",text_auto=".3f",title="Comparaison des erreurs absolues moyennes (MAE)")
        fig.update_layout(showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(style_plotly(fig),use_container_width=True)
        st.success(f"Modèle retenu automatiquement : {bundle['best_model']}")
    else:
        st.warning("Aucun pipeline entraîné avec vos données n'est encore disponible. Les prédictions restent en mode démonstration.")

# ------------------------------ ANALYSIS / HISTORY / DATA ------------------------------
elif page=="Analyse des coûts":
    st.markdown('<div id="pilotage"></div>',unsafe_allow_html=True)
    header("Pilotage industriel","Analysez les coûts, comparez les configurations et suivez les performances de production.")
    tab_compare, tab_analysis, tab_history, tab_data, tab_method = st.tabs([
        "Comparaison", "Analyse des coûts", "Historique", "Données & modèles IA", "Méthodologie"
    ])

    with tab_compare:
        mini_photo_head("Comparaison des scénarios","Comparez les structures, matières et coûts unitaires.","ecommerce_packaging.jpg")
        st.markdown("**Comparer jusqu'à quatre configurations d'emballage**")
        cmp_sector = st.selectbox("Secteur du produit", list(SECTORS), key="pilot_cmp_sector")
        cmp_product = st.selectbox("Type d'emballage", SECTORS[cmp_sector]["products"], key="pilot_cmp_product")
        st.caption("Les coûts ci-dessous sont des indicateurs de comparaison illustratifs. Validez les résultats avec vos coûts de production réels.")
        if "scenario_rows" not in st.session_state:
            st.session_state.scenario_rows = []
        with st.form("pilot_scenario_form"):
            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                sname = st.text_input("Nom du scénario", value=f"Scénario {len(st.session_state.scenario_rows)+1}")
            with sc2:
                sg = st.number_input("Grammage (g/m²)", min_value=80, value=450, step=10)
            with sc3:
                sl = st.number_input("Longueur (mm)", min_value=1, value=300)
            with sc4:
                sw = st.number_input("Largeur (mm)", min_value=1, value=200)
            ss1, ss2 = st.columns(2)
            with ss1:
                scarton = st.selectbox("Type de carton", CARTON_TYPES, key="pilot_scenario_carton")
            with ss2:
                sflute = st.selectbox("Cannelure", FLUTES, key="pilot_scenario_flute")
            add_scenario = st.form_submit_button("Ajouter ce scénario")
        if add_scenario:
            if len(st.session_state.scenario_rows) >= 4:
                st.warning("Maximum de quatre scénarios.")
            else:
                area = (sl*sw + 2*sl*150 + 2*sw*150)/1e6
                factor = {"Carton ondulé":1.0, "Carton compact":1.12, "Kraft":1.06}[scarton]
                ff = {"Double cannelure BC":1.35, "Cannelure C":1.16, "Cannelure B":1.08, "Micro-cannelure E":.95, "Non applicable":1}[sflute]
                cost = .65 + area*sg*.006*factor*ff
                st.session_state.scenario_rows.append({
                    "Scénario":sname, "Secteur":cmp_sector, "Emballage":cmp_product,
                    "Carton":scarton, "Grammage":sg, "Longueur":sl, "Largeur":sw,
                    "Coût indicatif (DH/unité)":round(cost,2), "Statut":"À valider"
                })
        if st.session_state.scenario_rows:
            dfsc = pd.DataFrame(st.session_state.scenario_rows)
            st.dataframe(dfsc, use_container_width=True, hide_index=True)
            fig = px.bar(dfsc, x="Scénario", y="Coût indicatif (DH/unité)", color="Scénario", text_auto=".2f")
            fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(style_plotly(fig),use_container_width=True)
            st.warning("Comparaison indicative : ces scénarios utilisent une formule simplifiée, pas le modèle industriel entraîné.")
            if st.button("Effacer les scénarios comparés", key="clear_pilot_scenarios"):
                st.session_state.scenario_rows = []
                st.rerun()
        else:
            st.info("Ajoutez votre premier scénario pour commencer la comparaison.")

    with tab_analysis:
        mini_photo_head("Analyse des coûts","Lecture visuelle des simulations et indicateurs.","fruits_legumes_packaging.jpg")
        hist=pd.DataFrame(st.session_state.history)
        if hist.empty:
            st.info("Les analyses apparaîtront après les premières estimations.")
        else:
            a,b,c=st.columns(3)
            with a: st.metric("Nombre de simulations",len(hist))
            with b: st.metric("Coût moyen",money(hist["cout_estime_dh"].mean()))
            with c: st.metric("Coût minimum",money(hist["cout_estime_dh"].min()))
            left,right=st.columns(2)
            with left:
                fig=px.bar(hist,x="emballage",y="cout_estime_dh",color="secteur",title="Coût estimé par emballage")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",legend_title_text="")
                st.plotly_chart(style_plotly(fig),use_container_width=True)
            with right:
                fig=px.pie(hist,names="secteur",values="cout_estime_dh",hole=.58,title="Répartition des coûts estimés")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(style_plotly(fig),use_container_width=True)
            st.caption("Les graphiques reflètent les simulations de cette session. Les estimations de démonstration sont illustratives.")

    with tab_history:
        mini_photo_head("Historique de production","Consultez et exportez les estimations de la session.","hero_packaging.jpg")
        hist=pd.DataFrame(st.session_state.history)
        if hist.empty:
            st.info("Votre historique est vide. Effectuez une estimation pour alimenter cette section.")
        else:
            st.dataframe(hist,use_container_width=True,hide_index=True)
            csv=hist.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Télécharger l'historique CSV",csv,"historique_costpredict.csv","text/csv")
            if st.button("Effacer l'historique de session"):
                st.session_state.history=[];st.session_state.estimate_result=None;st.rerun()

    with tab_data:
        mini_photo_head("Données & modèles IA","Import, apprentissage et validation du modèle.","electromenager_packaging.jpg")
        st.markdown("**Importer l'historique de production**")
        uploaded=st.file_uploader("Fichier historique CSV ou Excel",type=["csv","xlsx"],key="analysis_data_upload")
        if uploaded is not None:
            try:
                imported=pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
                st.session_state.uploaded_df=imported
                st.success(f"Fichier chargé : {len(imported)} lignes et {len(imported.columns)} colonnes.")
            except Exception as ex:
                st.error(f"Lecture impossible : {ex}")
        df=st.session_state.uploaded_df
        if df is not None:
            st.dataframe(df.head(8),use_container_width=True)
            target_guess=find_target(df)
            target_options=list(df.columns)
            target=st.selectbox("Colonne du coût unitaire de fabrication (DH)",target_options,index=target_options.index(target_guess) if target_guess in target_options else 0)
            st.caption("Sélectionnez un coût unitaire de fabrication homogène, et non un prix de vente.")
            if st.button("ENTRAÎNER ET COMPARER LES MODÈLES",use_container_width=True):
                try:
                    bundle_new,metrics=train_models(df,target)
                    joblib.dump(bundle_new,MODEL_PATH)
                    with open(METRICS_PATH,"w",encoding="utf-8") as f:
                        json.dump(metrics,f,ensure_ascii=False,indent=2)
                    df.to_csv(DATA_PATH,index=False)
                    st.success(f"Entraînement terminé. Modèle retenu : {bundle_new['best_model']}")
                    st.rerun()
                except Exception as ex:
                    st.error(f"Erreur pendant l'entraînement : {ex}")
        else:
            st.info("Importez le fichier Excel/CSV de l'usine pour entraîner le modèle sur vos données réelles.")
        bundle=load_model_bundle()
        if bundle:
            st.markdown("**Performances du modèle**")
            metric_df=pd.DataFrame(bundle["metrics"]).T.reset_index().rename(columns={"index":"Modèle"})
            st.dataframe(metric_df,use_container_width=True,hide_index=True)
            st.success(f"Modèle retenu automatiquement : {bundle['best_model']}")
        else:
            st.warning("Aucun modèle industriel entraîné. Les estimations restent en mode démonstration.")

    with tab_method:
        mini_photo_head("Méthodologie","Transparence sur les données et la performance.","cosmetique_packaging.jpg")
        st.markdown("**Méthode de travail et limites du modèle**")
        left_method, right_method = st.columns(2)
        with left_method:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Pipeline Machine Learning**")
            for i, item in enumerate([
                "Collecte et audit des données industrielles",
                "Nettoyage et contrôle des unités",
                "Prétraitement et encodage",
                "Entraînement des modèles candidats",
                "Évaluation sur un jeu de test",
                "Sauvegarde du pipeline retenu",
            ], 1):
                st.markdown(f"**{i:02d}** · {item}")
            st.markdown("</div>", unsafe_allow_html=True)
        with right_method:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Indicateurs de performance**")
            st.markdown("- **MAE** : erreur absolue moyenne, en DH.")
            st.markdown("- **RMSE** : pénalise davantage les grandes erreurs.")
            st.markdown("- **R²** : part de variance expliquée.")
            st.markdown("- **MAPE** : erreur relative, prudence près de zéro.")
            st.markdown("</div>", unsafe_allow_html=True)
        st.warning("Un modèle entraîné sur des données simulées ou peu représentatives n'est pas une validation industrielle. Vérifiez les résultats sur des commandes réelles.")
        st.caption("CostPredict AI estime un coût unitaire de fabrication en DH. Il ne calcule ni prix de vente, ni marge, ni coût total de commande.")

# ------------------------------ METHODOLOGY ------------------------------
elif page=="Méthodologie":
    header("Méthodologie","Comprendre les données, les modèles et les limites de l'estimation.")
    c1,c2=st.columns(2)
    with c1:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("**Pipeline Machine Learning**")
        for i,t in enumerate(["Collecte et audit des données","Nettoyage et contrôle des unités","Prétraitement et encodage","Entraînement (Linear Regression / Random Forest)","Évaluation sur jeu de test","Sauvegarde du pipeline Joblib"],1):
            st.markdown(f"**{i:02d}** · {t}")
        st.markdown('</div>',unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("**Indicateurs de performance**")
        st.markdown("- **MAE** : erreur absolue moyenne, en DH.")
        st.markdown("- **RMSE** : pénalise davantage les grandes erreurs.")
        st.markdown("- **R²** : mesure la part de variance expliquée.")
        st.markdown("- **MAPE** : erreur relative, à interpréter avec prudence près de zéro.")
        st.markdown('</div>',unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="warning-box"><b>Limite fondamentale :</b> un modèle entraîné sur des données simulées ou insuffisamment représentatives ne constitue pas une validation industrielle. Toute donnée de démonstration doit être identifiée comme telle.</div>',unsafe_allow_html=True)
    st.markdown("**Périmètre de la prédiction**")
    st.write("CostPredict AI estime le coût unitaire de fabrication en DH. Il ne calcule ni le prix de vente, ni la marge commerciale, ni le coût total d'une commande. Les effets de quantité ne sont pris en compte que si le dataset et le modèle les intègrent de manière cohérente.")

# ------------------------------ ABOUT ------------------------------
elif page=="À propos":
    header("À propos de CostPredict AI","Une solution d'aide à la décision pour la fabrication des emballages.")
    st.markdown('<div class="panel">',unsafe_allow_html=True)
    st.markdown("### CARTONPACK INDUSTRIES")
    st.markdown("**CostPredict AI** est une application d'aide à l'estimation du coût unitaire de fabrication des emballages en carton.")
    st.write("Elle est conçue pour accompagner les équipes méthodes, production et chiffrage dans l'analyse des caractéristiques techniques et la comparaison de scénarios.")
    st.markdown("**Technologies**")
    st.write("Python · Streamlit · Pandas · Scikit-learn · Joblib · Plotly")
    st.caption("Version 1.0 — Application locale de démonstration et d'analyse.")
    st.markdown('</div>',unsafe_allow_html=True)

st.markdown('<div style="border-top:1px solid #E7DED2;margin-top:34px;padding-top:13px;color:#89918B;font-size:11px;display:flex;justify-content:space-between;"><span>© CartonPack Industries · CostPredict AI</span><span>Estimation du coût unitaire de fabrication · DH</span></div>',unsafe_allow_html=True)
