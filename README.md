# CostPredict AI — CartonPack Industries
## Refonte visuelle « Luxe industriel moderne »

### Lancement
Python 3.10+ recommandé.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

### Ce qui a été préservé
Les fonctions métier de préparation des données, génération des données de démonstration, détection de cible, entraînement des modèles et chargement du pipeline restent inchangées :
- `money`
- `init_state`
- `synthetic_dataset`
- `get_training_data`
- `find_target`
- `train_models`
- `load_model_bundle`

Les calculs de coût, les formulaires, les sessions, les imports CSV/Excel, les onglets de pilotage, les historiques, les exports et les graphiques conservent leurs données et leurs traitements. La refonte porte sur les styles, les composants visuels, les photos, les en-têtes et la présentation Plotly.

### Polices Google Fonts
- **Playfair Display 700** — titres hero et signature éditoriale.
- **Manrope 800** — titres de section et composants UI.
- **DM Sans** — texte courant et formulaires.
- **Space Grotesk** — prix, KPI et chiffres.
- **Cormorant Garamond** — accents éditoriaux et univers cosmétique.
- **Fraunces** — titre Fruits & légumes.
- **Sora** — titre E-commerce.
- **Orbitron** — titre Électroménager.
- **Great Vibes** — accents Cadeaux & emballage cadeau.

Les polices sont importées via Google Fonts. Une connexion internet est nécessaire pour leur chargement ; des polices système prennent le relais en cas d'indisponibilité.

### Photos du dossier `assets/`
Toutes les images présentes dans `assets/` avec extension JPG/JPEG/PNG/WEBP sont lues et encodées en base64 au démarrage :
- `cartonpack_logo.jpg` — logo CartonPack d'origine, conservé.
- `hero_packaging.jpg` — hero d'accueil et mini-visuel de sidebar.
- `cosmetique_packaging.jpg` — carte cosmétique et en-tête méthodologie.
- `fruits_legumes_packaging.jpg` — carte fruits & légumes et en-tête analyse.
- `ecommerce_packaging.jpg` — carte e-commerce et en-tête comparaison.
- `electromenager_packaging.jpg` — carte électroménager et en-tête données/IA.
- `cadeau_packaging.jpg` — carte cadeaux.

Si un visuel optionnel est absent, un fallback SVG vert forêt/or est affiché.

### Personnaliser les couleurs et les polices
Le design global est centralisé dans le bloc CSS `:root` au début de `app.py`. Modifier ces variables suffit pour ajuster le thème de marque :

```css
:root {
  --forest:#0B402E;
  --forest-deep:#052D21;
  --gold:#C79A4A;
  --champagne:#E9CD91;
  --cream:#F6F0E7;
  --sector-accent:#C79A4A;
}
```

Les palettes sectorielles se trouvent dans le dictionnaire Python `SECTOR_THEMES` :
- Cosmétique : rose poudré / bordeaux / champagne.
- Fruits & légumes : vert vif / orange / vert profond.
- E-commerce : kraft / bleu électrique / blanc.
- Électroménager : graphite / bleu acier / argent.
- Cadeaux : rouge rubis / or / crème.

Les polices par secteur sont réglées dans le même dictionnaire (`font`).

### Trois écrans de référence — description du rendu
1. **Accueil** : hero panoramique avec photographie, voile vert forêt, titre Playfair Display et accent or ; KPI en verre dépoli ; cinq cartes photo plein cadre, avec les deux dernières centrées.
2. **Estimation** : bandeau photographique propre au secteur, accents chromatiques dynamiques, panneaux translucides, champs à halo doré et aperçu visuel de l'emballage ; résultat sur photographie avec prix Space Grotesk.
3. **Pilotage industriel** : onglets conservés, chacun doté d'un en-tête photo ; tableaux et graphiques Plotly transparents, palette cohérente et info-bulles vert profond.

### Limite de validation
Le fichier a passé la compilation syntaxique Python et les fonctions métier protégées ont été comparées par AST à la version source disponible. Streamlit n'était pas installé dans l'environnement de création ; le rendu interactif doit donc être validé après installation locale avec la commande ci-dessus.

---

## Base de données + modèle ML (ajout)

| Fichier | Rôle |
|---|---|
| `generate_dataset.py` | Génère `data/historique_industriel.csv` (20 000 lignes, 36 colonnes) couvrant toutes les variantes de l'interface : 5 secteurs, 30 types d'emballage, cartons, cannelures, dimensions, grammage, couleurs, quantité, impression (faces / procédé / surface), 8 opérations et les options propres à chaque secteur. |
| `costfeatures.py` | Variables dérivées (surface, volume, masse carton, quantité en log) – partagé entraînement/app. |
| `costtrain.py` | Entraîne 4 modèles (régression linéaire, Random Forest, Gradient Boosting, référence) avec cible en log. |
| `train_model.py` | Lance l'entraînement et sauvegarde `models/costpredict_pipeline.joblib`. |

```bash
python generate_dataset.py 20000   # (re)génère la base
python train_model.py              # (ré)entraîne le modèle
streamlit run app.py               # l'estimation utilise le modèle entraîné
```

Performances sur jeu de test (20 %) : Gradient Boosting R² 0,99 · MAE 0,40 DH · erreur relative ≈ 5 %.

⚠ La base est **simulée** (logique de coût matière + impression + transformation + outillage amorti par la quantité).
Elle sert à faire fonctionner l'outil ; pour des chiffres fiables, remplacez-la par l'historique réel de l'usine
(mêmes noms de colonnes, cf. `data/modele_colonnes_historique.csv`) puis relancez l'entraînement
(ou utilisez le bouton « Entraîner » dans l'app).

### Déploiement GitHub (dépôt léger)
Le dépôt ne contient **pas** le modèle (`models/`) ni le CSV généré (voir `.gitignore`).
Au premier lancement (`streamlit run app.py`, ou sur Streamlit Community Cloud), l'app génère la base simulée
et entraîne le modèle automatiquement (~20-60 s), puis le garde en cache.
Pour utiliser vos données réelles : placez votre CSV dans `data/historique_industriel.csv` (ou importez-le dans l'app) ;
il sera utilisé à la place de la base simulée.
