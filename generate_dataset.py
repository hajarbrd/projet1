# -*- coding: utf-8 -*-
"""
Génère data/historique_industriel.csv : base de coûts unitaires (DH) couvrant toutes
les variantes de l'interface (secteur, emballage, carton, cannelure, dimensions,
impression, opérations, options spécifiques au secteur, quantité).
ATTENTION : données SIMULÉES à partir d'une logique de coût industrielle (matière,
transformation, outillage amorti par la quantité). À remplacer par l'historique réel.
Usage : python generate_dataset.py [n_lignes]
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path


SECTORS = {
 "Cosmétique / Makeup": ["Étui cosmétique","Boîte à parfum","Coffret cadeau","Packaging skincare","Boîte maquillage","Emballage premium"],
 "Fruits et légumes": ["Caisse à fruits","Caisse à légumes","Plateau alimentaire","Barquette carton","Caisse ventilée","Caisse de transport"],
 "E-commerce": ["Caisse américaine","Boîte postale","Boîte d'expédition","Boîte à fermeture intégrée","Emballage de protection","Packaging personnalisé"],
 "Électroménager": ["Carton pour réfrigérateur","Carton pour lave-linge","Carton pour four / micro-ondes","Carton pour téléviseur","Emballage petit électroménager","Caisse de transport renforcée"],
 "Cadeaux & emballage cadeau": ["Boîte cadeau rigide","Coffret avec couvercle","Boîte cadeau à fermeture aimantée","Boîte à fenêtre","Étui cadeau pliant","Packaging événementiel personnalisé"],
}
CARTONS = ["Carton ondulé","Carton compact","Kraft"]
FLUTES = ["Micro-cannelure E","Cannelure B","Cannelure C","Double cannelure BC","Non applicable"]
OPS = ["Découpe","Impression","Pliage","Collage","Pelliculage","Vernis","Agrafage","Assemblage manuel"]

# Plages de dimensions (mm) typiques par secteur : (L min,max),(l),(h)
DIMS = {
 "Cosmétique / Makeup": ((60,260),(40,180),(20,160)),
 "Fruits et légumes": ((300,600),(200,400),(80,300)),
 "E-commerce": ((150,600),(100,450),(40,350)),
 "Électroménager": ((300,1100),(250,900),(300,1900)),
 "Cadeaux & emballage cadeau": ((100,400),(80,300),(30,200)),
}
DEFAULT_CARTON = {
 "Cosmétique / Makeup": [.10,.75,.15], "Fruits et légumes": [.90,.02,.08],
 "E-commerce": [.80,.05,.15], "Électroménager": [.92,.02,.06],
 "Cadeaux & emballage cadeau": [.10,.80,.10],
}
GRAM = {
 "Cosmétique / Makeup": [250,300,350,400], "Fruits et légumes": [300,350,400,450,500],
 "E-commerce": [300,350,400,450,500], "Électroménager": [450,500,600,700],
 "Cadeaux & emballage cadeau": [300,350,400,450,500],
}

def generate(n=20000, seed=2024, out=None):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        sec = rng.choice(list(SECTORS))
        prod = rng.choice(SECTORS[sec])
        carton = rng.choice(CARTONS, p=DEFAULT_CARTON[sec])
        (l0,l1),(w0,w1),(h0,h1) = DIMS[sec]
        L = rng.uniform(l0,l1); W = rng.uniform(w0,min(w1,L)+1e-9) if rng.random()<.8 else rng.uniform(w0,w1); H = rng.uniform(h0,h1)
        if carton == "Carton ondulé":
            flute = rng.choice(FLUTES[:4], p=[.10,.38,.30,.22])
        else:
            flute = "Non applicable" if rng.random()<.85 else rng.choice(FLUTES[:4])
        gram = int(rng.choice(GRAM[sec]))
        colors = int(rng.choice([0,1,2,3,4,5,6,7,8], p=[.06,.18,.22,.14,.20,.08,.06,.03,.03]))
        qty = int(rng.choice([100,250,500,1000,2000,3000,5000,10000,20000,50000]))

        # opérations
        ops = {"Découpe":1,"Pliage":1}
        ops["Impression"] = int(colors > 0 and rng.random() < .97)
        ops["Collage"] = int(rng.random() < (.9 if sec in ("Cosmétique / Makeup","Cadeaux & emballage cadeau") else .55))
        ops["Agrafage"] = int((not ops["Collage"]) and rng.random() < .5)
        ops["Assemblage manuel"] = int(rng.random() < (.45 if sec=="Cadeaux & emballage cadeau" else .15))
        ops["Pelliculage"] = int(rng.random() < (.55 if sec in ("Cosmétique / Makeup","Cadeaux & emballage cadeau") else .06))
        ops["Vernis"] = int(rng.random() < (.45 if sec in ("Cosmétique / Makeup","Cadeaux & emballage cadeau") else .08))

        # impression
        if ops["Impression"]:
            pos = rng.choice(["Face extérieure principale","Plusieurs faces extérieures","Intérieur","Extérieur et intérieur"], p=[.5,.3,.05,.15])
            meth = rng.choice(["Flexographie","Offset","Numérique","À confirmer"], p=[.45,.35,.15,.05])
            cov = rng.choice(["Logo / texte localisé","Partielle","Grande surface","Surface complète"], p=[.35,.3,.2,.15])
        else:
            pos, meth, cov = "Face extérieure principale", "À confirmer", "Logo / texte localisé"

        # champs spécifiques secteur (valeurs neutres hors secteur)
        spec = {"pelliculage":"Non applicable","vernis":"Non applicable","ouvertures_ventilation":0,"exigence_humidite":"Non applicable",
                "fermeture":"Non applicable","protection_interieure":"Non applicable","classe_poids_appareil":"Non applicable",
                "niveau_fragilite":"Non applicable","solution_calage":"Non applicable","manutention":"Non applicable",
                "finition_exterieure":"Non applicable","fermeture_decorative":"Non applicable","insert_interieur":"Non applicable",
                "assemblage_coffret":"Non applicable"}
        if sec == "Cosmétique / Makeup":
            spec["pelliculage"] = rng.choice(["Aucun","Mat","Brillant","Soft-touch"], p=[.3,.3,.25,.15])
            spec["vernis"] = rng.choice(["Aucun","Sélectif","Brillant","Mat"], p=[.35,.3,.2,.15])
            ops["Pelliculage"] = int(spec["pelliculage"] != "Aucun"); ops["Vernis"] = int(spec["vernis"] != "Aucun")
        elif sec == "Fruits et légumes":
            spec["ouvertures_ventilation"] = int(rng.integers(0,21))
            spec["exigence_humidite"] = rng.choice(["Standard","Renforcée","Traitement spécifique"], p=[.5,.35,.15])
        elif sec == "E-commerce":
            spec["fermeture"] = rng.choice(["Rabats classiques","Fermeture auto","Boîte postale verrouillable"], p=[.5,.25,.25])
            spec["protection_interieure"] = rng.choice(["Aucune","Cloisons carton","Calage carton"], p=[.6,.2,.2])
        elif sec == "Électroménager":
            spec["classe_poids_appareil"] = rng.choice(["Moins de 5 kg","5 à 15 kg","15 à 30 kg","30 à 60 kg","Plus de 60 kg"], p=[.1,.2,.25,.3,.15])
            spec["niveau_fragilite"] = rng.choice(["Standard","Fragile","Très fragile"], p=[.4,.4,.2])
            spec["solution_calage"] = rng.choice(["Aucun","Calage carton","Coins renforcés","Calage complet"], p=[.15,.35,.25,.25])
            spec["manutention"] = rng.choice(["Manuelle","Poignées découpées","Prévue pour palette"], p=[.3,.4,.3])
        else:
            spec["finition_exterieure"] = rng.choice(["Naturelle","Pelliculage mat","Pelliculage brillant","Soft-touch","Vernis sélectif"], p=[.2,.25,.2,.2,.15])
            spec["fermeture_decorative"] = rng.choice(["Couvercle simple","Fermeture aimantée","Ruban décoratif","Fermeture à rabat"], p=[.35,.2,.25,.2])
            spec["insert_interieur"] = rng.choice(["Aucun","Insert carton","Berceau découpé","Calage personnalisé"], p=[.3,.3,.2,.2])
            spec["assemblage_coffret"] = rng.choice(["Pliage simple","Collage","Assemblage manuel premium"], p=[.3,.4,.3])
            ops["Assemblage manuel"] = int(spec["assemblage_coffret"] == "Assemblage manuel premium" or ops["Assemblage manuel"])
            ops["Pelliculage"] = int(spec["finition_exterieure"] in ("Pelliculage mat","Pelliculage brillant","Soft-touch"))
            ops["Vernis"] = int(spec["finition_exterieure"] == "Vernis sélectif")

        # ---------------- Modèle de coût (DH / unité) ----------------
        Lm, Wm, Hm = L/1000, W/1000, H/1000
        area = 2*(Lm*Wm + Lm*Hm + Wm*Hm) * 0.62 + 0.12*(Lm+Wm)  # développé approx. (m²)
        area *= 1.10                                           # chutes
        price_m2_kg = {"Carton ondulé":5.2,"Carton compact":7.6,"Kraft":6.4}[carton]  # DH/kg
        flute_mult = {"Micro-cannelure E":.92,"Cannelure B":1.0,"Cannelure C":1.10,"Double cannelure BC":1.42,"Non applicable":1.0}[flute]
        if carton != "Carton ondulé": flute_mult = 1.0
        material = area * (gram/1000) * price_m2_kg * flute_mult

        ink = 0.0
        if ops["Impression"]:
            cov_f = {"Logo / texte localisé":.25,"Partielle":.55,"Grande surface":.85,"Surface complète":1.15}[cov]
            meth_f = {"Flexographie":1.0,"Offset":1.35,"Numérique":1.9,"À confirmer":1.15}[meth]
            pos_f = {"Face extérieure principale":1.0,"Plusieurs faces extérieures":1.5,"Intérieur":1.1,"Extérieur et intérieur":1.9}[pos]
            ink = (0.10 + 0.07*colors) * area * 6 * cov_f * meth_f * pos_f
        conv = 0.18 + 0.05*ops["Collage"] + 0.03*ops["Agrafage"]
        conv += 0.35*ops["Assemblage manuel"] + 0.22*ops["Pelliculage"]*area*4 + 0.15*ops["Vernis"]*area*4
        # spécifiques
        extra = 0.0
        if sec=="Cosmétique / Makeup":
            extra += {"Aucun":0,"Mat":.30,"Brillant":.26,"Soft-touch":.55}[spec["pelliculage"]]*area*3
            extra += {"Aucun":0,"Sélectif":.40,"Brillant":.22,"Mat":.20}[spec["vernis"]]*area*3
        elif sec=="Fruits et légumes":
            extra += 0.035*spec["ouvertures_ventilation"]
            material *= {"Standard":1.0,"Renforcée":1.12,"Traitement spécifique":1.28}[spec["exigence_humidite"]]
        elif sec=="E-commerce":
            extra += {"Rabats classiques":0,"Fermeture auto":.18,"Boîte postale verrouillable":.32}[spec["fermeture"]]
            extra += {"Aucune":0,"Cloisons carton":.55*area,"Calage carton":.85*area}[spec["protection_interieure"]]
        elif sec=="Électroménager":
            material *= {"Moins de 5 kg":.95,"5 à 15 kg":1.0,"15 à 30 kg":1.1,"30 à 60 kg":1.25,"Plus de 60 kg":1.45}[spec["classe_poids_appareil"]]
            material *= {"Standard":1.0,"Fragile":1.08,"Très fragile":1.18}[spec["niveau_fragilite"]]
            extra += {"Aucun":0,"Calage carton":1.1,"Coins renforcés":.8,"Calage complet":2.4}[spec["solution_calage"]]*max(.6,area/2)
            extra += {"Manuelle":0,"Poignées découpées":.22,"Prévue pour palette":.45}[spec["manutention"]]
        else:
            extra += {"Naturelle":0,"Pelliculage mat":.30,"Pelliculage brillant":.28,"Soft-touch":.55,"Vernis sélectif":.38}[spec["finition_exterieure"]]*area*3
            extra += {"Couvercle simple":0,"Fermeture aimantée":1.9,"Ruban décoratif":.85,"Fermeture à rabat":.20}[spec["fermeture_decorative"]]
            extra += {"Aucun":0,"Insert carton":.70,"Berceau découpé":1.25,"Calage personnalisé":1.8}[spec["insert_interieur"]]
            extra += {"Pliage simple":0,"Collage":.18,"Assemblage manuel premium":.95}[spec["assemblage_coffret"]]
            if prod in ("Boîte cadeau rigide","Coffret avec couvercle","Boîte cadeau à fermeture aimantée"): material *= 1.6  # carton rigide
            if prod == "Boîte à fenêtre": extra += .30

        # outillage + calage machine amortis sur la quantité
        setup = 350 + 90*colors*ops["Impression"] + 220*(meth=="Offset")*ops["Impression"] + 300*(ops["Pelliculage"] or ops["Vernis"])
        tooling = 600 + 0.0016*(L*W)**0.5*100   # découpe (cliché/forme)
        amort = (setup + tooling) / qty
        vol_disc = 1 - 0.10*np.log10(max(qty,100)/100)/3.0  # remise volume matière

        unit = (material*vol_disc + ink + conv + extra) + amort
        unit *= rng.lognormal(0, 0.045)  # variabilité réelle (aléas atelier)
        unit = max(unit, .30)

        row = dict(secteur=sec, type_emballage=prod, type_carton=carton, longueur_mm=round(L,1), largeur_mm=round(W,1),
                   hauteur_mm=round(H,1), grammage_g_m2=gram, cannelure=flute, nombre_couleurs=colors, quantite_serie=qty,
                   position_impression=pos, type_impression=meth, surface_impression=cov)
        row.update(spec)
        for op in OPS:
            row[f"operation_{op.lower().replace(' ','_')}"] = ops[op]
        row["cout_unitaire_dh"] = round(unit, 3)
        rows.append(row)

    df = pd.DataFrame(rows)
    out = Path(out) if out else Path(__file__).parent / "data" / "historique_industriel.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    d = generate(n)
    print(f"{len(d)} lignes, {d.shape[1]} colonnes -> data/historique_industriel.csv")
