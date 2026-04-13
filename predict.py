"""
Etape 6 -- Prediction sur les fichiers NoLabels

Utilise le meilleur modele (SVM) entraine a l'etape 5 pour :
  1. Predire la polarite des aspectTerms dans les fichiers NoLabels
  2. Predire la polarite des aspectCategories (restaurants uniquement)
     par agregation des predictions des aspectTerms de la phrase
  3. Remplir les attributs polarity="" dans les XML originaux
  4. Sauvegarder les fichiers annotes dans le dossier predictions/

Les predictions sont egalement comparees aux fichiers Gold pour
produire un rapport d'evaluation final.
"""

import os
import pickle
import copy
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

from parser import load_all_datasets
from aspect_polarity import (
    extract_features,
    predict_rule_based,
    get_token_scores_map,
    VALID_LABELS,
)

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
DATA_DIR    = os.path.join(os.path.dirname(__file__), "data", "data")
PREPROC_PKL = os.path.join(os.path.dirname(__file__), "preprocessed.pkl")
LEXICAL_PKL = os.path.join(os.path.dirname(__file__), "lexical_scores.pkl")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "predictions")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
print("Chargement des donnees...")
with open(PREPROC_PKL, "rb") as f:
    preprocessed = pickle.load(f)
with open(LEXICAL_PKL, "rb") as f:
    lexical = pickle.load(f)
datasets = load_all_datasets()


# ---------------------------------------------------------------------------
# Entrainement du SVM sur le train complet
# ---------------------------------------------------------------------------

def train_svm(train_key: str) -> LinearSVC:
    df_train = datasets[train_key]["aspects"]
    df_train = df_train[df_train["polarity"].isin(VALID_LABELS)].copy()

    X = extract_features(df_train, preprocessed[train_key], lexical[train_key])
    y = df_train["polarity"].values

    clf = LinearSVC(max_iter=2000, random_state=42, class_weight="balanced")
    clf.fit(X, y)
    print(f"  SVM entraine sur {len(y)} aspects ({train_key})")
    return clf


# ---------------------------------------------------------------------------
# Prediction des categories par vote majoritaire des aspects de la phrase
# ---------------------------------------------------------------------------

def predict_categories(df_aspects_pred: pd.DataFrame,
                       df_categories: pd.DataFrame) -> pd.DataFrame:
    """
    Pour chaque aspectCategory d'une phrase, assigne la polarite
    par vote majoritaire parmi les aspectTerms de la meme phrase.
    Si la phrase n'a pas d'aspectTerms, retourne 'neutral'.
    """
    # Vote par phrase
    sentence_vote = (
        df_aspects_pred.groupby("sentence_id")["pred_polarity"]
        .agg(lambda x: Counter(x).most_common(1)[0][0])
        .to_dict()
    )

    df_cat = df_categories.copy()
    df_cat["pred_polarity"] = df_cat["sentence_id"].map(
        lambda sid: sentence_vote.get(sid, "neutral")
    )
    return df_cat


# ---------------------------------------------------------------------------
# Ecriture du XML annote
# ---------------------------------------------------------------------------

def write_predicted_xml(src_path: str, dst_path: str,
                        aspect_preds: dict, category_preds: dict):
    """
    Recopie le XML source en remplissant les polarity="" vides.

    aspect_preds    : { (sentence_id, term) -> polarity }
    category_preds  : { (sentence_id, category) -> polarity }
    """
    tree = ET.parse(src_path)
    root = tree.getroot()

    for sentence in root.findall("sentence"):
        sid = sentence.get("id")

        at_el = sentence.find("aspectTerms")
        if at_el is not None:
            for at in at_el.findall("aspectTerm"):
                key = (sid, at.get("term", ""))
                pred = aspect_preds.get(key, "neutral")
                at.set("polarity", pred)

        ac_el = sentence.find("aspectCategories")
        if ac_el is not None:
            for ac in ac_el.findall("aspectCategory"):
                key = (sid, ac.get("category", ""))
                pred = category_preds.get(key, "neutral")
                ac.set("polarity", pred)

    ET.indent(tree, space="    ")
    tree.write(dst_path, encoding="unicode", xml_declaration=True)
    print(f"  XML annote : {dst_path}")


# ---------------------------------------------------------------------------
# Evaluation finale
# ---------------------------------------------------------------------------

def evaluate_final(df_nolabels: pd.DataFrame, df_gold: pd.DataFrame,
                   pred_col: str, label: str):
    """
    Compare les predictions aux labels gold.
    Aligne sur (sentence_id, term).
    """
    gold_map = (
        df_gold.set_index(["sentence_id", "term"])["polarity"]
        .apply(lambda p: p if p in VALID_LABELS else None)
        .dropna()
        .to_dict()
    )
    pred_map = df_nolabels.set_index(["sentence_id", "term"])[pred_col].to_dict()

    y_true, y_pred = [], []
    for key, gold_label in gold_map.items():
        if key in pred_map:
            y_true.append(gold_label)
            y_pred.append(pred_map[key])

    print(f"\n{'='*60}")
    print(f"  Evaluation finale -- {label}")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred,
                                labels=["positive", "negative", "neutral"],
                                zero_division=0))
    return y_true, y_pred


# ---------------------------------------------------------------------------
# PIPELINE PRINCIPAL
# ---------------------------------------------------------------------------

configs = [
    {
        "domain":         "Restaurants",
        "train_key":      "restaurants_train",
        "nolabels_key":   "restaurants_test_nolabels",
        "gold_key":       "restaurants_test_gold",
        "nolabels_file":  "Restaurants_Test_NoLabels.xml",
        "output_file":    "Restaurants_Test_Predicted.xml",
        "has_categories": True,
    },
    {
        "domain":         "Laptops",
        "train_key":      "laptop_train",
        "nolabels_key":   "laptop_test_nolabels",
        "gold_key":       "laptop_test_gold",
        "nolabels_file":  "Laptop_Test_NoLabels.xml",
        "output_file":    "Laptop_Test_Predicted.xml",
        "has_categories": False,
    },
]

for cfg in configs:
    print(f"\n{'#'*60}")
    print(f"  {cfg['domain']}")
    print(f"{'#'*60}")

    # --- Entrainement ---
    svm = train_svm(cfg["train_key"])

    # --- Prediction aspectTerms ---
    df_test = datasets[cfg["nolabels_key"]]["aspects"].copy()

    X_test = extract_features(
        df_test,
        preprocessed[cfg["nolabels_key"]],
        lexical[cfg["nolabels_key"]],
    )
    df_test["pred_polarity"] = svm.predict(X_test)

    # --- Prediction aspectCategories (restaurants) ---
    df_cats = datasets[cfg["nolabels_key"]]["categories"].copy()
    if cfg["has_categories"] and not df_cats.empty:
        df_cats = predict_categories(df_test, df_cats)

    # --- Construire les dicts de lookup pour l'ecriture XML ---
    aspect_preds = {
        (row["sentence_id"], row["term"]): row["pred_polarity"]
        for _, row in df_test.iterrows()
    }
    category_preds = {}
    if cfg["has_categories"] and not df_cats.empty:
        category_preds = {
            (row["sentence_id"], row["category"]): row["pred_polarity"]
            for _, row in df_cats.iterrows()
        }

    # --- Ecriture XML ---
    src = os.path.join(DATA_DIR, cfg["nolabels_file"])
    dst = os.path.join(OUTPUT_DIR, cfg["output_file"])
    write_predicted_xml(src, dst, aspect_preds, category_preds)

    # --- Evaluation ---
    df_gold = datasets[cfg["gold_key"]]["aspects"]
    evaluate_final(df_test, df_gold, "pred_polarity", cfg["domain"])

    # --- Afficher un extrait des predictions ---
    print(f"\n  Extrait des predictions (10 premiers aspects) :")
    print(f"  {'Sentence':>6}  {'Terme':<30} {'Predit':<10} {'Gold':<10}")
    print(f"  {'-'*60}")

    gold_map = datasets[cfg["gold_key"]]["aspects"].set_index(
        ["sentence_id", "term"])["polarity"].to_dict()

    shown = 0
    for _, row in df_test.iterrows():
        if shown >= 10:
            break
        gold = gold_map.get((row["sentence_id"], row["term"]), "?")
        if gold not in VALID_LABELS:
            continue
        marker = "OK" if row["pred_polarity"] == gold else "X "
        print(f"  [{marker}] {row['sentence_id']:>6}  "
              f"{row['term']:<30} {row['pred_polarity']:<10} {gold:<10}")
        shown += 1

print(f"\n[Etape 6 terminee] Fichiers XML dans : {OUTPUT_DIR}")
