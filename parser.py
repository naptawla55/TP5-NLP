"""
Étape 2 — Parser les fichiers XML SemEval 2014 (ABSA)
Extrait : sentences, aspectTerms, aspectCategories
"""

import xml.etree.ElementTree as ET
import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "data")

FILES = {
    "restaurants_train":      "Restaurants_Train.xml",
    "laptop_train":           "Laptop_Train.xml",
    "restaurants_test_gold":  "Restaurants_Test_Gold.xml",
    "laptop_test_gold":       "Laptop_Test_Gold.xml",
    "restaurants_test_nolabels": "Restaurants_Test_NoLabels.xml",
    "laptop_test_nolabels":      "Laptop_Test_NoLabels.xml",
}


def parse_xml(filepath: str) -> dict:
    """
    Parse un fichier XML SemEval 2014 ABSA.

    Retourne un dict avec deux DataFrames :
      - 'sentences'   : une ligne par phrase
      - 'aspects'     : une ligne par aspectTerm
      - 'categories'  : une ligne par aspectCategory
    """
    tree = ET.parse(filepath)
    root = tree.getroot()

    sentences_rows = []
    aspects_rows = []
    categories_rows = []

    for sentence in root.findall("sentence"):
        sid = sentence.get("id")
        text_el = sentence.find("text")
        text = text_el.text if text_el is not None else ""

        sentences_rows.append({
            "sentence_id": sid,
            "text": text,
        })

        # --- aspectTerms ---
        aspect_terms_el = sentence.find("aspectTerms")
        if aspect_terms_el is not None:
            for at in aspect_terms_el.findall("aspectTerm"):
                aspects_rows.append({
                    "sentence_id": sid,
                    "term":     at.get("term", ""),
                    "polarity": at.get("polarity", ""),
                    "from":     int(at.get("from", -1)),
                    "to":       int(at.get("to", -1)),
                })

        # --- aspectCategories ---
        aspect_cats_el = sentence.find("aspectCategories")
        if aspect_cats_el is not None:
            for ac in aspect_cats_el.findall("aspectCategory"):
                categories_rows.append({
                    "sentence_id": sid,
                    "category": ac.get("category", ""),
                    "polarity": ac.get("polarity", ""),
                })

    df_sentences   = pd.DataFrame(sentences_rows)
    df_aspects     = pd.DataFrame(aspects_rows)
    df_categories  = pd.DataFrame(categories_rows)

    return {
        "sentences":  df_sentences,
        "aspects":    df_aspects,
        "categories": df_categories,
    }


def load_all_datasets() -> dict:
    """
    Charge les 6 fichiers XML et retourne un dict :
      datasets[nom_dataset] = { 'sentences', 'aspects', 'categories' }
    """
    datasets = {}
    for name, filename in FILES.items():
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            print(f"[WARN] Fichier introuvable : {filepath}")
            continue
        datasets[name] = parse_xml(filepath)
        print(f"[OK] {name:35s} | {len(datasets[name]['sentences']):4d} phrases  "
              f"| {len(datasets[name]['aspects']):4d} aspectTerms  "
              f"| {len(datasets[name]['categories']):4d} categories")
    return datasets


def get_sentence_with_aspects(datasets: dict, name: str) -> pd.DataFrame:
    """
    Retourne un DataFrame fusionné (sentences + aspects) pour un dataset donné.
    Chaque ligne = un aspectTerm avec le texte de sa phrase.
    """
    df_s = datasets[name]["sentences"]
    df_a = datasets[name]["aspects"]
    if df_a.empty:
        return df_s
    return df_s.merge(df_a, on="sentence_id", how="left")


# ---------------------------------------------------------------------------
# Affichage rapide à l'exécution directe
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("Chargement des datasets ABSA SemEval 2014")
    print("=" * 65)
    datasets = load_all_datasets()

    print("\n--- Exemple : Restaurants Train (5 premières phrases) ---")
    print(datasets["restaurants_train"]["sentences"].head())

    print("\n--- Exemple : aspectTerms Restaurants Train ---")
    print(datasets["restaurants_train"]["aspects"].head(10))

    print("\n--- Exemple : aspectCategories Restaurants Train ---")
    print(datasets["restaurants_train"]["categories"].head(10))

    print("\n--- Exemple : fusion phrase + aspects (Laptop Train) ---")
    merged = get_sentence_with_aspects(datasets, "laptop_train")
    print(merged[["sentence_id", "text", "term", "polarity"]].dropna().head(10))

    print("\n[Étape 2 terminée] Toutes les données sont prêtes.")
