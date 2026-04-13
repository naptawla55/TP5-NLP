"""
Etape 4 -- Polarite lexicale des mots via SentiWordNet

Pour chaque mot de contenu (hors stop words / ponctuation) :
  1. Convertir le PoS tag spaCy en PoS WordNet (n, v, a, r)
  2. Chercher le mot dans SentiWordNet
  3. Recuperer pos_score, neg_score, obj_score
  4. Inverser la polarite si le token est marque negated (etape 3)
  5. Assigner : positive | negative | neutral selon le score dominant

Visualisations :
  - Distribution positive/negative/neutral par fichier (bar chart)
  - Top 20 mots positifs et negatifs par domaine (restaurants / laptops)

Resultats sauvegardes dans lexical_scores.pkl
"""

import pickle
import os
import matplotlib
matplotlib.use("Agg")   # pas besoin d'ecran
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from collections import defaultdict, Counter
from nltk.corpus import sentiwordnet as swn
from nltk.corpus import wordnet as wn

from parser import load_all_datasets

OUTPUT_PKL  = os.path.join(os.path.dirname(__file__), "lexical_scores.pkl")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "plots")
PREPROC_PKL = os.path.join(os.path.dirname(__file__), "preprocessed.pkl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Correspondance PoS spaCy -> WordNet
# ---------------------------------------------------------------------------
POS_MAP = {
    "ADJ":  wn.ADJ,
    "ADV":  wn.ADV,
    "NOUN": wn.NOUN,
    "VERB": wn.VERB,
}


def spacy_pos_to_wn(pos: str):
    return POS_MAP.get(pos, None)


# ---------------------------------------------------------------------------
# Lookup SentiWordNet
# ---------------------------------------------------------------------------

def get_swn_scores(lemma: str, wn_pos) -> dict | None:
    """
    Retourne les scores SentiWordNet pour un lemme/PoS.
    Utilise le premier synset disponible (le plus frequent).
    Retourne None si le mot est absent.
    """
    if wn_pos is None:
        synsets = list(swn.senti_synsets(lemma))
    else:
        synsets = list(swn.senti_synsets(lemma, wn_pos))

    if not synsets:
        return None

    s = synsets[0]
    return {
        "pos_score": s.pos_score(),
        "neg_score": s.neg_score(),
        "obj_score": s.obj_score(),
    }


def scores_to_polarity(pos_score: float, neg_score: float, negated: bool) -> str:
    """
    Convertit les scores en etiquette de polarite.
    Si negated=True, on inverse pos <-> neg.
    """
    if negated:
        pos_score, neg_score = neg_score, pos_score

    if pos_score == neg_score == 0:
        return "neutral"
    if pos_score > neg_score:
        return "positive"
    if neg_score > pos_score:
        return "negative"
    return "neutral"


# ---------------------------------------------------------------------------
# Traitement d'un dataset
# ---------------------------------------------------------------------------

def process_dataset(preprocessed: dict) -> list:
    """
    Pour chaque token de contenu de chaque phrase,
    effectue le lookup SentiWordNet et retourne une liste de dicts.
    """
    rows = []
    for sid, data in preprocessed.items():
        for tok in data["tokens"]:
            # Garder uniquement les tokens de contenu
            if tok["is_stop"] or tok["is_punct"] or tok["is_space"]:
                continue

            wn_pos = spacy_pos_to_wn(tok["pos"])
            scores = get_swn_scores(tok["lemma"], wn_pos)

            if scores is None:
                continue

            polarity = scores_to_polarity(
                scores["pos_score"], scores["neg_score"], tok["negated"]
            )

            rows.append({
                "sentence_id": sid,
                "token":       tok["text"],
                "lemma":       tok["lemma"],
                "pos":         tok["pos"],
                "negated":     tok["negated"],
                "pos_score":   scores["pos_score"],
                "neg_score":   scores["neg_score"],
                "obj_score":   scores["obj_score"],
                "polarity":    polarity,
            })
    return rows


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_polarity_distribution(results: dict):
    """
    Bar chart de la distribution positive/negative/neutral pour les 4 fichiers.
    """
    labels   = []
    pos_vals = []
    neg_vals = []
    neu_vals = []

    # Regrouper par domaine (train + test gold)
    display_names = {
        "restaurants_train":     "Restaurants\nTrain",
        "laptop_train":          "Laptops\nTrain",
        "restaurants_test_gold": "Restaurants\nTest",
        "laptop_test_gold":      "Laptops\nTest",
    }

    for key, display in display_names.items():
        if key not in results:
            continue
        df = pd.DataFrame(results[key])
        if df.empty:
            continue
        counts = df["polarity"].value_counts()
        total  = len(df)
        labels.append(display)
        pos_vals.append(counts.get("positive", 0) / total * 100)
        neg_vals.append(counts.get("negative", 0) / total * 100)
        neu_vals.append(counts.get("neutral",  0) / total * 100)

    x = range(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([i - width for i in x], pos_vals, width, label="Positive", color="#4CAF50")
    ax.bar([i         for i in x], neg_vals, width, label="Negative", color="#F44336")
    ax.bar([i + width for i in x], neu_vals, width, label="Neutral",  color="#9E9E9E")

    ax.set_ylabel("% des mots trouves dans SentiWordNet")
    ax.set_title("Distribution de polarite lexicale par dataset")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "polarity_distribution.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Graphique sauvegarde : {path}")


def plot_top_words(results: dict, domain: str, dataset_key: str):
    """
    Barres horizontales : top 20 mots positifs et negatifs.
    """
    if dataset_key not in results:
        return

    df = pd.DataFrame(results[dataset_key])
    if df.empty:
        return

    top_pos = (
        df[df["polarity"] == "positive"]
        .groupby("lemma")["pos_score"].mean()
        .nlargest(20)
    )
    top_neg = (
        df[df["polarity"] == "negative"]
        .groupby("lemma")["neg_score"].mean()
        .nlargest(20)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].barh(top_pos.index[::-1], top_pos.values[::-1], color="#4CAF50")
    axes[0].set_title(f"Top 20 mots positifs - {domain}")
    axes[0].set_xlabel("Score positif moyen")

    axes[1].barh(top_neg.index[::-1], top_neg.values[::-1], color="#F44336")
    axes[1].set_title(f"Top 20 mots negatifs - {domain}")
    axes[1].set_xlabel("Score negatif moyen")

    plt.suptitle(f"Mots les plus polarises -- {domain} (train)", fontsize=13)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"top_words_{domain.lower()}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Graphique sauvegarde : {path}")


def plot_coverage(results: dict, datasets: dict):
    """
    Pie chart : proportion de mots trouves vs non trouves dans SentiWordNet.
    """
    labels_display = {
        "restaurants_train":     "Restaurants Train",
        "laptop_train":          "Laptops Train",
        "restaurants_test_gold": "Restaurants Test",
        "laptop_test_gold":      "Laptops Test",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, (key, display) in enumerate(labels_display.items()):
        if key not in results or key not in datasets:
            continue

        # Compter total tokens de contenu
        with open(PREPROC_PKL, "rb") as f:
            all_preprocessed = pickle.load(f)

        total_content = sum(
            1 for sid, data in all_preprocessed[key].items()
            for tok in data["tokens"]
            if not tok["is_stop"] and not tok["is_punct"] and not tok["is_space"]
        )
        found = len(results[key])
        not_found = total_content - found

        axes[idx].pie(
            [found, not_found],
            labels=["Trouves", "Non trouves"],
            colors=["#42A5F5", "#BDBDBD"],
            autopct="%1.1f%%",
            startangle=90,
        )
        axes[idx].set_title(display)

    plt.suptitle("Couverture SentiWordNet par dataset", fontsize=13)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "swn_coverage.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Graphique sauvegarde : {path}")


# ---------------------------------------------------------------------------
# Execution principale
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Charger les donnees preprocessees
    print("Chargement des donnees preprocessees...")
    with open(PREPROC_PKL, "rb") as f:
        all_preprocessed = pickle.load(f)

    datasets = load_all_datasets()

    # Traitement
    all_results = {}
    for name, preprocessed in all_preprocessed.items():
        print(f"Traitement SentiWordNet : {name}...")
        rows = process_dataset(preprocessed)
        all_results[name] = rows
        df = pd.DataFrame(rows)
        if not df.empty:
            counts = df["polarity"].value_counts()
            total  = len(df)
            print(f"  Mots trouves : {total:5d} | "
                  f"positive={counts.get('positive',0):4d} "
                  f"({counts.get('positive',0)/total*100:.1f}%)  "
                  f"negative={counts.get('negative',0):4d} "
                  f"({counts.get('negative',0)/total*100:.1f}%)  "
                  f"neutral={counts.get('neutral',0):4d} "
                  f"({counts.get('neutral',0)/total*100:.1f}%)")

    # Sauvegarde
    with open(OUTPUT_PKL, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\nScores sauvegardes dans : {OUTPUT_PKL}")

    # Visualisations
    print("\nGeneration des graphiques...")
    plot_polarity_distribution(all_results)
    plot_top_words(all_results, "Restaurants", "restaurants_train")
    plot_top_words(all_results, "Laptops",     "laptop_train")
    plot_coverage(all_results, datasets)

    # Resume final
    print("\n=== RESUME ===")
    for name, rows in all_results.items():
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        counts = df["polarity"].value_counts()
        print(f"{name:35s} | pos={counts.get('positive',0):4d} "
              f"neg={counts.get('negative',0):4d} "
              f"neu={counts.get('neutral',0):4d}")

    print("\n[Etape 4 terminee] Graphiques dans le dossier plots/")
