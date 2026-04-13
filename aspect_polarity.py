"""
Etape 5 -- Determination de la polarite des termes d'aspect

Approche 1 : Regles
  - Fenetre de N tokens autour de l'aspect
  - Somme des scores SentiWordNet dans la fenetre
  - Inversion si negation detectee
  - Seuils pour trancher positive / negative / neutral

Approche 2 : Machine Learning (scikit-learn)
  - Features : scores SWN dans la fenetre, presence negation,
    PoS de l'aspect, distance au debut/fin de phrase
  - Classifieur : Logistic Regression + SVM + Naive Bayes
  - Entrainement sur *_Train, test sur *_Test_NoLabels
  - Evaluation sur *_Test_Gold

Evaluation : precision, rappel, F1 par classe
"""

import pickle
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder

from parser import load_all_datasets

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
PREPROC_PKL = os.path.join(os.path.dirname(__file__), "preprocessed.pkl")
LEXICAL_PKL = os.path.join(os.path.dirname(__file__), "lexical_scores.pkl")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOW_SIZE = 5          # tokens de contexte autour de l'aspect
VALID_LABELS = {"positive", "negative", "neutral"}

# ---------------------------------------------------------------------------
# Chargement des donnees
# ---------------------------------------------------------------------------

def load_data():
    with open(PREPROC_PKL, "rb") as f:
        preprocessed = pickle.load(f)
    with open(LEXICAL_PKL, "rb") as f:
        lexical = pickle.load(f)
    datasets = load_all_datasets()
    return preprocessed, lexical, datasets


# ---------------------------------------------------------------------------
# Helpers communs
# ---------------------------------------------------------------------------

def get_token_scores_map(lexical_rows: list) -> dict:
    """
    Construit un index { sentence_id -> [liste de dicts token+scores] }
    a partir des lignes de lexical_scores.pkl.
    """
    idx = defaultdict(list)
    for row in lexical_rows:
        idx[row["sentence_id"]].append(row)
    return idx


def find_aspect_token_indices(tokens: list, char_from: int, char_to: int) -> list:
    """
    Retourne les indices (dans la liste tokens) des tokens
    qui appartiennent a un aspect defini par ses offsets caracteres.
    """
    indices = []
    for i, tok in enumerate(tokens):
        tok_start = tok["idx"]
        tok_end   = tok["idx"] + len(tok["text"])
        if tok_start >= char_from and tok_end <= char_to + 1:
            indices.append(i)
    return indices


def get_window_tokens(tokens: list, aspect_indices: list, window: int) -> list:
    """
    Retourne les tokens dans la fenetre [-window, +window]
    autour des tokens de l'aspect (exclu).
    """
    if not aspect_indices:
        return []
    left  = max(0, min(aspect_indices) - window)
    right = min(len(tokens), max(aspect_indices) + window + 1)
    return [
        tokens[i] for i in range(left, right)
        if i not in aspect_indices
    ]


# ============================================================================
# APPROCHE 1 : REGLES
# ============================================================================

def rule_based_polarity(
    tokens: list,
    aspect_indices: list,
    token_score_map: dict,
    sentence_id: str,
    window: int = WINDOW_SIZE,
) -> str:
    """
    Calcule la polarite d'un aspect par agregation des scores SWN
    des tokens de la fenetre contextuelle.
    """
    window_tokens = get_window_tokens(tokens, aspect_indices, window)
    if not window_tokens:
        return "neutral"

    # Construire un acces rapide par position caractere
    lex_by_token = {row["token"]: row for row in token_score_map.get(sentence_id, [])}

    pos_sum = 0.0
    neg_sum = 0.0
    found   = 0

    for tok in window_tokens:
        if tok["is_stop"] or tok["is_punct"] or tok["is_space"]:
            continue
        row = lex_by_token.get(tok["text"])
        if row is None:
            continue
        found += 1
        p = row["pos_score"]
        n = row["neg_score"]
        # Inverser si negation
        if tok["negated"]:
            p, n = n, p
        pos_sum += p
        neg_sum += n

    if found == 0:
        return "neutral"

    diff = pos_sum - neg_sum
    # Seuil empirique
    if diff > 0.05:
        return "positive"
    elif diff < -0.05:
        return "negative"
    else:
        return "neutral"


def predict_rule_based(df_aspects: pd.DataFrame, preprocessed: dict,
                       lexical_rows: list) -> pd.Series:
    token_score_map = get_token_scores_map(lexical_rows)
    predictions = []

    for _, row in df_aspects.iterrows():
        sid = row["sentence_id"]
        data = preprocessed.get(sid)
        if data is None:
            predictions.append("neutral")
            continue

        tokens = data["tokens"]
        aspect_indices = find_aspect_token_indices(tokens, row["from"], row["to"])
        pred = rule_based_polarity(tokens, aspect_indices, token_score_map, sid)
        predictions.append(pred)

    return pd.Series(predictions, index=df_aspects.index)


# ============================================================================
# APPROCHE 2 : MACHINE LEARNING
# ============================================================================

def extract_features(df_aspects: pd.DataFrame, preprocessed: dict,
                     lexical_rows: list) -> np.ndarray:
    """
    Construit la matrice de features pour chaque aspectTerm :
      [0]  pos_sum dans la fenetre
      [1]  neg_sum dans la fenetre
      [2]  pos_sum - neg_sum
      [3]  nb tokens de contenu dans la fenetre
      [4]  presence de negation dans la fenetre (0/1)
      [5]  PoS de l'aspect encode (0=NOUN,1=ADJ,2=VERB,3=OTHER)
      [6]  position relative de l'aspect dans la phrase (0..1)
      [7]  pos_score de l'aspect lui-meme (si presente dans SWN)
      [8]  neg_score de l'aspect lui-meme
    """
    token_score_map = get_token_scores_map(lexical_rows)
    lex_by_sid_token = defaultdict(dict)
    for row in lexical_rows:
        lex_by_sid_token[row["sentence_id"]][row["token"]] = row

    pos_map = {"NOUN": 0, "ADJ": 1, "VERB": 2}
    features = []

    for _, row in df_aspects.iterrows():
        sid   = row["sentence_id"]
        data  = preprocessed.get(sid)
        if data is None:
            features.append([0] * 9)
            continue

        tokens = data["tokens"]
        aspect_indices = find_aspect_token_indices(tokens, row["from"], row["to"])
        window_tokens  = get_window_tokens(tokens, aspect_indices, WINDOW_SIZE)

        pos_sum   = 0.0
        neg_sum   = 0.0
        has_neg   = 0
        n_content = 0

        for tok in window_tokens:
            if tok["is_stop"] or tok["is_punct"] or tok["is_space"]:
                continue
            if tok["negated"]:
                has_neg = 1
            lex_row = lex_by_sid_token[sid].get(tok["text"])
            if lex_row is None:
                continue
            p, n = lex_row["pos_score"], lex_row["neg_score"]
            if tok["negated"]:
                p, n = n, p
            pos_sum += p
            neg_sum += n
            n_content += 1

        # PoS du premier token de l'aspect
        asp_pos = 3
        if aspect_indices:
            asp_pos = pos_map.get(tokens[aspect_indices[0]]["pos"], 3)

        # Position relative de l'aspect
        n_tokens = len(tokens) if tokens else 1
        rel_pos  = (min(aspect_indices) / n_tokens) if aspect_indices else 0.5

        # Score SWN de l'aspect lui-meme
        asp_text   = row["term"]
        asp_lex    = lex_by_sid_token[sid].get(asp_text, {})
        asp_pos_sc = asp_lex.get("pos_score", 0.0)
        asp_neg_sc = asp_lex.get("neg_score", 0.0)

        features.append([
            pos_sum,
            neg_sum,
            pos_sum - neg_sum,
            n_content,
            has_neg,
            asp_pos,
            rel_pos,
            asp_pos_sc,
            asp_neg_sc,
        ])

    return np.array(features, dtype=float)


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate(y_true: list, y_pred: list, title: str) -> dict:
    labels = ["positive", "negative", "neutral"]
    report = classification_report(y_true, y_pred, labels=labels,
                                   zero_division=0, output_dict=True)
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    return report


def plot_confusion_matrix(y_true, y_pred, title, filename):
    labels = ["positive", "negative", "neutral"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Matrice de confusion : {path}")


def plot_f1_comparison(results_summary: list):
    """
    Bar chart comparant le F1-macro de chaque modele / domaine.
    """
    names  = [r["name"]  for r in results_summary]
    f1s    = [r["f1_macro"] for r in results_summary]
    colors = ["#42A5F5" if "Rule" in n else
              "#66BB6A" if "LR"   in n else
              "#FFA726" if "SVM"  in n else "#AB47BC"
              for n in names]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(names, f1s, color=colors)
    ax.set_ylabel("F1-macro")
    ax.set_title("Comparaison des modeles -- F1 macro")
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.4, label="Baseline 50%")
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "f1_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Comparaison F1 : {path}")


# ============================================================================
# PIPELINE PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    preprocessed, lexical, datasets = load_data()

    results_summary = []

    for domain, train_key, test_nolabels_key, test_gold_key in [
        ("Restaurants",
         "restaurants_train",
         "restaurants_test_nolabels",
         "restaurants_test_gold"),
        ("Laptops",
         "laptop_train",
         "laptop_test_nolabels",
         "laptop_test_gold"),
    ]:
        print(f"\n{'#'*60}")
        print(f"  DOMAINE : {domain}")
        print(f"{'#'*60}")

        df_train = datasets[train_key]["aspects"]
        df_test  = datasets[test_nolabels_key]["aspects"]
        df_gold  = datasets[test_gold_key]["aspects"]

        # Garder uniquement les labels valides pour l'entrainement
        df_train_labeled = df_train[df_train["polarity"].isin(VALID_LABELS)].copy()

        # ------------------------------------------------------------------
        # Approche 1 : Regles
        # ------------------------------------------------------------------
        print(f"\n-- Approche 1 : Regles (fenetre={WINDOW_SIZE}) --")
        pred_rules = predict_rule_based(
            df_test,
            preprocessed[test_nolabels_key],
            lexical[test_nolabels_key],
        )

        y_gold = df_gold["polarity"].values
        y_rule = pred_rules.values

        # Aligner par sentence_id + term
        gold_lookup = (df_gold.set_index(["sentence_id", "term"])["polarity"].to_dict())
        test_terms  = list(zip(df_test["sentence_id"], df_test["term"]))
        y_gold_aligned = [gold_lookup.get((sid, t), "neutral") for sid, t in test_terms]
        y_gold_aligned = [l if l in VALID_LABELS else "neutral" for l in y_gold_aligned]

        report_rules = evaluate(y_gold_aligned, list(y_rule),
                                f"Regles -- {domain}")
        plot_confusion_matrix(y_gold_aligned, list(y_rule),
                              f"Regles -- {domain}",
                              f"cm_rules_{domain.lower()}.png")

        results_summary.append({
            "name":     f"Regles\n{domain}",
            "f1_macro": report_rules["macro avg"]["f1-score"],
        })

        # ------------------------------------------------------------------
        # Approche 2 : Machine Learning
        # ------------------------------------------------------------------
        print(f"\n-- Approche 2 : Machine Learning --")

        X_train = extract_features(
            df_train_labeled,
            preprocessed[train_key],
            lexical[train_key],
        )
        y_train = df_train_labeled["polarity"].values

        X_test = extract_features(
            df_test,
            preprocessed[test_nolabels_key],
            lexical[test_nolabels_key],
        )

        for clf_name, clf in [
            ("LR",  LogisticRegression(max_iter=1000, random_state=42,
                                       class_weight="balanced")),
            ("SVM", LinearSVC(max_iter=2000, random_state=42,
                              class_weight="balanced")),
            ("NB",  GaussianNB()),
        ]:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            report = evaluate(y_pred_aligned := list(y_pred),
                              y_gold_aligned,
                              f"{clf_name} -- {domain}")
            # note: swap args => true first
            report = evaluate(y_gold_aligned, y_pred_aligned,
                              f"{clf_name} -- {domain}")

            plot_confusion_matrix(y_gold_aligned, y_pred_aligned,
                                  f"{clf_name} -- {domain}",
                                  f"cm_{clf_name.lower()}_{domain.lower()}.png")

            results_summary.append({
                "name":     f"{clf_name}\n{domain}",
                "f1_macro": report["macro avg"]["f1-score"],
            })

    # ------------------------------------------------------------------
    # Comparaison globale
    # ------------------------------------------------------------------
    plot_f1_comparison(results_summary)

    print("\n=== RESUME F1-MACRO ===")
    for r in results_summary:
        name = r["name"].replace("\n", " - ")
        print(f"  {name:30s} : {r['f1_macro']:.3f}")

    print("\n[Etape 5 terminee] Graphiques dans le dossier plots/")
