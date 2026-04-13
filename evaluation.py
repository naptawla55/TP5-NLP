"""
Etape 7 -- Evaluation complete et rapport final

Compare toutes les approches sur les deux domaines :
  - Regles (fenetre contextuelle)
  - Logistic Regression
  - SVM (LinearSVC)
  - Naive Bayes

Metriques : precision, rappel, F1 par classe + macro avg
Sorties :
  - Console : tableaux de resultats
  - plots/eval_heatmap.png     : heatmap F1 par classe x modele
  - plots/eval_radar.png       : radar chart des metriques macro
  - plots/eval_bars.png        : precision/rappel/F1 cote a cote
  - evaluation_report.txt      : rapport textuel complet
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import precision_recall_fscore_support, classification_report

from parser import load_all_datasets
from aspect_polarity import (
    extract_features,
    predict_rule_based,
    VALID_LABELS,
    WINDOW_SIZE,
)

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
PREPROC_PKL = os.path.join(os.path.dirname(__file__), "preprocessed.pkl")
LEXICAL_PKL = os.path.join(os.path.dirname(__file__), "lexical_scores.pkl")
PLOTS_DIR   = os.path.join(os.path.dirname(__file__), "plots")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "evaluation_report.txt")
os.makedirs(PLOTS_DIR, exist_ok=True)

LABELS = ["positive", "negative", "neutral"]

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
# Helpers
# ---------------------------------------------------------------------------

def align_gold(df_test: pd.DataFrame, df_gold: pd.DataFrame):
    """Aligne test et gold sur (sentence_id, term), retourne (y_true, index)."""
    gold_map = (
        df_gold.set_index(["sentence_id", "term"])["polarity"]
        .apply(lambda p: p if p in VALID_LABELS else None)
        .dropna()
        .to_dict()
    )
    y_true, idx = [], []
    for i, row in df_test.iterrows():
        key = (row["sentence_id"], row["term"])
        if key in gold_map:
            y_true.append(gold_map[key])
            idx.append(i)
    return y_true, idx


def metrics_dict(y_true, y_pred) -> dict:
    """Retourne un dict de metriques par classe + macro."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    result = {}
    for i, lbl in enumerate(LABELS):
        result[lbl] = {"precision": p[i], "recall": r[i], "f1": f[i], "support": s[i]}
    pm, rm, fm, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    result["macro"] = {"precision": pm, "recall": rm, "f1": fm}
    return result


# ---------------------------------------------------------------------------
# Pipeline d'evaluation pour un domaine
# ---------------------------------------------------------------------------

def evaluate_domain(domain_label, train_key, nolabels_key, gold_key) -> dict:
    df_train  = datasets[train_key]["aspects"]
    df_train  = df_train[df_train["polarity"].isin(VALID_LABELS)].copy()
    df_test   = datasets[nolabels_key]["aspects"].copy()
    df_gold   = datasets[gold_key]["aspects"]

    y_true, valid_idx = align_gold(df_test, df_gold)
    df_test_aligned   = df_test.loc[valid_idx].copy()

    # Features ML une seule fois
    X_train = extract_features(df_train,        preprocessed[train_key],    lexical[train_key])
    X_test  = extract_features(df_test_aligned, preprocessed[nolabels_key], lexical[nolabels_key])
    y_train = df_train["polarity"].values

    domain_results = {}

    # --- Regles ---
    pred_rules = predict_rule_based(
        df_test_aligned,
        preprocessed[nolabels_key],
        lexical[nolabels_key],
    ).values.tolist()
    domain_results["Regles"] = metrics_dict(y_true, pred_rules)

    # --- Modeles ML ---
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42,
                                                   class_weight="balanced"),
        "SVM":                 LinearSVC(max_iter=2000, random_state=42,
                                         class_weight="balanced"),
        "Naive Bayes":         GaussianNB(),
    }
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test).tolist()
        domain_results[name] = metrics_dict(y_true, y_pred)

    return domain_results, y_true, df_test_aligned


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_heatmap(all_results: dict):
    """
    Heatmap : lignes = modeles x domaines, colonnes = classes + macro (F1).
    """
    rows, row_labels = [], []
    for domain, domain_res in all_results.items():
        for model, metrics in domain_res.items():
            row_labels.append(f"{model}\n({domain[:4]})")
            rows.append([metrics[lbl]["f1"] for lbl in LABELS + ["macro"]])

    mat = np.array(rows)
    col_labels = LABELS + ["MACRO"]

    fig, ax = plt.subplots(figsize=(8, len(rows) * 0.55 + 1.5))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontweight="bold")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)

    for i in range(len(rows)):
        for j in range(len(col_labels)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black")

    plt.colorbar(im, ax=ax, label="F1-score")
    ax.set_title("F1-score par modele, domaine et classe", pad=12)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "eval_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Heatmap : {path}")


def plot_bars(all_results: dict):
    """
    Graphique en barres groupees : precision / rappel / F1 macro par modele.
    Un sous-graphique par domaine.
    """
    domains = list(all_results.keys())
    n_domains = len(domains)
    fig, axes = plt.subplots(1, n_domains, figsize=(7 * n_domains, 5), sharey=True)
    if n_domains == 1:
        axes = [axes]

    colors = {"Precision": "#42A5F5", "Rappel": "#FFA726", "F1": "#66BB6A"}
    width  = 0.25

    for ax, domain in zip(axes, domains):
        models  = list(all_results[domain].keys())
        x       = np.arange(len(models))
        macro   = all_results[domain]

        prec = [macro[m]["macro"]["precision"] for m in models]
        rec  = [macro[m]["macro"]["recall"]    for m in models]
        f1s  = [macro[m]["macro"]["f1"]        for m in models]

        ax.bar(x - width, prec, width, label="Precision", color=colors["Precision"])
        ax.bar(x,         rec,  width, label="Rappel",    color=colors["Rappel"])
        ax.bar(x + width, f1s,  width, label="F1",        color=colors["F1"])

        ax.set_title(f"{domain} — metriques macro")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        for xi, (p, r, f) in enumerate(zip(prec, rec, f1s)):
            ax.text(xi - width, p + 0.01, f"{p:.2f}", ha="center", fontsize=7)
            ax.text(xi,         r + 0.01, f"{r:.2f}", ha="center", fontsize=7)
            ax.text(xi + width, f + 0.01, f"{f:.2f}", ha="center", fontsize=7)

    plt.suptitle("Precision / Rappel / F1 macro — comparaison des modeles", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "eval_bars.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Barres : {path}")


def plot_radar(all_results: dict):
    """
    Radar chart : F1 par classe (positive/negative/neutral) pour chaque modele.
    Un graphique par domaine.
    """
    domains = list(all_results.keys())
    fig, axes = plt.subplots(1, len(domains), figsize=(7 * len(domains), 6),
                              subplot_kw={"polar": True})
    if len(domains) == 1:
        axes = [axes]

    angle_labels = LABELS
    N = len(angle_labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    model_colors = {
        "Regles":              "#9E9E9E",
        "Logistic Regression": "#42A5F5",
        "SVM":                 "#66BB6A",
        "Naive Bayes":         "#FFA726",
    }

    for ax, domain in zip(axes, domains):
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(angle_labels, size=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], size=7)

        for model, metrics in all_results[domain].items():
            values = [metrics[lbl]["f1"] for lbl in LABELS]
            values += values[:1]
            color  = model_colors.get(model, "black")
            ax.plot(angles, values, linewidth=2, label=model, color=color)
            ax.fill(angles, values, alpha=0.08, color=color)

        ax.set_title(f"{domain}", pad=15, fontsize=12)

    handles = [mpatches.Patch(color=c, label=m)
               for m, c in model_colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.05), fontsize=9)

    plt.suptitle("F1 par classe — radar chart", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "eval_radar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Radar : {path}")


# ---------------------------------------------------------------------------
# Rapport textuel
# ---------------------------------------------------------------------------

def write_report(all_results: dict, report_path: str):
    lines = []
    lines.append("=" * 70)
    lines.append("  RAPPORT D'EVALUATION -- ABSA SemEval 2014")
    lines.append("=" * 70)

    for domain, domain_res in all_results.items():
        lines.append(f"\n{'#' * 70}")
        lines.append(f"  DOMAINE : {domain}")
        lines.append(f"{'#' * 70}")

        # Tableau recapitulatif
        header = f"{'Modele':<22} {'':>10}  " + "  ".join(
            f"{'P':>5} {'R':>5} {'F1':>5}" for _ in LABELS
        ) + f"  {'MacroF1':>7}"
        lines.append("\n" + header)
        lines.append("-" * len(header))

        sub_header = f"{'':22} {'':10}  " + "  ".join(
            f"{lbl:>17}" for lbl in LABELS
        )

        for model, metrics in domain_res.items():
            row = f"{model:<22} {'':10}  "
            for lbl in LABELS:
                p = metrics[lbl]["precision"]
                r = metrics[lbl]["recall"]
                f = metrics[lbl]["f1"]
                row += f"  {p:5.2f} {r:5.2f} {f:5.2f}"
            row += f"  {metrics['macro']['f1']:7.3f}"
            lines.append(row)

        # Meilleur modele
        best = max(domain_res.items(), key=lambda x: x[1]["macro"]["f1"])
        lines.append(f"\n  Meilleur modele : {best[0]}  "
                     f"(F1-macro = {best[1]['macro']['f1']:.3f})")

    lines.append("\n" + "=" * 70)
    lines.append("  CLASSEMENT GLOBAL (F1-macro moyen sur les deux domaines)")
    lines.append("=" * 70)

    domains = list(all_results.keys())
    model_names = list(all_results[domains[0]].keys())
    averages = {
        m: np.mean([all_results[d][m]["macro"]["f1"] for d in domains])
        for m in model_names
    }
    for rank, (model, avg) in enumerate(
        sorted(averages.items(), key=lambda x: -x[1]), start=1
    ):
        lines.append(f"  {rank}. {model:<25} F1-macro moyen = {avg:.3f}")

    text = "\n".join(lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    configs = [
        ("Restaurants", "restaurants_train",
         "restaurants_test_nolabels", "restaurants_test_gold"),
        ("Laptops",     "laptop_train",
         "laptop_test_nolabels",     "laptop_test_gold"),
    ]

    all_results = {}
    for domain, train_key, nolabels_key, gold_key in configs:
        print(f"\nEvaluation : {domain}...")
        domain_res, _, _ = evaluate_domain(
            domain, train_key, nolabels_key, gold_key
        )
        all_results[domain] = domain_res

    # --- Visualisations ---
    print("\nGeneration des graphiques...")
    plot_heatmap(all_results)
    plot_bars(all_results)
    plot_radar(all_results)

    # --- Rapport ---
    report = write_report(all_results, REPORT_PATH)
    print(f"\nRapport sauvegarde : {REPORT_PATH}")
    print("\n" + report)

    print("\n[Etape 7 terminee]")
