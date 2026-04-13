"""
Etape 3 -- Pre-traitement des phrases
  - Tokenisation
  - PoS tagging
  - NER (Named Entity Recognition)
  - Suppression des stop words
  - Detection de la negation

Utilise spaCy (en_core_web_sm) pour tokenisation / PoS / NER
Utilise NLTK pour la liste des stop words

Les resultats sont stockes dans un dict processed_data[sentence_id]
et sauvegardes dans preprocessed.pkl pour les etapes suivantes.
"""

import pickle
import os
import spacy
from nltk.corpus import stopwords
from parser import load_all_datasets

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "preprocessed.pkl")

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "hardly", "barely", "scarcely",
    "without", "nobody", "nothing", "nowhere", "neither", "n't", "cannot",
    "cant", "dont", "doesnt", "didnt", "wont", "wouldnt", "shouldnt",
    "couldnt", "isnt", "arent", "wasnt", "werent", "hasnt", "havent", "hadnt"
}

# ---------------------------------------------------------------------------
# Chargement du modele spaCy
# ---------------------------------------------------------------------------
print("Chargement du modele spaCy...")
nlp = spacy.load("en_core_web_sm")
STOP_WORDS = set(stopwords.words("english"))


# ---------------------------------------------------------------------------
# Fonctions de pre-traitement
# ---------------------------------------------------------------------------

def detect_negation_window(tokens: list, window: int = 3) -> list:
    """
    Marque chaque token comme etant sous negation ou non.
    Un token est sous negation si un mot negatif apparait
    dans les 'window' tokens qui le precedent.

    Retourne la liste des tokens enrichis avec le champ 'negated'.
    """
    negated_flags = [False] * len(tokens)
    for i, tok in enumerate(tokens):
        if tok["lower"] in NEGATION_WORDS or tok["dep"] == "neg":
            for j in range(i + 1, min(i + 1 + window, len(tokens))):
                negated_flags[j] = True
    for i, tok in enumerate(tokens):
        tok["negated"] = negated_flags[i]
    return tokens


def preprocess_sentence(text: str) -> dict:
    """
    Applique la pipeline spaCy sur une phrase et retourne un dict contenant :
      - tokens      : liste de dicts par token
      - entities    : liste de dicts par entite nommee
      - noun_chunks : liste de groupes nominaux
    """
    doc = nlp(text)

    tokens = []
    for tok in doc:
        tokens.append({
            "text":       tok.text,
            "lower":      tok.lower_,
            "lemma":      tok.lemma_,
            "pos":        tok.pos_,   # universel  (NOUN, ADJ, VERB...)
            "tag":        tok.tag_,   # Penn Treebank (NN, JJ, VBD...)
            "dep":        tok.dep_,   # relation syntaxique (neg, nsubj...)
            "is_stop":    tok.is_stop or tok.lower_ in STOP_WORDS,
            "is_punct":   tok.is_punct,
            "is_space":   tok.is_space,
            "idx":        tok.idx,    # offset caractere dans la phrase
        })

    # Detection de la negation
    tokens = detect_negation_window(tokens)

    entities = [
        {
            "text":       ent.text,
            "label":      ent.label_,   # PERSON, ORG, GPE, PRODUCT...
            "start_char": ent.start_char,
            "end_char":   ent.end_char,
        }
        for ent in doc.ents
    ]

    noun_chunks = [
        {
            "text":       chunk.text,
            "root":       chunk.root.text,
            "root_pos":   chunk.root.pos_,
        }
        for chunk in doc.noun_chunks
    ]

    return {
        "tokens":       tokens,
        "entities":     entities,
        "noun_chunks":  noun_chunks,
    }


def preprocess_dataset(df_sentences) -> dict:
    """
    Applique preprocess_sentence sur toutes les phrases d'un DataFrame.
    Retourne un dict { sentence_id -> resultat de preprocess_sentence }.
    """
    results = {}
    texts  = df_sentences["text"].tolist()
    ids    = df_sentences["sentence_id"].tolist()

    # Traitement par lots avec spaCy (plus rapide)
    for doc, sid in zip(nlp.pipe(texts, batch_size=64), ids):
        tokens = []
        for tok in doc:
            tokens.append({
                "text":     tok.text,
                "lower":    tok.lower_,
                "lemma":    tok.lemma_,
                "pos":      tok.pos_,
                "tag":      tok.tag_,
                "dep":      tok.dep_,
                "is_stop":  tok.is_stop or tok.lower_ in STOP_WORDS,
                "is_punct": tok.is_punct,
                "is_space": tok.is_space,
                "idx":      tok.idx,
            })
        tokens = detect_negation_window(tokens)

        entities = [
            {
                "text":       ent.text,
                "label":      ent.label_,
                "start_char": ent.start_char,
                "end_char":   ent.end_char,
            }
            for ent in doc.ents
        ]

        noun_chunks = [
            {
                "text":     chunk.text,
                "root":     chunk.root.text,
                "root_pos": chunk.root.pos_,
            }
            for chunk in doc.noun_chunks
        ]

        results[sid] = {
            "tokens":      tokens,
            "entities":    entities,
            "noun_chunks": noun_chunks,
        }

    return results


def get_content_tokens(processed: dict) -> list:
    """
    Retourne uniquement les tokens utiles (sans stop words, ponctuation, espaces).
    """
    return [
        tok for tok in processed["tokens"]
        if not tok["is_stop"] and not tok["is_punct"] and not tok["is_space"]
    ]


# ---------------------------------------------------------------------------
# Execution principale
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    datasets = load_all_datasets()

    all_preprocessed = {}

    for name, data in datasets.items():
        print(f"\nPre-traitement : {name} ({len(data['sentences'])} phrases)...")
        preprocessed = preprocess_dataset(data["sentences"])
        all_preprocessed[name] = preprocessed
        print(f"  OK -- {len(preprocessed)} phrases traitees")

    # Sauvegarde pour les etapes suivantes
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(all_preprocessed, f)
    print(f"\nResultats sauvegardes dans : {OUTPUT_FILE}")

    # ---------------------------------------------------------------------------
    # Affichage d'exemples
    # ---------------------------------------------------------------------------
    print("\n--- Exemple : tokens d'une phrase (Restaurants Train) ---")
    first_id = list(all_preprocessed["restaurants_train"].keys())[0]
    processed = all_preprocessed["restaurants_train"][first_id]

    # Retrouver le texte original
    text = datasets["restaurants_train"]["sentences"].set_index("sentence_id").loc[first_id, "text"]
    print(f"Phrase : {text}")
    print(f"\n{'Token':<20} {'Lemma':<20} {'PoS':<8} {'Tag':<8} {'Dep':<10} {'Stop':<6} {'Neg':<5}")
    print("-" * 80)
    for tok in processed["tokens"]:
        if not tok["is_space"]:
            print(f"{tok['text']:<20} {tok['lemma']:<20} {tok['pos']:<8} "
                  f"{tok['tag']:<8} {tok['dep']:<10} "
                  f"{str(tok['is_stop']):<6} {str(tok['negated']):<5}")

    print("\n--- Entites nommees ---")
    for ent in processed["entities"]:
        print(f"  [{ent['label']:10}] {ent['text']}")

    print("\n--- Tokens de contenu (sans stop words) ---")
    content = get_content_tokens(processed)
    print([t["text"] for t in content])

    print("\n--- Exemple de negation ---")
    neg_text = "The food was not good and the service was terrible."
    neg_result = preprocess_sentence(neg_text)
    print(f"Phrase : {neg_text}")
    for tok in neg_result["tokens"]:
        if not tok["is_punct"] and not tok["is_space"]:
            print(f"  {tok['text']:<15} negated={tok['negated']}")

    print("\n[Etape 3 terminee]")
