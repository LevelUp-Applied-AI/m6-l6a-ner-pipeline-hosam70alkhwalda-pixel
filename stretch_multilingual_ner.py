"""
Stretch 6A-S2: Multilingual NER Comparison
Compares spaCy xx_ent_wiki_sm and Hugging Face xlm-roberta-base-wikiann-ner
on English and Arabic climate articles.

Label mapping strategy: Option B — map multilingual labels to English schema.
  PER  -> PERSON
  LOC  -> GPE
  ORG  -> ORG
  MISC -> MISC (kept as-is)
"""

import csv
import re
import os
from collections import defaultdict

# ── 1. Install / import spaCy ──────────────────────────────────────────────
try:
    import spacy
except ImportError:
    os.system("pip install spacy -q")
    import spacy

# Download multilingual spaCy model if not present
try:
    nlp_spacy = spacy.load("xx_ent_wiki_sm")
except OSError:
    os.system("python -m spacy download xx_ent_wiki_sm")
    nlp_spacy = spacy.load("xx_ent_wiki_sm")

# ── 2. Install / import Hugging Face pipeline ──────────────────────────────
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
except ImportError:
    os.system("pip install transformers torch -q")
    from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

HF_MODEL = "Davlan/xlm-roberta-base-wikiann-ner"

print(f"Loading HF model: {HF_MODEL} ...")
hf_ner = pipeline(
    "ner",
    model=HF_MODEL,
    aggregation_strategy="simple",   # merge sub-word tokens
    device=-1                        # CPU; set 0 for GPU
)
print("HF model loaded.\n")

# ── 3. Label mapping (Option B) ────────────────────────────────────────────
LABEL_MAP = {
    "PER":  "PERSON",
    "LOC":  "GPE",
    "ORG":  "ORG",
    "MISC": "MISC",
    # HF model sometimes emits B-/I- prefixed labels; strip prefix:
}

def normalise_label(raw_label: str) -> str:
    """Strip BIO prefix then apply schema mapping."""
    label = re.sub(r"^[BIS]-", "", raw_label).upper()
    return LABEL_MAP.get(label, label)

# ── 4. Language detection (simple heuristic) ──────────────────────────────
def is_arabic(text: str) -> bool:
    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    return arabic_chars / max(len(text), 1) > 0.25

# ── 5. Load climate articles ──────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "climate_articles.csv")

english_texts = []
arabic_texts  = []

with open(DATA_PATH, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Try common column names
        text = row.get("text") or row.get("content") or row.get("article") or ""
        text = text.strip()
        if not text:
            continue
        if is_arabic(text):
            arabic_texts.append(text)
        else:
            english_texts.append(text)

# Cap at 20 each (take first 20 for reproducibility)
english_sample = english_texts[:20]
arabic_sample  = arabic_texts[:20]

print(f"English texts loaded : {len(english_sample)}")
print(f"Arabic texts loaded  : {len(arabic_sample)}\n")

assert len(english_sample) >= 20, "Need at least 20 English texts in the dataset."
assert len(arabic_sample)  >= 20, "Need at least 20 Arabic texts in the dataset."

# ── 6. Helpers ────────────────────────────────────────────────────────────
def word_count(text: str) -> int:
    return len(text.split())

def entity_density(entity_count: int, text: str) -> float:
    wc = word_count(text)
    if wc == 0:
        return 0.0
    return round(entity_count / wc * 100, 2)


# ── 7. Run spaCy NER ──────────────────────────────────────────────────────
def run_spacy(texts):
    results = []
    for text in texts:
        doc = nlp_spacy(text)
        entities = [(ent.text, normalise_label(ent.label_)) for ent in doc.ents]
        results.append(entities)
    return results


# ── 8. Run HF NER ─────────────────────────────────────────────────────────
def run_hf(texts):
    results = []
    for text in texts:
        # Truncate very long texts to avoid OOM
        truncated = text[:2000]
        preds = hf_ner(truncated)
        entities = [(e["word"], normalise_label(e["entity_group"])) for e in preds]
        results.append(entities)
    return results


# ── 9. Aggregate stats ────────────────────────────────────────────────────
def aggregate(texts, entity_lists, model_name, lang):
    total_entities   = 0
    type_counts      = defaultdict(int)
    no_entity_texts  = 0
    density_sum      = 0.0
    examples         = defaultdict(list)   # label -> [entity_text, ...]

    for text, ents in zip(texts, entity_lists):
        if not ents:
            no_entity_texts += 1
        n = len(ents)
        total_entities += n
        density_sum    += entity_density(n, text)
        for ent_text, label in ents:
            type_counts[label] += 1
            if len(examples[label]) < 3:
                examples[label].append(ent_text)

    avg_density = round(density_sum / len(texts), 2) if texts else 0.0

    return {
        "model":            model_name,
        "language":         lang,
        "texts_processed":  len(texts),
        "total_entities":   total_entities,
        "no_entity_rate":   f"{no_entity_texts}/{len(texts)}",
        "avg_density":      avg_density,
        "type_counts":      dict(type_counts),
        "examples":         {k: v[:3] for k, v in examples.items()},
    }


# ── 10. Run everything ────────────────────────────────────────────────────
print("Running spaCy on English ...")
sp_en = run_spacy(english_sample)

print("Running spaCy on Arabic ...")
sp_ar = run_spacy(arabic_sample)

print("Running HF on English ...")
hf_en = run_hf(english_sample)

print("Running HF on Arabic ...")
hf_ar = run_hf(arabic_sample)

stats = [
    aggregate(english_sample, sp_en, "spaCy xx_ent_wiki_sm", "English"),
    aggregate(arabic_sample,  sp_ar, "spaCy xx_ent_wiki_sm", "Arabic"),
    aggregate(english_sample, hf_en, "HF xlm-roberta-wikiann", "English"),
    aggregate(arabic_sample,  hf_ar, "HF xlm-roberta-wikiann", "Arabic"),
]

# ── 11. Print comparison table ────────────────────────────────────────────
ALL_TYPES = ["PERSON", "GPE", "ORG", "MISC", "DATE", "LOC"]

DIVIDER = "=" * 110

def fmt_examples(examples_dict):
    lines = []
    for label, exs in examples_dict.items():
        lines.append(f"    {label}: {' | '.join(exs[:3])}")
    return "\n".join(lines) if lines else "    (none)"

print("\n" + DIVIDER)
print("MULTILINGUAL NER COMPARISON TABLE")
print("Label mapping: Option B  (PER→PERSON, LOC→GPE, ORG→ORG, MISC→MISC)")
print(DIVIDER)

header = f"{'Model':<30} {'Lang':<8} {'Texts':>6} {'Total':>7} {'No-ent':>8} {'Density':>9}"
for t in ALL_TYPES:
    header += f" {t:>7}"
print(header)
print("-" * 110)

for s in stats:
    row = (
        f"{s['model']:<30} {s['language']:<8} {s['texts_processed']:>6} "
        f"{s['total_entities']:>7} {s['no_entity_rate']:>8} {s['avg_density']:>9}"
    )
    for t in ALL_TYPES:
        row += f" {s['type_counts'].get(t, 0):>7}"
    print(row)

print("-" * 110)
print("* Density = entities per 100 words (averaged across texts)")
print()

# ── 12. Print example entities ────────────────────────────────────────────
print(DIVIDER)
print("SAMPLE ENTITIES (up to 3 per entity type, per model × language)")
print(DIVIDER)
for s in stats:
    print(f"\n{s['model']} | {s['language']}")
    print(fmt_examples(s["examples"]))

print("\n" + DIVIDER)
print("Script complete. See stretch_analysis.md for written analysis.")
print(DIVIDER)

# ── 13. Save machine-readable results ────────────────────────────────────
import json
with open("ner_results.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
print("Results saved to ner_results.json")