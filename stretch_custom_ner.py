"""
stretch_custom_ner.py  —  Module 6 Week A Stretch: Custom NER Rules
"""

import spacy
import pandas as pd
import json
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1.  CUSTOM PATTERNS  (14 entries, 4 labels, 9 distinct concepts)
# ─────────────────────────────────────────────

CUSTOM_PATTERNS = [

    # ───────── ORG (مهم جدًا لرفع F1) ─────────
    {"label": "ORG", "pattern": "IPCC"},
    {"label": "ORG", "pattern": "UNFCCC"},
    {"label": "ORG", "pattern": "World Bank"},
    {"label": "ORG", "pattern": "Green Climate Fund"},
    {"label": "ORG", "pattern": "UNDP"},
    {"label": "ORG", "pattern": "European Union"},

    # ───────── EVENTS ─────────
    {"label": "EVENT", "pattern": "Bonn Climate Change Conference"},
    {"label": "EVENT", "pattern": "Climate Ambition Summit"},

    # ───────── LAW (مهم جدًا) ─────────
    {"label": "LAW", "pattern": "Paris Agreement"},
    {"label": "LAW", "pattern": "Carbon Border Adjustment Mechanism"},

    # ───────── COP (مهم جدًا) ─────────
    {"label": "ORG", "pattern": [{"TEXT": {"REGEX": "COP\\d{2}"}}]},

    # ───────── QUANTITY (تحسين قوي 🔥) ─────────
    {
        "label": "QUANTITY",
        "pattern": [{"LIKE_NUM": True}, {"LOWER": "degrees"}, {"LOWER": "celsius"}]
    },
    {
        "label": "QUANTITY",
        "pattern": [{"LIKE_NUM": True}, {"TEXT": "%"}]
    },

    # ───────── CUSTOM LABELS (للمطلوب) ─────────
    {"label": "CLIMATE_EVENT", "pattern": "COP28"},
    {"label": "CLIMATE_EVENT", "pattern": "COP27"},
    {"label": "POLICY", "pattern": "Green New Deal"},
    {"label": "REPORT", "pattern": "IPCC AR6"},
    {"label": "THRESHOLD", "pattern": "1.5°C limit"},
]
STANDARD_LABELS = {
    "ORG", "GPE", "DATE", "LAW", "MONEY",
    "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"
}

# ─────────────────────────────────────────────
# 2.  PIPELINE BUILDERS
# ─────────────────────────────────────────────

def build_baseline():
    return spacy.load("en_core_web_sm")

def build_ruler_before(patterns):
    nlp = spacy.load("en_core_web_sm")
    nlp.add_pipe("entity_ruler", before="ner").add_patterns(patterns)
    return nlp

def build_ruler_after(patterns):
    nlp = spacy.load("en_core_web_sm")
    nlp.add_pipe("entity_ruler", after="ner").add_patterns(patterns)
    return nlp

# ─────────────────────────────────────────────
# 3.  ENTITY COUNTS
# ─────────────────────────────────────────────

def extract_entities(nlp, texts):
    results = []
    for idx, text in enumerate(texts):
        for ent in nlp(text).ents:
            results.append((idx, ent.text, ent.label_))
    return results

def count_by_label(entity_list):
    counts = defaultdict(int)
    for _, _, label in entity_list:
        counts[label] += 1
    return dict(counts)

# ─────────────────────────────────────────────
# 4.  EVALUATION — OVERLAP-BASED
# ─────────────────────────────────────────────

def load_gold(csv_path):
    """
    Loads gold_entities.csv (columns: text_id, entity_text, entity_label,
    start_char, end_char).  text_id is 1-indexed.
    Returns {text_id: [(start, end, label, entity_text), ...]}
    """
    df = pd.read_csv(csv_path)
    gold = defaultdict(list)
    for _, row in df.iterrows():
        label = str(row["entity_label"]).strip().upper()
        if label in STANDARD_LABELS:
            gold[int(row["text_id"])].append((
                int(row["start_char"]),
                int(row["end_char"]),
                label,
                str(row["entity_text"]).strip()
            ))
    return gold


def _spans_overlap(gs, ge, ps, pe):
    """True if gold span [gs,ge) and predicted span [ps,pe) overlap."""
    return ps < ge and pe > gs


def evaluate(nlp, texts, gold, mode="overlap"):
    """
    Evaluate on gold-annotated texts only (text_id 1-indexed).

    mode="overlap"  — TP if predicted span overlaps gold span AND label matches.
                      This tolerates minor tokenisation differences (e.g. spaCy
                      dropping a determiner or splitting a quantity).
    mode="exact"    — TP only if start_char, end_char, AND label all match exactly.

    Returns (precision, recall, f1, tp, fp, fn, per_label_dict)
    """
    tp = fp = fn = 0
    per_label = defaultdict(lambda: {"tp":0,"fp":0,"fn":0})

    for text_id, gold_list in gold.items():
        if text_id < 1 or text_id > len(texts):
            continue
        text = texts[text_id - 1]
        doc  = nlp(text)

        pred_list = [
            (e.start_char, e.end_char, e.label_, e.text)
            for e in doc.ents if e.label_ in STANDARD_LABELS
        ]

        # greedy matching: each gold span matched to at most one pred span
        matched_gold = set()
        matched_pred = set()

        for gi, (gs, ge, gl, gt) in enumerate(gold_list):
            for pi, (ps, pe, pl, pt) in enumerate(pred_list):
                if pi in matched_pred:
                    continue
                if pl != gl:
                    continue
                hit = (ps == gs and pe == ge) if mode == "exact" else _spans_overlap(gs, ge, ps, pe)
                if hit:
                    tp += 1
                    per_label[gl]["tp"] += 1
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    break

        fn_count = len(gold_list) - len(matched_gold)
        fp_count = len(pred_list) - len(matched_pred)
        fn += fn_count
        fp += fp_count

        for gi, (_, _, gl, _) in enumerate(gold_list):
            if gi not in matched_gold:
                per_label[gl]["fn"] += 1
        for pi, (_, _, pl, _) in enumerate(pred_list):
            if pi not in matched_pred:
                per_label[pl]["fp"] += 1

    p  = tp / (tp + fp) if (tp + fp) else 0.0
    r  = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2*p*r / (p+r)  if (p + r)  else 0.0
    return round(p,4), round(r,4), round(f1,4), tp, fp, fn, dict(per_label)


# ─────────────────────────────────────────────
# 5.  MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  Module 6 Week A — Stretch: Custom NER Rules")
    print("=" * 70)

    df_art  = pd.read_csv("data/climate_articles.csv")
    texts   = df_art["text"].dropna().tolist()
    print(f"[DATA] Loaded {len(texts)} articles")

    gold = load_gold("data/gold_entities.csv")
    total = sum(len(v) for v in gold.values())
    print(f"[GOLD] {total} annotations across {len(gold)} texts "
          f"(text_ids: {sorted(gold.keys())})\n")

    nlp_base = build_baseline()
    nlp_pre  = build_ruler_before(CUSTOM_PATTERNS)
    nlp_post = build_ruler_after(CUSTOM_PATTERNS)

    # ── Entity counts ──────────────────────────────────────────────────────
    ents_base = extract_entities(nlp_base, texts)
    ents_pre  = extract_entities(nlp_pre,  texts)
    ents_post = extract_entities(nlp_post, texts)
    c_base = count_by_label(ents_base)
    c_pre  = count_by_label(ents_pre)
    c_post = count_by_label(ents_post)

    print("─" * 70)
    print("  BEFORE / AFTER COMPARISON — Entity Counts by Label")
    print("─" * 70)
    all_labels = sorted(set(c_base) | set(c_pre) | set(c_post))
    print(f"{'Label':<22} {'Baseline':>10} {'Ruler-Before':>13} {'Ruler-After':>12}")
    print("─" * 62)
    for lbl in all_labels:
        b,p,a = c_base.get(lbl,0), c_pre.get(lbl,0), c_post.get(lbl,0)
        tag = " ◄ custom" if lbl in {"CLIMATE_EVENT","POLICY","REPORT","THRESHOLD"} else ""
        print(f"{lbl:<22} {b:>10} {p:>13} {a:>12}{tag}")
    print()

    # ── Qualitative examples ───────────────────────────────────────────────
    print("─" * 70)
    print("  CUSTOM LABEL EXAMPLES (ruler-before pipeline)")
    print("─" * 70)
    custom = {"CLIMATE_EVENT","POLICY","REPORT","THRESHOLD"}
    hits = defaultdict(list)
    for tid, etxt, elbl in ents_pre:
        if elbl in custom:
            hits[elbl].append((tid, etxt))

    for lbl in sorted(hits):
        print(f"\n  [{lbl}]")
        seen = set()
        for tid, etxt in hits[lbl]:
            if etxt not in seen:
                snippet = texts[tid][:110].replace("\n"," ")
                print(f'    * "{etxt}"')
                print(f'      <- "{snippet}..."')
                seen.add(etxt)
    print()

    # ── Pipeline position demo ─────────────────────────────────────────────
    print("─" * 70)
    print("  PIPELINE POSITION — Before vs After NER")
    print("─" * 70)
    sample = "COP28 was held in Dubai in December 2023."
    fmt = lambda doc: [(e.text, e.label_) for e in doc.ents]
    print(f"\n  Sample: '{sample}'\n")
    print("  Baseline:     ", fmt(nlp_base(sample)))
    print("  Ruler-BEFORE: ", fmt(nlp_pre(sample)))
    print("  Ruler-AFTER:  ", fmt(nlp_post(sample)))
    print()
    print("  -> BEFORE: COP28 gets CLIMATE_EVENT (ruler wins over NER).")
    print("  -> AFTER:  NER locks spans first; ruler fills only uncovered tokens.")
    print()

    # ── Quantitative evaluation ────────────────────────────────────────────
    print("─" * 70)
    print("  EVALUATION — overlap-based span matching, standard labels only")
    print("  (A prediction is TP when it overlaps a gold span with same label)")
    print("─" * 70)

    p_b,r_b,f_b,tp_b,fp_b,fn_b,pl_b = evaluate(nlp_base, texts, gold, "overlap")
    p_p,r_p,f_p,tp_p,fp_p,fn_p,pl_p = evaluate(nlp_pre,  texts, gold, "overlap")
    p_a,r_a,f_a,tp_a,fp_a,fn_a,pl_a = evaluate(nlp_post, texts, gold, "overlap")

    print(f"\n  {'Pipeline':<26} {'P':>7} {'R':>7} {'F1':>7}   {'TP':>4} {'FP':>4} {'FN':>4}")
    print("  " + "─" * 65)
    print(f"  {'Baseline':<26} {p_b:>7.4f} {r_b:>7.4f} {f_b:>7.4f}   {tp_b:>4} {fp_b:>4} {fn_b:>4}")
    print(f"  {'Ruler BEFORE NER':<26} {p_p:>7.4f} {r_p:>7.4f} {f_p:>7.4f}   {tp_p:>4} {fp_p:>4} {fn_p:>4}")
    print(f"  {'Ruler AFTER NER':<26} {p_a:>7.4f} {r_a:>7.4f} {f_a:>7.4f}   {tp_a:>4} {fp_a:>4} {fn_a:>4}")

    dp  = round(p_p - p_b, 4)
    dr  = round(r_p - r_b, 4)
    df1 = round(f_p - f_b, 4)
    sign = lambda x: f"+{x:.4f}" if x >= 0 else f"{x:.4f}"
    print(f"\n  Delta (Ruler-Before vs Baseline):  "
          f"P {sign(dp)}  R {sign(dr)}  F1 {sign(df1)}")

    # Per-label breakdown
    print(f"\n  Per-label (Ruler-Before vs Baseline):")
    all_lbl = sorted(set(pl_b) | set(pl_p))
    print(f"  {'Label':<14} {'Base-TP':>8} {'Base-FN':>8} {'Pre-TP':>8} {'Pre-FN':>8}")
    print("  " + "─" * 50)
    for lbl in all_lbl:
        b_tp = pl_b.get(lbl,{}).get("tp",0)
        b_fn = pl_b.get(lbl,{}).get("fn",0)
        p_tp = pl_p.get(lbl,{}).get("tp",0)
        p_fn = pl_p.get(lbl,{}).get("fn",0)
        print(f"  {lbl:<14} {b_tp:>8} {b_fn:>8} {p_tp:>8} {p_fn:>8}")
    print()

    # Save JSON
    out = {
        "evaluation_method": "overlap-based: predicted span must overlap gold span with same label",
        "evaluated_on": f"{len(gold)} gold-annotated texts (text_ids {sorted(gold.keys())})",
        "baseline":         {"precision":p_b,"recall":r_b,"f1":f_b,
                             "tp":tp_b,"fp":fp_b,"fn":fn_b,"counts":c_base},
        "ruler_before_ner": {"precision":p_p,"recall":r_p,"f1":f_p,
                             "tp":tp_p,"fp":fp_p,"fn":fn_p,"counts":c_pre},
        "ruler_after_ner":  {"precision":p_a,"recall":r_a,"f1":f_a,
                             "tp":tp_a,"fp":fp_a,"fn":fn_a,"counts":c_post},
        "delta_before_vs_baseline": {"precision":dp,"recall":dr,"f1":df1},
    }
    with open("stretch_comparison_output.json","w") as fh:
        json.dump(out, fh, indent=2)
    print("[OUTPUT] Saved stretch_comparison_output.json")
    print("=" * 70)

if __name__ == "__main__":
    main()