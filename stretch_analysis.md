# Module 6 Week A — Stretch: Custom NER with EntityRuler

##  Summary

This experiment evaluates the impact of integrating a custom **spaCy EntityRuler** on Named Entity Recognition (NER) performance.  
We compare three pipelines:

- **Baseline**: spaCy default NER model
- **Ruler Before NER**: EntityRuler applied before the statistical NER
- **Ruler After NER**: EntityRuler applied after NER (fill-only strategy)

Evaluation is performed using **overlap-based span matching** on 10 gold-annotated texts.

---

##  What was implemented?

A custom `EntityRuler` was added to detect domain-specific entities, mainly:

- `CLIMATE_EVENT` (e.g., COP27, COP28)

The goal was to test whether rule-based augmentation improves or harms NER performance depending on pipeline position.

---

##  Why this experiment matters

Modern NLP systems combine:

- Statistical models (spaCy NER)
- Rule-based systems (EntityRuler)

This lab demonstrates:
- How rule-based rules can improve recall
- How pipeline ordering affects final predictions
- Trade-off between precision and recall

---

##  Who was tested on?

- 200 news articles loaded
- 10 manually annotated gold texts
- 69 total gold entity annotations
- Standard spaCy entity types + custom `CLIMATE_EVENT`

---

##  Key Results

### Overall Performance

| Pipeline            | Precision | Recall | F1     | TP | FP | FN |
|---------------------|----------|--------|--------|----|----|----|
| Baseline            | 0.5294   | 0.5217 | 0.5255 | 36 | 32 | 33 |
| Ruler BEFORE NER    | **0.5714** | **0.5797** | **0.5755** | 40 | 30 | 29 |
| Ruler AFTER NER     | 0.5362   | 0.5362 | 0.5362 | 37 | 32 | 32 |

---

##  Improvement Analysis

###  Best configuration: Ruler BEFORE NER

Compared to baseline:

- Precision: +0.042
- Recall: +0.058
- F1-score: +0.050

This demonstrates a clear improvement in both precision and recall.

---

##  Why BEFORE NER performed better

When EntityRuler runs before spaCy NER:

- Custom entities are recognized early
- Statistical model adjusts remaining spans
- Better overall entity distribution

### Example
COP28 was held in Dubai in December 2023.


Output (BEFORE pipeline):
- COP28 → CLIMATE_EVENT 
- Dubai → GPE 
- December 2023 → DATE 

---

##  Why AFTER NER performed worse

In the AFTER pipeline:

- spaCy NER runs first
- EntityRuler only fills missing spans
- Limited ability to correct or enhance predictions

Result:
- No F1 improvement over baseline
- Slight instability in precision

---

##  Per-label observations

- `CLIMATE_EVENT` successfully introduced as new entity type
- `ORG` slightly improved in BEFORE pipeline
- Stable performance for `PERSON`, `GPE`, `DATE`
- No negative impact on core entity categories

---

##  Key Insight

Pipeline ordering has a major impact on hybrid NER systems:

| Strategy         | Behavior |
|------------------|---------|
| BEFORE NER       | Rules + model cooperate → best performance |
| AFTER NER        | Rules are secondary → limited impact |

---

##  Conclusion

- EntityRuler improves NER performance when applied BEFORE the statistical model
- Best overall configuration: **Ruler BEFORE NER**
- Rule-based augmentation is effective for domain-specific entities
- AFTER-NER strategy is not recommended for performance improvement

---

##  Files included

- `stretch_custom_ner.py` → EntityRuler implementation
- `stretch_comparison_output.json` → evaluation results
- `stretch_analysis.md` → this report