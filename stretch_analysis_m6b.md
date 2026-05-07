# Stretch 6B-S2 — Cross-Lingual Embedding Analysis

**Model:** `bert-base-multilingual-cased`  
**Corpus:** 10 English + 10 Arabic climate texts paired by category (`policy`, `science`, `impact`, `adaptation`)  
**Method:** Mean-pooled last hidden states → 10×10 cosine similarity matrix  
**Data source:** `data/climate_articles.csv`

---

## Part A — How Well Does the Multilingual Model Capture Cross-Lingual Similarity?

The results reveal a model that achieves meaningful but modest cross-lingual alignment. Same-topic English–Arabic pairs (the diagonal of the similarity matrix) average a cosine similarity of **0.666 ± 0.048**, while off-diagonal pairs — different topics across languages — average **0.600 ± 0.044**. This 6.6-point gap confirms that `bert-base-multilingual-cased` does encode some shared semantic structure across languages, but the separation is narrow compared to what a well-tuned bilingual model would produce.

The strongest same-topic pair is **policy_1** (IPCC Sixth Assessment Report in English vs. the Arabic summary of the same report), scoring **0.737**. This is expected: both texts reference the same institution (*IPCC / الهيئة الحكومية الدولية*), the same numerical threshold (*1.5°C*), and the same year (*2023*), giving the model strong lexical anchors across languages. Similarly, **science_4** (NASA 2023 warmest year, EN vs. AR) scores **0.728** and **science_5** (Greenland ice loss, EN vs. AR) scores **0.714** — both pairs share specific figures and named entities that anchor the cross-lingual embedding. At the lower end, **science_6** (Arctic sea ice, EN vs. AR) scores only **0.588**, barely above the off-diagonal mean, suggesting that when texts rely on descriptive language rather than shared named entities or numbers, mBERT's cross-lingual transfer weakens noticeably.

The rank-preservation ratio — whether the correct Arabic text ranks as the top match for each English text — is **50% (5 out of 10)**. This is the most critical finding: for half the English texts, a different-topic Arabic document scores higher than the correct same-topic one. For example, the English Arctic sea ice text retrieves an Arabic policy text as its closest match rather than the corresponding Arabic Arctic science text. This indicates that while mBERT captures broad domain similarity (all texts are climate-related, keeping all scores in the 0.58–0.74 range), it struggles to discriminate between sub-topics within the same domain across languages. The within-language English–English similarity mean of **0.730 ± 0.054** is noticeably higher than the cross-lingual same-topic mean of **0.666**, confirming the known quality trade-off that comes with training a single model across 104 languages.

---

## Part B — What Does This Mean for Building Bilingual NLP Tools in the MENA Region?

These results have direct and cautionary implications for deploying bilingual Arabic–English NLP systems in the MENA region. The 50% rank-preservation ratio means that a semantic search system built on raw mBERT embeddings would surface the wrong Arabic document as the top result for half of English queries — an unacceptable error rate for production applications in domains like climate policy, legal research, or public health. The narrow gap between same-topic scores (0.666) and off-topic scores (0.600) also means that any similarity threshold tuned on English-only data will produce high false-positive rates when applied to cross-lingual retrieval, returning loosely related documents as if they were relevant matches.

That said, the results are not uniformly discouraging and point toward a viable path forward for MENA deployments. The strong performance on policy_1 (0.737) and science_4 (0.728) demonstrates that mBERT is reliable when texts share named entities, numerical facts, and institution names that appear similarly across both languages — a pattern common in climate policy, international law, and scientific reporting. For a regional deployment targeting these text types, mBERT can serve as a strong baseline encoder for bilingual document clustering or classification, where exact top-1 retrieval is not required. However, for high-precision retrieval or ranking tasks — such as a bilingual search engine for Jordanian climate legislation or a cross-lingual question-answering system — fine-tuning on in-domain Arabic–English parallel data is essential. Models such as `AraBERT` or `CAMeL-BERT` fine-tuned with a bilingual contrastive objective on MENA climate corpora would likely close the rank-preservation gap significantly. The evidence here supports using mBERT as a zero-shot baseline while investing in domain-specific fine-tuning before any production rollout across the Arabic-speaking region.

---

## Results Reference Table

| # | Category | Topic (EN snippet) | EN–AR Similarity | Note |
|---|----------|--------------------|-----------------|------|
| 1 | policy | IPCC Sixth Assessment Report | **0.737** ★ highest | Shared institution name + numerical threshold |
| 2 | policy | COP28 Dubai agreement | 0.640 | Moderate; varied negotiation framing |
| 3 | policy | World Bank $12.5B climate fund | 0.696 | Dollar figure shared across languages |
| 4 | science | NASA 2023 warmest year | 0.728 | Named entity (NASA) anchors alignment |
| 5 | science | Greenland Ice Sheet mass loss | 0.714 | Shared figures (270Gt, 0.7mm/yr) |
| 6 | science | Arctic sea ice sixth-lowest | 0.588 ▼ lowest | Descriptive language, weak cross-lingual transfer |
| 7 | impact | Dead Sea surface area loss | 0.654 | Regional topic, moderate alignment |
| 8 | impact | Mediterranean wildfires 2023 | 0.626 | Geographic scope differs EN vs. AR framing |
| 9 | impact | Pacific Island sea level threat | 0.617 | Limited Arabic lexical anchors |
| 10 | adaptation | Jordan Disi Water Project | 0.662 | Jordan-specific, good alignment |

**Off-diagonal mean:** 0.600 ± 0.044  
**Same-topic diagonal mean:** 0.666 ± 0.048  
**Within-language (en–en) mean:** 0.730 ± 0.054  
**Rank-preservation ratio:** 5/10 (50%)

---

*Script:* `stretch_cross_lingual.py` | *Heatmap:* `stretch_heatmap.png` | *Matrix CSV:* `stretch_similarity_matrix.csv`