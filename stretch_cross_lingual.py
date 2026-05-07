"""
Stretch 6B-S2: Cross-Lingual Embedding Comparison
Module 6 Week B — Honors Track

Extracts multilingual BERT embeddings for paired English/Arabic climate texts
and analyzes cross-lingual semantic similarity.
"""

import os
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoTokenizer, AutoModel
import warnings

warnings.filterwarnings("ignore")

# ── Auto-install Arabic rendering libraries if missing ──────────────────────
for pkg, import_name in [("arabic-reshaper", "arabic_reshaper"), ("python-bidi", "bidi")]:
    try:
        __import__(import_name)
    except ImportError:
        print(f"[INFO] Installing {pkg} …")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

import arabic_reshaper
from bidi.algorithm import get_display

# ── Auto-install Noto Arabic font if missing ─────────────────────────────────
ARABIC_FONT_PATH = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"
if not os.path.exists(ARABIC_FONT_PATH):
    print("[INFO] Installing Noto Arabic font …")
    os.system("apt-get install -y fonts-noto-core -qq && fc-cache -fv -q")

def fix_arabic(text: str) -> str:
    """Reshape and apply BiDi algorithm so Arabic renders correctly in matplotlib."""
    return get_display(arabic_reshaper.reshape(text))

def arabic_font(size: int = 8) -> fm.FontProperties:
    if os.path.exists(ARABIC_FONT_PATH):
        return fm.FontProperties(fname=ARABIC_FONT_PATH, size=size)
    return fm.FontProperties(size=size)  # fallback

# ─────────────────────────────────────────────
# 0.  Synthetic climate_articles.csv (fallback)
# ─────────────────────────────────────────────
SYNTHETIC_DATA = {
    "text": [
        # ── English (en) ──────────────────────────────────────────────────────
        "The IPCC report warns that global temperatures could rise by 1.5 degrees Celsius within the next decade if greenhouse gas emissions continue at the current rate.",
        "Renewable energy sources such as solar and wind power are rapidly replacing fossil fuels, driving down carbon emissions in electricity generation worldwide.",
        "Rising sea levels caused by melting polar ice caps threaten coastal communities and low-lying island nations around the globe.",
        "Extreme weather events including hurricanes, wildfires, and prolonged droughts are becoming more frequent and intense due to climate change.",
        "COP28 negotiations focused on phasing out fossil fuels and scaling up climate finance for developing countries most vulnerable to global warming.",
        "Deforestation in the Amazon basin is releasing vast amounts of stored carbon dioxide and disrupting regional and global precipitation patterns.",
        "Arctic permafrost is thawing at an alarming rate, releasing methane — a potent greenhouse gas — that accelerates the warming cycle.",
        "Electric vehicle adoption is accelerating globally, reducing dependence on petroleum and cutting transportation sector carbon emissions significantly.",
        "Water scarcity driven by prolonged drought and glacial retreat is threatening agricultural production and drinking water supplies across several continents.",
        "Carbon capture and storage technology remains expensive and unproven at scale, raising doubts about its role as a climate solution.",
        # ── Arabic (ar) ───────────────────────────────────────────────────────
        "يحذر تقرير الهيئة الحكومية الدولية المعنية بتغير المناخ من أن درجات الحرارة العالمية قد ترتفع بمقدار 1.5 درجة مئوية خلال العقد القادم إذا استمرت انبعاثات غازات الاحتباس الحراري بمعدلاتها الحالية.",
        "تحل مصادر الطاقة المتجددة كالطاقة الشمسية وطاقة الرياح محل الوقود الأحفوري بسرعة متزايدة، مما يؤدي إلى تراجع انبعاثات الكربون في قطاع توليد الكهرباء على مستوى العالم.",
        "يهدد ارتفاع مستوى سطح البحر الناجم عن ذوبان الجليد القطبي المجتمعاتِ الساحلية والجزر المنخفضة في مختلف أرجاء العالم.",
        "باتت الأحداث المناخية المتطرفة كالأعاصير وحرائق الغابات وموجات الجفاف أكثر تكراراً وشدةً في ظل أزمة المناخ المتصاعدة.",
        "تمحورت مفاوضات مؤتمر الأطراف COP28 حول التخلص التدريجي من الوقود الأحفوري وتعزيز تمويل المناخ للدول النامية الأكثر عرضةً للاحترار العالمي.",
        "يُطلق إزالة الغابات في حوض الأمازون كميات ضخمة من ثاني أكسيد الكربون المخزون ويُخل بأنماط هطول الأمطار الإقليمية والعالمية.",
        "يذوب الجليد الدائم في القطب الشمالي بمعدل مقلق، مما يُطلق غاز الميثان — أحد غازات الدفيئة الأشد تأثيراً — فيزيد من حدة الاحترار.",
        "يتسارع اعتماد السيارات الكهربائية على الصعيد العالمي، مما يُقلل الاعتماد على النفط ويُخفض انبعاثات الكربون في قطاع النقل بشكل ملحوظ.",
        "تهدد ندرة المياه الناجمة عن الجفاف الطويل وتراجع الأنهار الجليدية الإنتاجَ الزراعي وإمدادات مياه الشرب في عدة قارات.",
        "لا تزال تقنية احتجاز الكربون وتخزينه باهظة التكلفة وغير مثبتة على نطاق واسع، مما يثير شكوكاً حول دورها بوصفها حلاً فعلياً لأزمة المناخ.",
    ],
    "language": ["en"] * 10 + ["ar"] * 10,
    "topic": [
        "IPCC temperature rise",
        "Renewable energy",
        "Sea level rise",
        "Extreme weather",
        "COP28 negotiations",
        "Amazon deforestation",
        "Arctic permafrost",
        "Electric vehicles",
        "Water scarcity",
        "Carbon capture",
    ] * 2,
}


# ─────────────────────────────────────────────
# 1.  Load dataset
# ─────────────────────────────────────────────

def load_data(csv_path: str = "data/climate_articles.csv") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load climate data from CSV, pairing English and Arabic texts by category.
    Falls back to synthetic data if CSV is not found.
    """
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        required = {"text", "language"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV missing columns. Expected at least: {required}")

        en_all = df[df["language"] == "en"].dropna(subset=["text"]).reset_index(drop=True)
        ar_all = df[df["language"] == "ar"].dropna(subset=["text"]).reset_index(drop=True)

        # If there's a 'category' column, pair by category for same-topic analysis
        if "category" in df.columns:
            categories = ["policy", "science", "impact", "adaptation"]
            en_rows, ar_rows = [], []
            per_cat = 3  # take up to 3 per category → up to 12 pairs, we'll trim to 10
            for cat in categories:
                en_cat = en_all[en_all["category"] == cat].head(per_cat)
                ar_cat = ar_all[ar_all["category"] == cat].head(per_cat)
                min_n = min(len(en_cat), len(ar_cat))
                en_rows.append(en_cat.head(min_n))
                ar_rows.append(ar_cat.head(min_n))

            en_df = pd.concat(en_rows).head(10).reset_index(drop=True)
            ar_df = pd.concat(ar_rows).head(10).reset_index(drop=True)
            print(f"[INFO] Paired {len(en_df)} EN + {len(ar_df)} AR texts by category from {csv_path}")
        else:
            en_df = en_all.head(10).reset_index(drop=True)
            ar_df = ar_all.head(10).reset_index(drop=True)
            print(f"[INFO] Loaded {len(en_df)} EN + {len(ar_df)} AR texts from {csv_path}")
    else:
        print(f"[INFO] {csv_path} not found — using synthetic climate corpus.")
        synth = pd.DataFrame(SYNTHETIC_DATA)
        en_df = synth[synth["language"] == "en"].reset_index(drop=True)
        ar_df = synth[synth["language"] == "ar"].reset_index(drop=True)

    assert len(en_df) >= 10 and len(ar_df) >= 10, "Need at least 10 texts per language."
    return en_df.head(10), ar_df.head(10)


# ─────────────────────────────────────────────
# 2.  Multilingual BERT embedding pipeline
# ─────────────────────────────────────────────

def mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
    """Mean-pool last hidden states over non-padding tokens."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return (summed / counts).detach().cpu().numpy()


def get_embeddings(texts: list[str], tokenizer, model, batch_size: int = 8, max_length: int = 128) -> np.ndarray:
    """Extract mean-pooled embeddings for a list of texts."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**encoded)
        embeddings = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
        all_embeddings.append(embeddings)
    return np.vstack(all_embeddings)


# ─────────────────────────────────────────────
# 3.  Heatmap
# ─────────────────────────────────────────────

def make_label(text: str, max_chars: int = 40) -> str:
    """Truncate text to max_chars for axis labels."""
    return text[:max_chars] + "…" if len(text) > max_chars else text


def plot_heatmap(sim_matrix: np.ndarray, en_labels: list[str], ar_labels: list[str],
                 output_path: str = "stretch_heatmap.png") -> None:
    """
    Plot a 10×10 cosine similarity heatmap (English × Arabic).
    Arabic labels are properly reshaped and rendered using Noto Naskh Arabic font.
    """
    n_rows, n_cols = sim_matrix.shape
    vcenter = np.mean([sim_matrix[i, j] for i in range(n_rows)
                       for j in range(n_cols) if i != j])
    norm = mcolors.TwoSlopeNorm(vmin=sim_matrix.min(), vcenter=vcenter, vmax=sim_matrix.max())

    fig, ax = plt.subplots(figsize=(17, 13))
    plt.subplots_adjust(bottom=0.30, left=0.27, right=0.94, top=0.91)

    im = ax.imshow(sim_matrix, cmap="RdYlGn", norm=norm, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", fontsize=12)

    # Cell annotations
    for i in range(n_rows):
        for j in range(n_cols):
            val = sim_matrix[i, j]
            color = "white" if val < vcenter - 0.03 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=8.5, color=color,
                    fontweight="bold" if i == j else "normal")

    # English y-axis labels (standard font)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(en_labels, fontsize=8.5)

    # Arabic x-axis labels — fix reshaping + BiDi, use Arabic font
    ax.set_xticks([])
    ax.tick_params(axis="x", length=0)

    ar_font = arabic_font(size=8)
    ax_pos = ax.get_position()

    for j, raw_label in enumerate(ar_labels):
        fixed_label = fix_arabic(raw_label)
        x_fig = ax_pos.x0 + ax_pos.width * (j + 0.5) / n_cols
        y_fig = ax_pos.y0 - 0.01
        fig.text(x_fig, y_fig, fixed_label,
                 ha="right", va="top",
                 fontproperties=ar_font,
                 rotation=40)

    # Axis titles
    fig.text(0.5, 0.01, "Arabic Texts (ar)",
             ha="center", va="bottom", fontsize=12)
    ax.set_ylabel("English Texts (en)", fontsize=12, labelpad=10)
    ax.set_title(
        "Cross-Lingual Cosine Similarity — bert-base-multilingual-cased\n"
        "English (rows) × Arabic (columns) Climate Texts",
        fontsize=13, pad=14, fontweight="bold",
    )

    # Highlight diagonal (same-topic pairs)
    for k in range(min(n_rows, n_cols)):
        rect = plt.Rectangle((k - 0.5, k - 0.5), 1, 1,
                              fill=False, edgecolor="#1565C0", linewidth=2.5, zorder=5)
        ax.add_patch(rect)

    fig.text(0.5, 0.04,
             "Blue borders mark same-topic English–Arabic pairs (diagonal).",
             ha="center", fontsize=9, style="italic", color="#444444")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Heatmap saved → {output_path}")


# ─────────────────────────────────────────────
# 4.  Analysis helpers
# ─────────────────────────────────────────────

def compute_statistics(sim_matrix: np.ndarray, topics: list[str]) -> dict:
    """Compute same-topic vs off-topic similarity statistics."""
    n = sim_matrix.shape[0]

    same_topic_scores = [sim_matrix[i, i] for i in range(n)]  # diagonal
    off_topic_scores = [sim_matrix[i, j] for i in range(n) for j in range(n) if i != j]

    stats = {
        "same_topic_mean": float(np.mean(same_topic_scores)),
        "same_topic_std": float(np.std(same_topic_scores)),
        "same_topic_min": float(np.min(same_topic_scores)),
        "same_topic_max": float(np.max(same_topic_scores)),
        "off_topic_mean": float(np.mean(off_topic_scores)),
        "off_topic_std": float(np.std(off_topic_scores)),
        "full_matrix_mean": float(sim_matrix.mean()),
        "same_topic_scores": {topics[i]: float(sim_matrix[i, i]) for i in range(n)},
        "best_pair": topics[int(np.argmax(same_topic_scores))],
        "worst_pair": topics[int(np.argmin(same_topic_scores))],
    }
    return stats


def rank_preservation_ratio(sim_matrix: np.ndarray) -> float:
    """
    For each English text i, check whether its same-topic Arabic text (column i)
    ranks higher in cosine similarity than all other Arabic texts.
    Returns the fraction of English texts where same-topic pair is the top match.
    """
    n = sim_matrix.shape[0]
    top1_correct = sum(1 for i in range(n) if np.argmax(sim_matrix[i]) == i)
    return top1_correct / n


# ─────────────────────────────────────────────
# 5.  Main pipeline
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Cross-Lingual Embedding Comparison — Stretch 6B-S2")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────
    en_df, ar_df = load_data()

    # Build topic labels from available columns
    if "category" in en_df.columns:
        topics = [f"{cat}_{i+1}" for i, cat in enumerate(en_df["category"])]
    elif "topic" in en_df.columns:
        topics = list(en_df["topic"])
    else:
        topics = list(SYNTHETIC_DATA["topic"][:10])

    en_texts = list(en_df["text"])
    ar_texts = list(ar_df["text"])

    # ── Load model ─────────────────────────────────────
    model_name = "bert-base-multilingual-cased"
    print(f"\n[INFO] Loading tokenizer and model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    print("[INFO] Model loaded successfully.\n")

    # ── Extract embeddings ─────────────────────────────
    print("[INFO] Extracting English embeddings …")
    en_embeddings = get_embeddings(en_texts, tokenizer, model)  # shape (10, 768)
    print("[INFO] Extracting Arabic embeddings …")
    ar_embeddings = get_embeddings(ar_texts, tokenizer, model)  # shape (10, 768)

    # ── Cosine similarity matrix (10×10) ───────────────
    sim_matrix = cosine_similarity(en_embeddings, ar_embeddings)  # rows=en, cols=ar
    print(f"[INFO] Similarity matrix shape: {sim_matrix.shape}")

    # ── Heatmap ────────────────────────────────────────
    en_labels = [make_label(t) for t in en_texts]
    ar_labels = [make_label(t) for t in ar_texts]
    plot_heatmap(sim_matrix, en_labels, ar_labels, output_path="stretch_heatmap.png")

    # ── Statistics ─────────────────────────────────────
    stats = compute_statistics(sim_matrix, topics)
    ratio = rank_preservation_ratio(sim_matrix)

    print("\n" + "─" * 60)
    print("  Results Summary")
    print("─" * 60)
    print(f"  Full matrix mean similarity  : {stats['full_matrix_mean']:.4f}")
    print(f"  Same-topic (diagonal) mean   : {stats['same_topic_mean']:.4f} ± {stats['same_topic_std']:.4f}")
    print(f"  Off-topic (off-diagonal) mean: {stats['off_topic_mean']:.4f} ± {stats['off_topic_std']:.4f}")
    print(f"  Rank-preservation ratio      : {ratio:.0%}  ({int(ratio*10)}/10 texts)")
    print(f"  Highest same-topic pair      : '{stats['best_pair']}' ({stats['same_topic_scores'][stats['best_pair']]:.4f})")
    print(f"  Lowest same-topic pair       : '{stats['worst_pair']}' ({stats['same_topic_scores'][stats['worst_pair']]:.4f})")

    # ── Per-topic breakdown ────────────────────────────
    print("\n  Per-topic cosine similarity (English ↔ Arabic):")
    print("  " + "─" * 46)
    for topic, score in stats["same_topic_scores"].items():
        marker = "★" if score == max(stats["same_topic_scores"].values()) else " "
        print(f"  {marker} {topic:<28} {score:.4f}")

    # ── Within-language baseline (English-English upper triangle) ──
    en_self_sim = cosine_similarity(en_embeddings, en_embeddings)
    upper = [en_self_sim[i, j] for i in range(10) for j in range(i + 1, 10)]
    print(f"\n  Within-language (en-en) mean : {np.mean(upper):.4f} ± {np.std(upper):.4f}")
    print("─" * 60)

    # ── Save similarity matrix as CSV ──────────────────
    sim_df = pd.DataFrame(
        sim_matrix,
        index=[f"EN_{i+1}_{topics[i][:20]}" for i in range(10)],
        columns=[f"AR_{i+1}_{topics[i][:20]}" for i in range(10)],
    )
    sim_df.to_csv("stretch_similarity_matrix.csv")
    print("[INFO] Similarity matrix saved → stretch_similarity_matrix.csv")
    print("[DONE] All outputs generated.\n")


if __name__ == "__main__":
    main()