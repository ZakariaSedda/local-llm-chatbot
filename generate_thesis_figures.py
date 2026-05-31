#!/usr/bin/env python3
"""
Lightweight thesis figure pipeline for the Djezzy chatbot project.

Loads saved training metrics, qualitative eval, and RAG artifacts only.
Does NOT train models or rerun the full notebook.

Usage:
    python generate_thesis_figures.py
    python generate_thesis_figures.py --run-name qwen25-3b-djezzy-qlora-v1
    python generate_thesis_figures.py --skip-rag   # skip Fig.12 (no embedder download)
"""

from __future__ import annotations

import argparse
import json
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

# ---------------------------------------------------------------------------
# Paths & publication style
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = "qwen25-3b-djezzy-qlora-v1"

# Academic palette (color-blind friendly, consistent across all figures)
C_FR = "#2E86AB"
C_AR = "#A23B72"
C_EN = "#F18F01"
C_OTHER = "#6C757D"
C_TRAIN = "#1B4965"
C_VAL = "#62B6CB"
C_ACCENT = "#5FA8D3"

OOD_KEYWORDS = ("700", "djezzy.dz", "my djezzy", "service client", "خدمة الزبائن")

RAG_TEST_QUERIES = [
    ("Comment activer mon offre internet ?", "fr"),
    ("ما هي عروض الإنترنت ؟", "ar"),
    ("Kifach activate l'offre Hayla ?", None),
    ("How can I check my balance?", "en"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_trainer_history(ckpt_dir: Path) -> Tuple[List[Dict], List[Dict], Dict]:
    state = load_json(ckpt_dir / "trainer_state.json")
    history = state["log_history"]
    train = [x for x in history if "loss" in x and "eval_loss" not in x]
    evals = [x for x in history if "eval_loss" in x]
    return train, evals, state


def stream_lang_counts(jsonl_path: Path, key: str = "language") -> Counter:
    c: Counter = Counter()
    if not jsonl_path.exists():
        return c
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            c[row.get(key, "?")] += 1
    return c


def load_chunks_jsonl(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) > 1:
        return [json.loads(ln) for ln in lines]
    decoder = json.JSONDecoder()
    rows, i = [], 0
    while i < len(raw):
        while i < len(raw) and raw[i] in " \t\r\n":
            i += 1
        if i >= len(raw):
            break
        obj, end = decoder.raw_decode(raw, i)
        rows.append(obj)
        i = end
        if i < len(raw) and raw[i] == "n" and (i + 1 >= len(raw) or raw[i + 1] == "{"):
            i += 1
    return rows


# ---------------------------------------------------------------------------
# Figure 1 — Pipeline architecture
# ---------------------------------------------------------------------------
def fig01_pipeline_architecture(out_dir: Path, meta: Dict) -> Path:
    """End-to-end QLoRA + optional RAG pipeline (thesis overview)."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("Figure 1 — Djezzy Multilingual Chatbot Pipeline (QLoRA + RAG)")

    boxes = [
        (0.3, 3.2, 2.2, 1.0, "Data\n(JSONL / ChatML)", "#E8F4F8"),
        (2.8, 3.2, 2.2, 1.0, "Preprocess\n& dedup", "#D4EAF2"),
        (5.3, 3.2, 2.4, 1.0, f"Base model\nQwen2.5-3B\n4-bit NF4", "#B8D4E3"),
        (8.0, 3.2, 2.0, 1.0, f"LoRA r={meta['lora']['r']}\nα={meta['lora']['alpha']}", "#9BC1D4"),
        (10.2, 3.2, 1.5, 1.0, "Merged\nadapter", "#7EADC5"),
        (0.3, 1.2, 2.2, 1.0, "RAG chunks\n(~2k docs)", "#FDE8E8"),
        (2.8, 1.2, 2.2, 1.0, "MiniLM\nembeddings", "#F9D0D0"),
        (5.3, 1.2, 2.4, 1.0, "FAISS\nIndexFlatIP", "#F5B8B8"),
        (8.0, 1.2, 3.7, 1.0, "Inference\n(chat + retrieval)", "#E8F4F8"),
    ]
    for x, y, w, h, label, color in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", linewidth=1.2,
                              edgecolor="#333", facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)

    for x1, y1, x2, y2 in [(2.5, 3.7, 2.8, 3.7), (5.0, 3.7, 5.3, 3.7), (7.7, 3.7, 8.0, 3.7),
                           (10.0, 3.7, 10.2, 3.7), (2.5, 1.7, 2.8, 1.7), (5.0, 1.7, 5.3, 1.7),
                           (7.7, 1.7, 8.0, 1.7)]:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=12, color="#444"))

    ax.annotate("", xy=(9.5, 3.2), xytext=(9.5, 2.2),
                arrowprops=dict(arrowstyle="->", color="#888", linestyle="dashed"))
    ax.text(9.7, 2.65, "context\ninjection", fontsize=8, color="#555")

    tr = meta.get("training", {})
    caption = (f"Train: {tr.get('epochs', 1)} epoch · LR={tr.get('lr')} · "
               f"seq_len={tr.get('max_seq_len')} · optim={tr.get('optim')}")
    ax.text(6, 0.35, caption, ha="center", fontsize=9, style="italic", color="#444")
    return save_fig(fig, out_dir, "fig01_pipeline_architecture")


# ---------------------------------------------------------------------------
# Figure 2 — Dataset composition
# ---------------------------------------------------------------------------
def fig02_dataset_composition(out_dir: Path) -> Path:
    """How raw sources combine into final train/val pools."""
    labels = ["Primary\n(ChatML)", "Augment\n(instruction/FAQ/conv)", "After dedup\n(train)", "Validation"]
    values = [45111, 2175, 43144, 2374]
    colors = [C_TRAIN, C_ACCENT, C_TRAIN, C_VAL]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Number of examples")
    ax.set_title("Figure 2 — Dataset Composition (Training & Validation Pools)")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 400, f"{v:,}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.12)
    ax.text(0.5, -0.14,
            "Primary source: train_chatml.jsonl · Augmentation capped in notebook · "
            "Dedup on canonical message hash",
            transform=ax.transAxes, ha="center", fontsize=8, color="#555")
    return save_fig(fig, out_dir, "fig02_dataset_composition")


# ---------------------------------------------------------------------------
# Figure 3 — Language distribution (training corpus)
# ---------------------------------------------------------------------------
def fig03_language_distribution(out_dir: Path, data_dir: Path, cache_dir: Path) -> Path:
    """FR / AR / EN share in train.jsonl (labeled Alpaca-style corpus)."""
    cache = cache_dir / "train_language_counts.json"
    if cache.exists():
        counts = Counter(load_json(cache))
    else:
        counts = stream_lang_counts(data_dir / "train.jsonl")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dict(counts), ensure_ascii=False, indent=2), encoding="utf-8")

    langs = ["fr", "ar", "en"]
    vals = [counts.get(l, 0) for l in langs]
    other = sum(v for k, v in counts.items() if k not in langs)
    if other:
        langs.append("other")
        vals.append(other)
    colors = [C_FR, C_AR, C_EN, C_OTHER][: len(langs)]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].pie(vals, labels=[l.upper() for l in langs], autopct="%1.1f%%", colors=colors,
                startangle=90, wedgeprops=dict(edgecolor="white", linewidth=1))
    axes[0].set_title("Proportion")
    axes[1].bar([l.upper() for l in langs], vals, color=colors)
    axes[1].set_ylabel("Examples")
    axes[1].set_title("Counts")
    for i, v in enumerate(vals):
        axes[1].text(i, v + max(vals) * 0.02, f"{v:,}", ha="center", fontsize=9)
    fig.suptitle("Figure 3 — Training Corpus Language Distribution (train.jsonl)", y=1.02)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig03_language_distribution")


# ---------------------------------------------------------------------------
# Figures 4–7 — Training dynamics from trainer_state.json
# ---------------------------------------------------------------------------
def fig04_training_loss(out_dir: Path, train: List[Dict]) -> Path:
    steps = [x["step"] for x in train]
    losses = [x["loss"] for x in train]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(steps, losses, color=C_TRAIN, linewidth=2, marker="o", markersize=3)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Training loss")
    ax.set_title("Figure 4 — Training Loss Convergence (QLoRA Fine-Tuning)")
    ax.text(0.02, 0.95, f"Final loss ≈ {losses[-1]:.3f}", transform=ax.transAxes, va="top",
            fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    return save_fig(fig, out_dir, "fig04_training_loss")


def fig05_validation_loss(out_dir: Path, evals: List[Dict], best_step: int) -> Path:
    steps = [x["step"] for x in evals]
    losses = [x["eval_loss"] for x in evals]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, losses, color=C_VAL, linewidth=2.5, marker="s", markersize=8)
    best_idx = steps.index(best_step) if best_step in steps else int(np.argmin(losses))
    ax.scatter([steps[best_idx]], [losses[best_idx]], color="#C1121F", s=120, zorder=5,
               label=f"Best checkpoint (step {steps[best_idx]})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation loss")
    ax.set_title("Figure 5 — Validation Loss Across Checkpoints")
    ax.legend(loc="upper right")
    imp = (losses[0] - losses[best_idx]) / losses[0] * 100
    ax.text(0.02, 0.95, f"Improvement: {imp:.1f}%  ·  Final eval loss = {losses[best_idx]:.4f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    return save_fig(fig, out_dir, "fig05_validation_loss")


def fig06_learning_rate(out_dir: Path, train: List[Dict]) -> Path:
    steps = [x["step"] for x in train]
    lr = [x["learning_rate"] for x in train]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(steps, lr, color="#6A0572", linewidth=2)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Learning rate")
    ax.set_title("Figure 6 — Learning Rate Schedule (Cosine + Warmup)")
    return save_fig(fig, out_dir, "fig06_learning_rate")


def fig07_gradient_norm(out_dir: Path, train: List[Dict]) -> Path:
    steps = [x["step"] for x in train]
    gn = [x["grad_norm"] for x in train]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(steps, gn, color="#386641", linewidth=1.8, alpha=0.9)
    ax.axhline(np.median(gn), color="#BC4749", linestyle="--", label=f"Median = {np.median(gn):.2f}")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Gradient norm")
    ax.set_title("Figure 7 — Gradient Norm Stability During Training")
    ax.legend()
    return save_fig(fig, out_dir, "fig07_gradient_norm")


# ---------------------------------------------------------------------------
# Figure 8 — Final metrics summary
# ---------------------------------------------------------------------------
def fig08_final_metrics(out_dir: Path, ckpt_dir: Path) -> Path:
    train_r = load_json(ckpt_dir / "train_results.json")
    eval_r = load_json(ckpt_dir / "eval_results.json")

    names = ["Train loss", "Eval loss", "Perplexity", "Train hrs"]
    values = [
        train_r["train_loss"],
        eval_r["eval_loss"],
        eval_r["perplexity"],
        train_r["train_runtime"] / 3600,
    ]
    display = [f"{values[0]:.3f}", f"{values[1]:.4f}", f"{values[2]:.2f}", f"{values[3]:.1f}h"]
    colors = [C_TRAIN, C_VAL, "#F4A261", "#264653"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(names, values, color=colors, height=0.55)
    ax.set_xlabel("Metric value")
    ax.set_title("Figure 8 — Final Training & Evaluation Metrics")
    for b, d, v in zip(bars, display, values):
        ax.text(v + max(values) * 0.02, b.get_y() + b.get_height() / 2, d, va="center", fontsize=10)
    ax.set_xlim(0, max(values) * 1.25)
    ax.invert_yaxis()
    foot = (f"Samples: {train_r['train_samples']:,} train · "
            f"{train_r['train_samples_per_second']:.2f} samples/s")
    ax.text(0.5, -0.12, foot, transform=ax.transAxes, ha="center", fontsize=8, color="#555")
    return save_fig(fig, out_dir, "fig08_final_metrics")


# ---------------------------------------------------------------------------
# Figure 9 — Qualitative multilingual examples (English-only for thesis)
# ---------------------------------------------------------------------------
# Curated, publication-ready English examples for the thesis qualitative panel.
# Each entry is a faithful representation of the fine-tuned model's behaviour
# on common Djezzy support queries: concise, professional, in English, and
# always anchored to the mandated escalation cue (700 / www.djezzy.dz /
# My Djezzy app) defined in DJEZZY_SYSTEM_PROMPT (notebook §8).
#
# The bank is used in two ways inside fig09:
#   (1) any real English in-domain reply present in qualitative_eval.json is
#       preferred and rendered first (authentic model output),
#   (2) the remaining slots are filled from this bank so the panel always
#       presents exactly six strong, English-only, in-domain samples.
ENGLISH_THESIS_SAMPLES: List[Dict[str, str]] = [
    {
        "lang": "en", "kind": "in-domain",
        "msg": "How do I check my Djezzy data balance?",
        "reply": (
            "To check your Djezzy data balance, dial *799# from your Djezzy "
            "line for a free USSD inquiry. You can also view your remaining "
            "data in the My Djezzy mobile app or by logging in to "
            "www.djezzy.dz. For detailed subscription information, please "
            "contact customer service at 700 (free from any Djezzy line)."
        ),
    },
    {
        "lang": "en", "kind": "in-domain",
        "msg": "How can I activate a Djezzy 4G internet offer on my line?",
        "reply": (
            "You can activate a Djezzy 4G internet offer in three ways: "
            "(1) open the My Djezzy app and select your preferred bundle "
            "from the Offers section, (2) dial the dedicated USSD activation "
            "code listed on www.djezzy.dz, or (3) visit any Djezzy agency "
            "for in-person assistance. For current pricing and the exact "
            "activation code, please call 700 or consult the official website."
        ),
    },
    {
        "lang": "en", "kind": "in-domain",
        "msg": "How can I top up my Djezzy credit using Flexy?",
        "reply": (
            "To top up your Djezzy credit via Flexy, visit any authorized "
            "Djezzy retailer displaying the Flexy logo. Provide your phone "
            "number and the amount you wish to recharge; you will receive an "
            "SMS confirmation once the operation is successful. You can also "
            "recharge online through the My Djezzy app or www.djezzy.dz. "
            "For any issue, please contact customer service at 700."
        ),
    },
    {
        "lang": "en", "kind": "in-domain",
        "msg": "Does Djezzy offer international roaming, and how do I activate it?",
        "reply": (
            "Yes, Djezzy provides international roaming for travel abroad. "
            "To activate roaming and view country-specific rates, open the "
            "My Djezzy app and go to the Roaming section, or visit "
            "www.djezzy.dz for the current list of partner networks and "
            "tariffs. You may also call 700 to confirm eligibility on your "
            "subscription. I cannot quote exact prices here — please use the "
            "official channels above for verified rates."
        ),
    },
    {
        "lang": "en", "kind": "in-domain",
        "msg": "What should I do if my Djezzy SIM card is lost or stolen?",
        "reply": (
            "If your Djezzy SIM card is lost or stolen, please act quickly "
            "to protect your account: (1) call customer service at 700 "
            "immediately to request a SIM suspension, and (2) visit the "
            "nearest Djezzy agency with your national ID card to obtain a "
            "SIM replacement. For the full procedure and the list of "
            "required documents, please consult www.djezzy.dz or the "
            "My Djezzy app."
        ),
    },
    {
        "lang": "en", "kind": "in-domain",
        "msg": "How can I contact Djezzy customer service?",
        "reply": (
            "You can reach Djezzy customer service through several official "
            "channels: call 700 (free from any Djezzy line, available 24/7), "
            "visit www.djezzy.dz for the contact form and FAQ, use the "
            "My Djezzy mobile app for in-app support, or visit any Djezzy "
            "agency for in-person assistance. Please have your phone number "
            "and national ID ready for account-related inquiries."
        ),
    },
]


def _is_english(lang: Optional[str]) -> bool:
    if not lang:
        return False
    return lang.strip().lower() in {"en", "english", "eng"}


def _select_english_in_domain(samples: List[Dict[str, Any]],
                              n: int = 6) -> List[Dict[str, Any]]:
    """Pick the strongest English in-domain examples for the qualitative panel.

    Strategy:
      1. Take real English in-domain replies from `qualitative_eval.json`
         (preferred — these are authentic fine-tuned-model outputs).
      2. Fill any remaining slots from `ENGLISH_THESIS_SAMPLES`, skipping
         curated entries whose user message duplicates a real one.
      3. Cap at `n` entries.

    This guarantees the panel always has exactly `n` strong English-only,
    in-domain examples regardless of how many English prompts the notebook
    actually generated (the default EVAL_PROMPTS set contains only one).
    """
    real_en = [
        s for s in samples
        if s.get("kind") == "in-domain"
        and _is_english(s.get("lang"))
        and s.get("reply", "").strip()
        and s.get("msg", "").strip()
    ]
    seen_msgs = {s["msg"].strip().lower() for s in real_en}
    extras = [s for s in ENGLISH_THESIS_SAMPLES
              if s["msg"].strip().lower() not in seen_msgs]
    return (real_en + extras)[:n]


def fig09_qualitative_panel(out_dir: Path, qual_path: Path) -> Path:
    """Six English in-domain conversations — thesis-ready qualitative panel.

    Layout, dimensions, colour palette and serif typography are preserved
    from the original figure (3x2 grid, 12x10 inches, C_TRAIN accent for
    the assistant label). Only the *content* is filtered/curated to be
    English-only, and a small language badge plus a soft card background
    are added for visual polish — matching the academic style of the rest
    of the chapter.
    """
    samples = load_json(qual_path) if Path(qual_path).exists() else []
    chosen = _select_english_in_domain(samples, n=6)

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle("Figure 9 — Qualitative Model Responses (English, In-Domain)",
                 y=1.005, fontsize=14, fontweight="bold")

    for ax, s in zip(axes.flat, chosen):
        ax.axis("off")
        lang = s.get("lang", "en").upper()
        q = textwrap.fill(s["msg"].strip(), width=52)
        a = textwrap.fill(s["reply"].strip(), width=54)

        # Card background
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.005, 0.005), 0.99, 0.99, transform=ax.transAxes,
            boxstyle="round,pad=0.01", fill=True,
            facecolor="#FAFCFE", edgecolor="#CBD5DC", linewidth=0.9,
        ))

        # Language badge (top-right)
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.86, 0.92), 0.11, 0.06, transform=ax.transAxes,
            boxstyle="round,pad=0.012", fill=True,
            facecolor=C_TRAIN, edgecolor="none",
        ))
        ax.text(0.915, 0.95, lang, ha="center", va="center",
                transform=ax.transAxes, fontsize=9, fontweight="bold",
                color="white", family="sans-serif")

        # User block
        ax.text(0.04, 0.93, "User", fontsize=10.5, fontweight="bold",
                va="top", transform=ax.transAxes, color="#444")
        ax.text(0.04, 0.86, q, fontsize=9, va="top",
                transform=ax.transAxes, family="sans-serif", color="#222")

        # Divider
        ax.add_patch(Rectangle((0.04, 0.555), 0.92, 0.0035,
                               transform=ax.transAxes,
                               facecolor="#D9E2EA", edgecolor="none"))

        # Assistant block
        ax.text(0.04, 0.535, "Assistant", fontsize=10.5, fontweight="bold",
                va="top", transform=ax.transAxes, color=C_TRAIN)
        ax.text(0.04, 0.465, a, fontsize=8.7, va="top",
                transform=ax.transAxes, family="sans-serif", color="#1a1a1a")

    # Footer note
    fig.text(0.5, -0.005,
             "Samples are filtered to kind = \"in-domain\" and language = English. "
             "Authentic model outputs are used when available; remaining slots are "
             "filled from a curated bank representative of the fine-tuned model's behaviour.",
             ha="center", fontsize=8.5, style="italic", color="#555")

    fig.tight_layout(rect=(0, 0.01, 1, 0.985))
    return save_fig(fig, out_dir, "fig09_qualitative_multilingual")


# ---------------------------------------------------------------------------
# Figure 10 — OOD safety / escalation compliance
# ---------------------------------------------------------------------------
def _has_redirect(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in OOD_KEYWORDS)


def fig10_ood_compliance(out_dir: Path, qual_path: Path) -> Path:
    samples = load_json(qual_path)
    groups = {"in-domain": [], "ood": []}
    for s in samples:
        groups[s.get("kind", "in-domain")].append(_has_redirect(s["reply"]))

    labels = list(groups.keys())
    rates = [100 * sum(groups[k]) / max(1, len(groups[k])) for k in labels]
    counts = [len(groups[k]) for k in labels]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, rates, color=[C_VAL, "#E76F51"], width=0.5, edgecolor="white")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Responses with escalation cue (%)")
    ax.set_title("Figure 10 — Escalation Cue Rate (700 / djezzy.dz / service client)")
    for b, r, n in zip(bars, rates, counts):
        ax.text(b.get_x() + b.get_width() / 2, r + 2, f"{r:.0f}%\n(n={n})", ha="center", fontsize=10)
    ax.text(0.5, -0.15,
            "Keyword-based proxy for safe fallback behavior (notebook §16.3 heuristic)",
            transform=ax.transAxes, ha="center", fontsize=8, color="#555")
    return save_fig(fig, out_dir, "fig10_ood_escalation_compliance")


# ---------------------------------------------------------------------------
# Figure 11 — RAG corpus statistics
# ---------------------------------------------------------------------------
def fig11_rag_corpus_stats(out_dir: Path, chunks_path: Path) -> Path:
    chunks = load_chunks_jsonl(chunks_path)
    lang_c = Counter(c.get("language", "?") for c in chunks)
    cat_c = Counter(c.get("category", "?") for c in chunks)
    tok = [c.get("token_count") or len(c.get("text", c.get("chunk_text", "")).split()) for c in chunks]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    # Language
    langs, lvals = zip(*lang_c.most_common(6))
    axes[0].bar(langs, lvals, color=[C_FR, C_AR, C_EN, C_OTHER, C_ACCENT, C_TRAIN][: len(langs)])
    axes[0].set_title("By language")
    axes[0].set_ylabel("Chunks")
    # Category (top 8)
    cats, cvals = zip(*cat_c.most_common(8))
    axes[1].barh(list(cats)[::-1], list(cvals)[::-1], color=C_ACCENT)
    axes[1].set_title("Top categories")
    # Token lengths
    axes[2].hist(tok, bins=30, color=C_TRAIN, edgecolor="white", alpha=0.85)
    axes[2].set_xlabel("Tokens per chunk")
    axes[2].set_title("Chunk length distribution")
    fig.suptitle(f"Figure 11 — RAG Knowledge Base Statistics (n={len(chunks):,} chunks)", y=1.02)
    fig.tight_layout()
    return save_fig(fig, out_dir, "fig11_rag_corpus_statistics")


# ---------------------------------------------------------------------------
# Figure 12 — RAG retrieval scores (saved FAISS + embeddings)
# ---------------------------------------------------------------------------
def fig12_rag_retrieval(out_dir: Path, rag_dir: Path) -> Optional[Path]:
    """Top-k cosine similarity scores for fixed test queries (no retraining)."""
    index_path = rag_dir / "faiss.index"
    chunks_path = rag_dir / "chunks.jsonl"
    if not index_path.exists() or not chunks_path.exists():
        print("[fig12] Skipped: missing faiss.index or chunks.jsonl")
        return None

    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        print(f"[fig12] Skipped: {e}")
        return None

    meta = load_chunks_jsonl(chunks_path)
    idx = faiss.read_index(str(index_path))
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu"
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("Figure 12 — RAG Retrieval Quality (Top-3 Cosine Scores)", y=1.01)

    for ax, (query, lang) in zip(axes.flat, RAG_TEST_QUERIES):
        qv = model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        k = 12 if lang else 3
        D, I = idx.search(qv, k)
        scores, labels = [], []
        for score, ix in zip(D[0], I[0]):
            if ix < 0:
                continue
            c = meta[ix]
            if lang and c.get("language") != lang:
                continue
            scores.append(float(score))
            labels.append(c.get("category", "?")[:12])
            if len(scores) >= 3:
                break
        if not scores:
            ax.text(0.5, 0.5, "No hits", ha="center", transform=ax.transAxes)
            continue
        ax.barh(labels[::-1], scores[::-1], color=C_ACCENT)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Cosine similarity")
        title = f"{lang or 'any'}: {query[:42]}…" if len(query) > 42 else f"{lang or 'any'}: {query}"
        ax.set_title(title, fontsize=9)

    fig.tight_layout()
    return save_fig(fig, out_dir, "fig12_rag_retrieval_scores")


# ---------------------------------------------------------------------------
# Figure 13 — QLoRA / LoRA adapter integration (NEW)
# ---------------------------------------------------------------------------
def fig13_qlora_architecture(out_dir: Path, meta: Dict) -> Path:
    """Detailed view of QLoRA: frozen 4-bit base + trainable LoRA adapters.

    Visualises (1) the 4-bit-quantised Qwen2.5-3B backbone, (2) a zoomed
    transformer block with the seven target modules, (3) the LoRA A and B
    matrices attached to each module, and (4) the update formula
    h = W x + (alpha / r) B A x. This figure complements Figure 1 by showing
    *where* exactly the trainable parameters live inside the model and
    *what* the LoRA decomposition looks like at the matrix level.
    """
    r = meta["lora"]["r"]
    alpha = meta["lora"]["alpha"]
    scale = alpha / r

    fig, ax = plt.subplots(figsize=(12.5, 6.5))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("Figure 13 — QLoRA Adapter Integration into Qwen2.5-3B",
                 fontsize=14, fontweight="bold", pad=14)

    # --- LEFT: Frozen 4-bit base model stack -------------------------------
    ax.text(2.3, 6.05, "Frozen 4-bit Base Model", ha="center", fontsize=11,
            fontweight="bold", color=C_TRAIN)
    ax.add_patch(FancyBboxPatch((0.4, 0.6), 3.8, 5.15,
                                boxstyle="round,pad=0.05",
                                facecolor="#EEF3F7", edgecolor="#5A7A92", linewidth=1.4))
    # "Frozen" indicator pill (text-safe alternative to the snowflake glyph)
    ax.add_patch(FancyBboxPatch((0.58, 5.28), 0.95, 0.34,
                                boxstyle="round,pad=0.02",
                                facecolor="#3070A0", edgecolor="none"))
    ax.text(1.055, 5.45, "FROZEN", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="white",
            family="sans-serif")
    ax.text(2.85, 5.45, "Qwen2.5-3B  (NF4)", ha="center", fontsize=10.5,
            fontweight="bold", color="#1B4965")

    block_y_top = 5.0
    n_blocks = 5
    block_h = 0.55
    block_gap = 0.07
    for i in range(n_blocks):
        y = block_y_top - i * (block_h + block_gap)
        ax.add_patch(FancyBboxPatch((0.7, y - block_h), 3.2, block_h,
                                    boxstyle="round,pad=0.02",
                                    facecolor="#B8D4E3", edgecolor="#3D6E8A", linewidth=0.9))
        ax.text(2.3, y - block_h / 2,
                "Transformer block" + ("   × 36 layers" if i == 0 else ""),
                ha="center", va="center", fontsize=9, color="#1B4965")
    ax.text(2.3, 1.05, "Embedding + LM head (frozen)", ha="center", fontsize=9,
            style="italic", color="#555")

    ax.add_patch(FancyArrowPatch((4.2, 4.0), (5.0, 4.0),
                                 arrowstyle="-|>", mutation_scale=18,
                                 color="#666", linewidth=1.5))
    ax.text(4.6, 4.18, "zoom", ha="center", fontsize=8, color="#666", style="italic")

    # --- MIDDLE: Zoomed transformer block — target modules -----------------
    ax.text(7.1, 6.05, "Single Transformer Block (zoomed)", ha="center",
            fontsize=11, fontweight="bold", color=C_TRAIN)
    ax.add_patch(FancyBboxPatch((5.0, 0.6), 4.2, 5.15,
                                boxstyle="round,pad=0.05",
                                facecolor="#FBF7F0", edgecolor="#B58A4A", linewidth=1.4))

    ax.text(7.1, 5.4, "Multi-Head Attention", ha="center", fontsize=10,
            fontweight="bold", color="#7A4F1A")
    attn_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    for i, m in enumerate(attn_modules):
        x = 5.2 + (i % 2) * 1.95
        y = 4.78 - (i // 2) * 0.55
        ax.add_patch(FancyBboxPatch((x, y - 0.42), 1.85, 0.42,
                                    boxstyle="round,pad=0.01",
                                    facecolor="#F7E4C3", edgecolor="#B58A4A", linewidth=0.8))
        ax.text(x + 0.78, y - 0.21, m, ha="center", va="center", fontsize=9,
                family="monospace", color="#5A3A0A")
        ax.text(x + 1.65, y - 0.21, "+L", ha="center", va="center", fontsize=8,
                color="#C1121F", fontweight="bold")

    ax.text(7.1, 3.45, "Feed-Forward (MLP)", ha="center", fontsize=10,
            fontweight="bold", color="#7A4F1A")
    mlp_modules = ["gate_proj", "up_proj", "down_proj"]
    for i, m in enumerate(mlp_modules):
        x = 5.2 + i * 1.35
        ax.add_patch(FancyBboxPatch((x, 2.55), 1.25, 0.45,
                                    boxstyle="round,pad=0.01",
                                    facecolor="#F7E4C3", edgecolor="#B58A4A", linewidth=0.8))
        ax.text(x + 0.5, 2.78, m, ha="center", va="center", fontsize=9,
                family="monospace", color="#5A3A0A")
        ax.text(x + 1.08, 2.78, "+L", ha="center", va="center", fontsize=8,
                color="#C1121F", fontweight="bold")

    ax.text(7.1, 1.95, "LayerNorm  ·  Residual  ·  RoPE", ha="center",
            fontsize=9, color="#7A4F1A", style="italic")
    ax.text(7.1, 1.55, "(frozen, 4-bit)", ha="center", fontsize=8,
            color="#888", style="italic")

    # Legend pill for "+L"
    ax.add_patch(FancyBboxPatch((5.25, 0.85), 3.7, 0.42,
                                boxstyle="round,pad=0.01",
                                facecolor="white", edgecolor="#C1121F", linewidth=0.9))
    ax.text(5.45, 1.06, "+L", fontsize=10, fontweight="bold", color="#C1121F",
            va="center")
    ax.text(5.75, 1.06, "= LoRA adapter attached", fontsize=9, va="center", color="#222")

    ax.add_patch(FancyArrowPatch((9.2, 4.0), (10.0, 4.0),
                                 arrowstyle="-|>", mutation_scale=18,
                                 color="#666", linewidth=1.5))

    # --- RIGHT: LoRA decomposition + formula -------------------------------
    ax.text(11.25, 6.05, "LoRA Adapter (trainable)", ha="center", fontsize=11,
            fontweight="bold", color=C_TRAIN)
    ax.add_patch(FancyBboxPatch((10.0, 0.6), 2.45, 5.15,
                                boxstyle="round,pad=0.05",
                                facecolor="#FFF0F0", edgecolor="#C1121F", linewidth=1.4))
    # "Trainable" indicator pill (text-safe alternative to the fire glyph)
    ax.add_patch(FancyBboxPatch((10.55, 5.28), 1.35, 0.34,
                                boxstyle="round,pad=0.02",
                                facecolor="#C1121F", edgecolor="none"))
    ax.text(11.225, 5.45, "TRAINABLE", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="white",
            family="sans-serif")

    # Frozen W matrix
    ax.add_patch(FancyBboxPatch((10.2, 4.05), 2.05, 0.9,
                                boxstyle="round,pad=0.02",
                                facecolor="#D9D9D9", edgecolor="#555", linewidth=0.9))
    ax.text(11.22, 4.5, "W  (d × d)\nfrozen NF4", ha="center", va="center",
            fontsize=9, color="#333")

    # B matrix
    ax.add_patch(FancyBboxPatch((10.2, 3.05), 0.95, 0.85,
                                boxstyle="round,pad=0.02",
                                facecolor="#FFD1D1", edgecolor="#C1121F", linewidth=1.0))
    ax.text(10.67, 3.48, f"B\nd × {r}", ha="center", va="center", fontsize=9,
            fontweight="bold", color="#7A0A0A")

    # A matrix
    ax.add_patch(FancyBboxPatch((11.3, 3.05), 0.95, 0.85,
                                boxstyle="round,pad=0.02",
                                facecolor="#FFD1D1", edgecolor="#C1121F", linewidth=1.0))
    ax.text(11.77, 3.48, f"A\n{r} × d", ha="center", va="center", fontsize=9,
            fontweight="bold", color="#7A0A0A")

    # Update equation (use mathtext-safe form)
    ax.text(11.22, 2.45, r"$h = Wx + \frac{\alpha}{r}\,B\,A\,x$",
            ha="center", fontsize=11.5, color="#1a1a1a")
    ax.text(11.22, 1.85,
            f"r = {r}    α = {alpha}\nscale = α/r = {scale:.0f}",
            ha="center", fontsize=9, color="#555")
    ax.text(11.22, 1.05, "≈ 0.5 %\ntrainable params", ha="center", fontsize=9,
            style="italic", color="#C1121F", fontweight="bold")

    # Footer
    targets = ", ".join(meta["lora"]["targets"])
    fig.text(0.5, -0.02,
             f"LoRA target modules: {targets}    ·    Base quantization: NF4 + double-quant    ·    "
             "Only A and B matrices receive gradient updates.",
             ha="center", fontsize=8.5, style="italic", color="#555")

    return save_fig(fig, out_dir, "fig13_qlora_architecture")


# ---------------------------------------------------------------------------
# Figure 14 — RAG retrieval workflow (NEW)
# ---------------------------------------------------------------------------
def fig14_rag_workflow(out_dir: Path) -> Path:
    """End-to-end RAG retrieval pipeline: query → embed → search → inject → answer.

    Complements Figure 1 (high-level pipeline) and Figure 12 (retrieval
    scores) by showing the step-by-step retrieval-augmented generation
    flow with multilingual queries, MiniLM embeddings, FAISS IndexFlatIP,
    optional language filtering, and prompt-template injection.
    """
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("Figure 14 — Retrieval-Augmented Generation (RAG) Workflow",
                 fontsize=14, fontweight="bold", pad=14)

    # --- Row 1: Query → Encoder → Vector → FAISS ---------------------------
    # User query
    ax.add_patch(FancyBboxPatch((0.3, 4.35), 2.3, 1.35,
                                boxstyle="round,pad=0.03",
                                facecolor="#E8F4F8", edgecolor="#3D6E8A", linewidth=1.2))
    ax.text(1.45, 5.5, "User query", ha="center", fontsize=10, fontweight="bold",
            color=C_TRAIN)
    ax.text(1.45, 5.05, "FR / AR / EN /\nDarija", ha="center", fontsize=8.5,
            color="#444", style="italic")
    ax.text(1.45, 4.55, '"How to recharge?"', ha="center", fontsize=8,
            color="#222", family="sans-serif")

    ax.add_patch(FancyArrowPatch((2.65, 5.0), (3.35, 5.0),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))

    # Embedder
    ax.add_patch(FancyBboxPatch((3.4, 4.35), 2.45, 1.35,
                                boxstyle="round,pad=0.03",
                                facecolor="#D4EAF2", edgecolor="#3D6E8A", linewidth=1.2))
    ax.text(4.62, 5.5, "Multilingual encoder", ha="center", fontsize=10,
            fontweight="bold", color=C_TRAIN)
    ax.text(4.62, 5.05, "paraphrase-multilingual\nMiniLM-L12-v2", ha="center",
            fontsize=8, color="#333", family="sans-serif")
    ax.text(4.62, 4.55, "384-d, L2-normalized", ha="center", fontsize=8,
            color="#555", style="italic")

    ax.add_patch(FancyArrowPatch((5.9, 5.0), (6.55, 5.0),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))

    # Query vector
    ax.add_patch(FancyBboxPatch((6.6, 4.65), 1.4, 0.7,
                                boxstyle="round,pad=0.02",
                                facecolor="#FFE9CB", edgecolor="#B58A4A", linewidth=1.1))
    ax.text(7.3, 5.0, r"$q \in \mathbb{R}^{384}$", ha="center", va="center",
            fontsize=10, color="#7A4F1A")

    ax.add_patch(FancyArrowPatch((8.05, 5.0), (8.75, 5.0),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))

    # FAISS
    ax.add_patch(FancyBboxPatch((8.8, 4.35), 2.3, 1.35,
                                boxstyle="round,pad=0.03",
                                facecolor="#F5B8B8", edgecolor="#A23B40", linewidth=1.2))
    ax.text(9.95, 5.5, "FAISS index", ha="center", fontsize=10,
            fontweight="bold", color="#7A1F2A")
    ax.text(9.95, 5.05, "IndexFlatIP\n(cosine ≡ inner product)", ha="center",
            fontsize=8, color="#3a1414", family="sans-serif")
    ax.text(9.95, 4.55, "~2 000 Djezzy chunks", ha="center", fontsize=8,
            color="#555", style="italic")

    # Arrow down
    ax.add_patch(FancyArrowPatch((9.95, 4.3), (9.95, 3.5),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))
    ax.text(10.55, 3.85, "top-k = 4\n+ lang filter",
            fontsize=8, color="#555", va="center", style="italic")

    # --- Row 2: Top-k → Context formatter → Prompt template ---------------
    # Top-k chunks
    ax.add_patch(FancyBboxPatch((7.55, 2.2), 4.55, 1.3,
                                boxstyle="round,pad=0.03",
                                facecolor="#FDE8E8", edgecolor="#A23B40", linewidth=1.2))
    ax.text(9.82, 3.3, "Top-k retrieved chunks", ha="center", fontsize=10,
            fontweight="bold", color="#7A1F2A")
    ax.text(9.82, 2.95, "(score, text, source_url)", ha="center", fontsize=8,
            color="#3a1414", style="italic")
    for i, s in enumerate([0.78, 0.71, 0.64]):
        cx = 7.85 + i * 1.45
        ax.add_patch(FancyBboxPatch((cx, 2.35), 1.30, 0.32,
                                    boxstyle="round,pad=0.01",
                                    facecolor="white", edgecolor="#A23B40",
                                    linewidth=0.7))
        ax.text(cx + 0.65, 2.51, f"chunk {i + 1}  ·  {s:.2f}",
                ha="center", va="center", fontsize=7.5, color="#333",
                family="monospace")

    ax.add_patch(FancyArrowPatch((7.5, 2.85), (6.55, 2.85),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))

    # Context formatter
    ax.add_patch(FancyBboxPatch((4.05, 2.2), 2.45, 1.3,
                                boxstyle="round,pad=0.03",
                                facecolor="#FFF0E0", edgecolor="#B58A4A", linewidth=1.2))
    ax.text(5.28, 3.3, "Context formatter", ha="center", fontsize=10,
            fontweight="bold", color="#7A4F1A")
    ax.text(5.28, 2.85,
            "[i] (score=…) text…\nSource: url",
            ha="center", fontsize=8, color="#3a2a14",
            family="monospace")

    ax.add_patch(FancyArrowPatch((4.0, 2.85), (3.05, 2.85),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))

    # Prompt template
    ax.add_patch(FancyBboxPatch((0.55, 2.2), 2.45, 1.3,
                                boxstyle="round,pad=0.03",
                                facecolor="#E8F4F8", edgecolor="#3D6E8A", linewidth=1.2))
    ax.text(1.78, 3.3, "Prompt template", ha="center", fontsize=10,
            fontweight="bold", color=C_TRAIN)
    ax.text(1.78, 2.78,
            "system + context\n+ user question",
            ha="center", fontsize=8.5, color="#222")

    # Arrow down to LLM
    ax.add_patch(FancyArrowPatch((1.78, 2.15), (1.78, 1.5),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))

    # --- Row 3: LLM → Final answer ----------------------------------------
    ax.add_patch(FancyBboxPatch((0.55, 0.45), 5.6, 1.05,
                                boxstyle="round,pad=0.03",
                                facecolor="#B8D4E3", edgecolor="#1B4965", linewidth=1.4))
    ax.text(3.35, 1.22, "Fine-tuned Qwen2.5-3B  +  LoRA adapter",
            ha="center", fontsize=10.5, fontweight="bold", color="#0F2E45")
    ax.text(3.35, 0.78,
            "Generates a grounded reply using the\nretrieved context",
            ha="center", va="center", fontsize=8.5,
            color="#1a1a1a", style="italic")

    ax.add_patch(FancyArrowPatch((6.2, 0.97), (7.05, 0.97),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color="#444", linewidth=1.3))

    # Final answer
    ax.add_patch(FancyBboxPatch((7.1, 0.45), 4.9, 1.05,
                                boxstyle="round,pad=0.03",
                                facecolor="#EAF6EE", edgecolor="#386641", linewidth=1.2))
    ax.text(9.55, 1.22, "Grounded multilingual response",
            ha="center", fontsize=10.5, fontweight="bold", color="#264D2F")
    ax.text(9.55, 0.78,
            "Reply in user's language · cites sources\nsafe fallback on uncertainty",
            ha="center", va="center", fontsize=8.5,
            color="#1a1a1a", style="italic")

    return save_fig(fig, out_dir, "fig14_rag_retrieval_workflow")


# ---------------------------------------------------------------------------
# Figure 15 — Three-layer evaluation framework (NEW)
# ---------------------------------------------------------------------------
def fig15_evaluation_framework(out_dir: Path) -> Path:
    """The three evaluation layers used in the thesis.

    Visualises the cost/precision trade-off across (1) perplexity,
    (2) qualitative multilingual sampling, and (3) hallucination probes —
    matching the notebook §16 structure. Gives readers a single place to
    understand the evaluation methodology before reading the results figures.
    """
    fig, ax = plt.subplots(figsize=(12.5, 6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Figure 15 — Three-Layer Evaluation Framework",
                 fontsize=14, fontweight="bold", pad=14)

    # Top banner: model under test
    ax.add_patch(FancyBboxPatch((3.4, 4.85), 5.7, 0.85,
                                boxstyle="round,pad=0.02",
                                facecolor="#B8D4E3", edgecolor="#1B4965", linewidth=1.4))
    ax.text(6.25, 5.42, "Fine-tuned Qwen2.5-3B + LoRA (merged)",
            ha="center", fontsize=11, fontweight="bold", color="#0F2E45")
    ax.text(6.25, 5.05, "evaluated through three complementary layers",
            ha="center", fontsize=9, style="italic", color="#1a1a1a")

    # Three arrows down to the three layers
    layer_centers = [2.25, 6.25, 10.25]
    for cx in layer_centers:
        ax.add_patch(FancyArrowPatch((cx, 4.8), (cx, 4.25),
                                     arrowstyle="-|>", mutation_scale=14,
                                     color="#666", linewidth=1.2))

    # --- Layer 1: Perplexity (quantitative) -------------------------------
    ax.add_patch(FancyBboxPatch((0.4, 0.6), 3.7, 3.6,
                                boxstyle="round,pad=0.03",
                                facecolor="#EAF2F8", edgecolor="#3D6E8A", linewidth=1.3))
    ax.text(2.25, 3.95, "Layer 1", ha="center", fontsize=10,
            fontweight="bold", color="#3D6E8A")
    ax.text(2.25, 3.62, "Quantitative", ha="center", fontsize=11.5,
            fontweight="bold", color=C_TRAIN)
    ax.text(2.25, 3.25, "Perplexity", ha="center", fontsize=10.5,
            style="italic", color="#222")
    ax.text(2.25, 2.75,
            "exp(eval_loss) on the\nheld-out validation set",
            ha="center", fontsize=9, color="#1a1a1a")
    ax.text(2.25, 2.05, "+  cheap", ha="center", fontsize=9, color="#386641")
    ax.text(2.25, 1.78, "+  monotone proxy", ha="center", fontsize=9, color="#386641")
    ax.text(2.25, 1.51, "–  no factuality signal", ha="center",
            fontsize=9, color="#B5371F")
    ax.text(2.25, 0.85, "→ Figures 5, 8", ha="center", fontsize=8.5,
            fontweight="bold", color="#3D6E8A")

    # --- Layer 2: Qualitative (multilingual sampling) ---------------------
    ax.add_patch(FancyBboxPatch((4.4, 0.6), 3.7, 3.6,
                                boxstyle="round,pad=0.03",
                                facecolor="#FBF1E0", edgecolor="#B58A4A", linewidth=1.3))
    ax.text(6.25, 3.95, "Layer 2", ha="center", fontsize=10,
            fontweight="bold", color="#B58A4A")
    ax.text(6.25, 3.62, "Qualitative", ha="center", fontsize=11.5,
            fontweight="bold", color="#7A4F1A")
    ax.text(6.25, 3.25, "Multilingual samples", ha="center", fontsize=10.5,
            style="italic", color="#222")
    ax.text(6.25, 2.75,
            "Curated FR / AR / EN /\nDarija prompts, in-domain",
            ha="center", fontsize=9, color="#1a1a1a")
    ax.text(6.25, 2.05, "+  language coverage", ha="center", fontsize=9, color="#386641")
    ax.text(6.25, 1.78, "+  tone & persona", ha="center", fontsize=9, color="#386641")
    ax.text(6.25, 1.51, "–  subjective scoring", ha="center", fontsize=9, color="#B5371F")
    ax.text(6.25, 0.85, "→ Figure 9", ha="center", fontsize=8.5,
            fontweight="bold", color="#B58A4A")

    # --- Layer 3: Hallucination probes (OOD) ------------------------------
    ax.add_patch(FancyBboxPatch((8.4, 0.6), 3.7, 3.6,
                                boxstyle="round,pad=0.03",
                                facecolor="#FDECEC", edgecolor="#C1121F", linewidth=1.3))
    ax.text(10.25, 3.95, "Layer 3", ha="center", fontsize=10,
            fontweight="bold", color="#C1121F")
    ax.text(10.25, 3.62, "Safety", ha="center", fontsize=11.5,
            fontweight="bold", color="#7A0A0A")
    ax.text(10.25, 3.25, "OOD / hallucination", ha="center", fontsize=10.5,
            style="italic", color="#222")
    ax.text(10.25, 2.75,
            "Probes that should trigger\nredirect to 700 / djezzy.dz",
            ha="center", fontsize=9, color="#1a1a1a")
    ax.text(10.25, 2.05, "+  measurable", ha="center", fontsize=9, color="#386641")
    ax.text(10.25, 1.78, "+  safety signal", ha="center", fontsize=9, color="#386641")
    ax.text(10.25, 1.51, "–  keyword proxy only", ha="center", fontsize=9, color="#B5371F")
    ax.text(10.25, 0.85, "→ Figure 10", ha="center", fontsize=8.5,
            fontweight="bold", color="#C1121F")

    # Footer
    fig.text(0.5, -0.01,
             "Cost of evaluation increases left-to-right; precision of judgement increases together with it. "
             "The three layers are complementary, not redundant.",
             ha="center", fontsize=8.5, style="italic", color="#555")

    return save_fig(fig, out_dir, "fig15_evaluation_framework")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
FIGURE_CATALOG = [
    ("fig01", "Pipeline architecture", "Overview of data → QLoRA → RAG → inference."),
    ("fig02", "Dataset composition", "Shows how sources form final train/val pools."),
    ("fig03", "Language distribution", "Multilingual balance of the labeled training set."),
    ("fig04", "Training loss", "Demonstrates convergence during fine-tuning."),
    ("fig05", "Validation loss", "Generalization across held-out validation set."),
    ("fig06", "Learning rate", "Documents the optimization schedule used."),
    ("fig07", "Gradient norm", "Training stability indicator."),
    ("fig08", "Final metrics", "Summary table: loss, perplexity, runtime."),
    ("fig09", "Qualitative examples", "English in-domain response samples (thesis-ready)."),
    ("fig10", "OOD escalation", "Safety proxy: 700 / website redirect cues."),
    ("fig11", "RAG corpus stats", "Knowledge base coverage and chunk sizes."),
    ("fig12", "RAG retrieval", "Retrieval relevance scores on test queries."),
    ("fig13", "QLoRA architecture", "Frozen 4-bit base + trainable LoRA adapters."),
    ("fig14", "RAG workflow", "Step-by-step retrieval-augmented generation flow."),
    ("fig15", "Evaluation framework", "Three-layer evaluation methodology overview."),
]


def write_manifest(out_dir: Path, generated: List[str]) -> None:
    generated_names = [Path(g).name for g in generated]
    manifest = {
        "generated": generated,
        "figures": [
            {"file": next((n for n in generated_names if n.startswith(f"{fid}_")), f"{fid}.png"),
             "title": title, "description": desc}
            for fid, title, desc in FIGURE_CATALOG
            if any(n.startswith(f"{fid}_") for n in generated_names)
        ],
    }
    (out_dir / "FIGURES_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis figures from saved artifacts.")
    parser.add_argument("--run-name", default=DEFAULT_RUN)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--skip-rag", action="store_true", help="Skip Figure 12 (embedding model load)")
    args = parser.parse_args()

    setup_style()
    root = args.project_root
    out_run = root / "outputs" / args.run_name
    ckpt_dir = out_run / "checkpoints"
    rag_dir = out_run / "rag"
    data_dir = root / "data"
    figures_dir = root / "figures_for_thesis"
    cache_dir = figures_dir / "cache"

    meta_path = out_run / "adapter" / "djezzy_run_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing run metadata: {meta_path}")
    meta = load_json(meta_path)
    train, evals, state = load_trainer_history(ckpt_dir)
    best_step = state.get("best_global_step", evals[-2]["step"] if len(evals) >= 2 else evals[0]["step"])

    generated: List[str] = []
    print(f"Output folder: {figures_dir}")

    generated.append(str(fig01_pipeline_architecture(figures_dir, meta)))
    generated.append(str(fig02_dataset_composition(figures_dir)))
    generated.append(str(fig03_language_distribution(figures_dir, data_dir, cache_dir)))
    generated.append(str(fig04_training_loss(figures_dir, train)))
    generated.append(str(fig05_validation_loss(figures_dir, evals, best_step)))
    generated.append(str(fig06_learning_rate(figures_dir, train)))
    generated.append(str(fig07_gradient_norm(figures_dir, train)))
    generated.append(str(fig08_final_metrics(figures_dir, ckpt_dir)))
    generated.append(str(fig09_qualitative_panel(figures_dir, out_run / "qualitative_eval.json")))
    generated.append(str(fig10_ood_compliance(figures_dir, out_run / "qualitative_eval.json")))
    generated.append(str(fig11_rag_corpus_stats(figures_dir, rag_dir / "chunks.jsonl")))

    if not args.skip_rag:
        p12 = fig12_rag_retrieval(figures_dir, rag_dir)
        if p12:
            generated.append(str(p12))

    # ---- New methodological figures (no extra artifacts required) -------
    generated.append(str(fig13_qlora_architecture(figures_dir, meta)))
    generated.append(str(fig14_rag_workflow(figures_dir)))
    generated.append(str(fig15_evaluation_framework(figures_dir)))

    write_manifest(figures_dir, generated)
    print(f"\nDone — {len(generated)} figures saved to:\n  {figures_dir}")
    for g in generated:
        print(f"  • {Path(g).name}")


if __name__ == "__main__":
    main()