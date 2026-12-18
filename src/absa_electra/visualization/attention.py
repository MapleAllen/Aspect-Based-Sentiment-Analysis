"""Paper-ready attention visualizations directly using ElectraInteractiveAttentionModel."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from absa_electra.models import load_saved_model
from absa_electra.types import ID2LABEL

SPECIAL_TOKENS: frozenset[str] = frozenset({"[CLS]", "[SEP]", "[PAD]"})


@dataclass(frozen=True, slots=True)
class AttentionExample:
    """Tokens, aspect-to-context attention weights, and model prediction for one input."""

    tokens: list[str]
    weights: list[float]
    aspect: str
    predicted_label: str


def clean_token(token: str) -> str:
    """Strip WordPiece prefix and filter out special tokens."""
    if token in SPECIAL_TOKENS:
        return ""
    return token.replace("##", "")


def filter_tokens_and_weights(
    tokens: Sequence[str],
    weights: Sequence[float],
) -> tuple[list[str], list[float]]:
    """Remove special tokens while preserving index alignment with weights."""
    cleaned_tokens: list[str] = []
    cleaned_weights: list[float] = []
    for token, weight in zip(tokens, weights):
        text = clean_token(token)
        if text:
            cleaned_tokens.append(text)
            cleaned_weights.append(float(weight))
    return cleaned_tokens, cleaned_weights


def normalize_weights(weights: Sequence[float]) -> list[float]:
    """Min-max normalize attention weights into [0, 1], safe on constant arrays."""
    if not weights:
        return []
    low = min(weights)
    high = max(weights)
    span = high - low
    if span <= 0.0:
        return [0.0 for _ in weights]
    return [(w - low) / span for w in weights]


def _configure_paper_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_pdf_and_png(fig: Any, pdf_path: Path) -> None:
    import matplotlib.pyplot as plt

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", format="pdf")
    fig.savefig(pdf_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_attention_heatmap(
    example: AttentionExample,
    save_path: Path,
    *,
    figsize: tuple[float, float] = (12, 2),
) -> Path | None:
    """Save a 1D attention heatmap highlighting aspect tokens."""
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    _configure_paper_style()
    tokens, weights = filter_tokens_and_weights(example.tokens, example.weights)
    if not tokens:
        return None

    norm = np.array(normalize_weights(weights)).reshape(1, -1)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    im = ax.imshow(norm, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right")
    ax.set_yticks([])

    aspect_tokens = set(example.aspect.lower().split())
    for i, token in enumerate(tokens):
        if token.lower() in aspect_tokens:
            ax.add_patch(
                Rectangle((i - 0.5, -0.5), 1, 1, fill=False, edgecolor="blue", linewidth=2, linestyle="--")
            )

    cbar = plt.colorbar(im, ax=ax, orientation="vertical", pad=0.02, aspect=10)
    cbar.set_label("Attention Weight", rotation=270, labelpad=15)
    ax.set_title(
        f'Attention Distribution (Aspect: "{example.aspect}", Predicted: {example.predicted_label})',
        pad=10,
        fontweight="bold",
    )
    legend_elements = [
        mpatches.Patch(facecolor="none", edgecolor="blue", linestyle="--", linewidth=2, label="Aspect Term")
    ]
    ax.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(1, 1.35), frameon=False)
    plt.tight_layout()
    _save_pdf_and_png(fig, save_path)
    return save_path


def plot_attention_barplot(
    example: AttentionExample,
    save_path: Path,
    *,
    top_k: int = 10,
    figsize: tuple[float, float] = (10, 4),
) -> Path | None:
    """Save a horizontal bar chart of the top-K attended tokens."""
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np

    _configure_paper_style()
    tokens, weights = filter_tokens_and_weights(example.tokens, example.weights)
    if not tokens:
        return None

    k = min(top_k, len(weights))
    order = np.argsort(weights)[-k:][::-1]
    top_tokens = [tokens[i] for i in order]
    top_weights = [weights[i] for i in order]

    aspect_tokens = set(example.aspect.lower().split())
    colors = ["#1f77b4" if tok.lower() in aspect_tokens else "#ff7f0e" for tok in top_tokens]

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    bars = ax.barh(range(len(top_tokens)), top_weights, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(top_tokens)))
    ax.set_yticklabels(top_tokens)
    ax.set_xlabel("Attention Weight", fontweight="bold")
    ax.set_ylabel("Token", fontweight="bold")
    ax.set_title(
        f'Top-{k} Attention Weights (Aspect: "{example.aspect}", Predicted: {example.predicted_label})',
        fontweight="bold",
        pad=15,
    )
    ax.grid(axis="x", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    for idx, (bar, weight) in enumerate(zip(bars, top_weights)):
        ax.text(bar.get_width() + 0.001, idx, f"{weight:.4f}", va="center", fontsize=8)

    legend_elements = [
        mpatches.Patch(facecolor="#1f77b4", edgecolor="black", label="Aspect Token"),
        mpatches.Patch(facecolor="#ff7f0e", edgecolor="black", label="Context Token"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True)
    plt.tight_layout()
    _save_pdf_and_png(fig, save_path)
    return save_path


def plot_attention_text(
    example: AttentionExample,
    save_path: Path,
    *,
    figsize: tuple[float, float] = (12, 3),
) -> Path | None:
    """Save color-highlighted inline token text visualization."""
    import matplotlib.pyplot as plt

    _configure_paper_style()
    tokens, weights = filter_tokens_and_weights(example.tokens, example.weights)
    if not tokens:
        return None

    norm = normalize_weights(weights)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    ax.axis("off")
    cmap = plt.cm.YlOrRd
    aspect_tokens = set(example.aspect.lower().split())

    x_pos = 0.05
    y_pos = 0.5
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for token, weight in zip(tokens, norm):
        is_aspect = token.lower() in aspect_tokens
        bbox_props = {
            "boxstyle": "round,pad=0.3",
            "facecolor": cmap(weight),
            "edgecolor": "blue" if is_aspect else "none",
            "linewidth": 2 if is_aspect else 0,
            "alpha": 0.8,
        }
        artist = ax.text(x_pos, y_pos, token, fontsize=11, bbox=bbox_props, va="center")
        bbox_inches = artist.get_window_extent(renderer=renderer).transformed(fig.dpi_scale_trans.inverted())
        x_pos += bbox_inches.width / figsize[0] + 0.01
        if x_pos > 0.9:
            x_pos = 0.05
            y_pos -= 0.15

    ax.text(
        0.5,
        0.95,
        f'Attention Visualization (Aspect: "{example.aspect}", Predicted: {example.predicted_label})',
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        transform=ax.transAxes,
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", pad=0.05, aspect=30, shrink=0.6)
    cbar.set_label("Attention Weight", fontweight="bold")
    ax.text(0.5, 0.05, "Blue border indicates aspect term", ha="center", va="bottom", fontsize=9, style="italic", transform=ax.transAxes)
    plt.tight_layout()
    _save_pdf_and_png(fig, save_path)
    return save_path


def plot_attention_comparison(
    examples: Sequence[AttentionExample],
    save_path: Path,
    *,
    figsize: tuple[float, float] = (14, 6),
) -> Path | None:
    """Save stacked attention heatmaps comparing multiple aspects side by side."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    if not examples:
        return None

    _configure_paper_style()
    fig, axes = plt.subplots(len(examples), 1, figsize=figsize, dpi=300)
    if len(examples) == 1:
        axes = [axes]

    for idx, (ax, example) in enumerate(zip(axes, examples)):
        tokens, weights = filter_tokens_and_weights(example.tokens, example.weights)
        if not tokens:
            continue
        norm = np.array(normalize_weights(weights)).reshape(1, -1)
        im = ax.imshow(norm, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(np.arange(len(tokens)))
        ax.set_xticklabels(tokens if idx == len(examples) - 1 else [], rotation=45, ha="right")
        ax.set_yticks([])

        aspect_tokens = set(example.aspect.lower().split())
        for i, token in enumerate(tokens):
            if token.lower() in aspect_tokens:
                ax.add_patch(
                    Rectangle((i - 0.5, -0.5), 1, 1, fill=False, edgecolor="blue", linewidth=2, linestyle="--")
                )

        ax.set_title(
            f'Example {idx + 1}: Aspect="{example.aspect}", Predicted={example.predicted_label}',
            fontweight="bold",
            loc="left",
        )
        if idx == 0:
            cbar = plt.colorbar(im, ax=ax, orientation="vertical", pad=0.02, aspect=10)
            cbar.set_label("Attention Weight", rotation=270, labelpad=15)

    fig.suptitle("Attention Distribution Comparison Across Aspects", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    _save_pdf_and_png(fig, save_path)
    return save_path


def visualize_checkpoint(
    checkpoint_dir: Path | str,
    text: str,
    aspects: Sequence[str],
    output_dir: Path | str,
) -> list[AttentionExample]:
    """Run inference with a trained interactive_attention checkpoint and export plots."""
    import torch
    from transformers import AutoTokenizer

    ckpt = Path(checkpoint_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, model_cfg = load_saved_model(ckpt)
    if model_cfg.architecture != "interactive_attention":
        raise ValueError(
            f"Attention visualization requires architecture='interactive_attention', got {model_cfg.architecture!r}"
        )

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    results: list[AttentionExample] = []
    for idx, aspect in enumerate(aspects, start=1):
        encoded = tokenizer(text, aspect, return_tensors="pt", truncation=True, padding=True, max_length=512)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            logits, weights = model(**encoded, return_attention=True)

        pred_idx = int(torch.argmax(logits, dim=1).item())
        predicted_label = ID2LABEL[pred_idx].upper()
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"].squeeze(0).cpu().tolist())
        weight_list = weights.squeeze(0).cpu().tolist()

        example = AttentionExample(
            tokens=tokens,
            weights=weight_list,
            aspect=aspect,
            predicted_label=predicted_label,
        )
        results.append(example)

        slug = f"example_{idx}_{aspect.lower().replace(' ', '_')}"
        plot_attention_heatmap(example, out_dir / f"{slug}_heatmap.pdf")
        plot_attention_barplot(example, out_dir / f"{slug}_barplot.pdf")
        plot_attention_text(example, out_dir / f"{slug}_text.pdf")

    if len(results) > 1:
        plot_attention_comparison(results, out_dir / "attention_comparison.pdf")

    return results
