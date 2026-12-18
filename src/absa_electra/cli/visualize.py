"""CLI for generating attention visualizations from a saved checkpoint."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from absa_electra.visualization.attention import visualize_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="absa-visualize",
        description="Generate attention heatmaps, bar charts, and comparisons from a checkpoint.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to a saved interactive_attention checkpoint.")
    parser.add_argument("--text", type=str, required=True, help="Input review sentence.")
    parser.add_argument("--aspects", nargs="+", required=True, help="One or more aspect terms or categories to visualize.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/visualizations"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    examples = visualize_checkpoint(args.checkpoint, args.text, args.aspects, args.output_dir)
    for example in examples:
        print(f'Aspect "{example.aspect}" -> {example.predicted_label}')
    print(f"Saved figures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
