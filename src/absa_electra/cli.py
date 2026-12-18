"""Unified command-line entrypoints for ABSA-ELECTRA."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from absa_electra.augmentation import (
    PERSONA_PROMPTS,
    LLMClient,
    LLMSettings,
    augment_cda_ada,
    augment_elaboration,
)
from absa_electra.config import load_dataset_configs, load_training_bundle
from absa_electra.data import (
    clean_atsa_xml,
    correct_aspect_offsets,
    parse_xml_samples,
    sanitize_xml_file,
    split_xml_file,
    write_acsa_xml,
    write_atsa_xml,
)
from absa_electra.trainer import search_best_seed, train_and_evaluate
from absa_electra.visualization import visualize_checkpoint


def build_preprocess_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="absa-preprocess",
        description="Preprocess SemEval14 and MAMS XML files for ABSA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    clean_p = sub.add_parser("clean", help="Remove conflict terms, categories, and empty sentences.")
    clean_p.add_argument("--input", type=Path, required=True)
    clean_p.add_argument("--output", type=Path, required=True)
    clean_p.add_argument("--keep-categories", action="store_true")
    clean_p.add_argument("--keep-empty-sentences", action="store_true")

    offset_p = sub.add_parser("fix-offsets", help="Recompute from/to offsets for aspect terms.")
    offset_p.add_argument("--input", type=Path, required=True)
    offset_p.add_argument("--output", type=Path, required=True)

    split_p = sub.add_parser("split", help="Split an XML file into train and validation XML files.")
    split_p.add_argument("--input", type=Path, required=True)
    split_p.add_argument("--train-output", type=Path, required=True)
    split_p.add_argument("--val-output", type=Path, required=True)
    split_p.add_argument("--val-ratio", type=float, default=0.2)
    split_p.add_argument("--seed", type=int, default=42)

    sanitize_p = sub.add_parser("sanitize", help="Escape illegal characters in an XML file.")
    sanitize_p.add_argument("--input", type=Path, required=True)
    sanitize_p.add_argument("--output", type=Path, default=None)
    return parser


def build_augment_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="absa-augment",
        description="Run LLM data augmentation (CDA/ADA or elaboration).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cda_p = sub.add_parser("cda-ada", help="Run CDA, ADA, and/or CADA augmentation.")
    cda_p.add_argument("--input", type=Path, required=True)
    cda_p.add_argument("--output-dir", type=Path, required=True)
    cda_p.add_argument("--mode", choices=["term", "category"], required=True)
    cda_p.add_argument("--strategies", nargs="+", choices=["CDA", "ADA", "CADA"], default=["CDA"])
    cda_p.add_argument("--max-concurrency", type=int, default=50)
    cda_p.add_argument("--base-url", type=str, default=None)
    cda_p.add_argument("--model", type=str, default=None)

    elab_p = sub.add_parser("elaborate", help="Generate semicolon-elaborated samples with MD5 resume cache.")
    elab_p.add_argument("--input", type=Path, required=True)
    elab_p.add_argument("--output", type=Path, required=True)
    elab_p.add_argument("--mode", choices=["term", "category"], required=True)
    elab_p.add_argument("--persona", choices=sorted(PERSONA_PROMPTS), default="expert")
    elab_p.add_argument("--cache", type=Path, default=None)
    elab_p.add_argument("--max-samples", type=int, default=None)
    elab_p.add_argument("--max-concurrency", type=int, default=50)
    elab_p.add_argument("--base-url", type=str, default=None)
    elab_p.add_argument("--model", type=str, default=None)
    return parser


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="absa-train",
        description="Train and evaluate an ABSA ELECTRA classifier.",
    )
    parser.add_argument("--experiment", type=str, required=True, help="Dataset preset key in configs/datasets.yaml.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a model/training YAML config (for example configs/experiments/electra_bilstm.yaml).",
    )
    parser.add_argument(
        "--arch",
        choices=["baseline", "birnn", "interactive_attention"],
        default=None,
        help="Model architecture override.",
    )
    parser.add_argument("--backbone", type=str, default=None, help="Hugging Face model name override.")
    parser.add_argument("--rnn-type", choices=["lstm", "gru"], default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--include-augmented", action="store_true", help="Include DeepSeek augmented training files.")
    parser.add_argument("--search-seed", action="store_true", help="Search seeds until target accuracy is reached.")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--max-trials", type=int, default=50)
    parser.add_argument("--target-acc", type=float, default=0.82)
    parser.add_argument("--datasets-config", type=Path, default=None)
    return parser


def build_visualize_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="absa-visualize",
        description="Generate attention heatmaps, bar charts, and comparisons from a checkpoint.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Saved interactive_attention checkpoint dir.")
    parser.add_argument("--text", type=str, required=True, help="Input review sentence.")
    parser.add_argument("--aspects", nargs="+", required=True, help="Aspect terms or categories to visualize.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/visualizations"))
    return parser


def preprocess_main(argv: Sequence[str] | None = None) -> int:
    args = build_preprocess_parser().parse_args(argv)
    if args.command == "clean":
        out = clean_atsa_xml(
            args.input,
            args.output,
            remove_categories=not args.keep_categories,
            drop_empty_sentences=not args.keep_empty_sentences,
        )
        print(f"Cleaned XML written to {out}")
    elif args.command == "fix-offsets":
        report = correct_aspect_offsets(args.input, args.output)
        print(f"Corrected {report.corrected} terms ({report.missing} missing) -> {report.output_path}")
    elif args.command == "split":
        report = split_xml_file(
            args.input, args.train_output, args.val_output, val_ratio=args.val_ratio, seed=args.seed
        )
        print(
            f"Split {report.total} sentences -> train: {report.train_count} ({report.train_path}), "
            f"val: {report.val_count} ({report.val_path})"
        )
    elif args.command == "sanitize":
        out = sanitize_xml_file(args.input, args.output)
        print(f"Sanitized XML written to {out}")
    return 0


def _write_samples(samples: list, output_path: Path, mode: str) -> Path:
    return write_atsa_xml(samples, output_path) if mode == "term" else write_acsa_xml(samples, output_path)


def augment_main(argv: Sequence[str] | None = None) -> int:
    args = build_augment_parser().parse_args(argv)
    if os.name == "nt" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    settings = LLMSettings.from_env(base_url=args.base_url, model=args.model)
    client = LLMClient(settings)
    source = parse_xml_samples(args.input, args.mode)

    if args.command == "cda-ada":
        augmented = asyncio.run(
            augment_cda_ada(
                source,
                client,
                mode=args.mode,
                strategies=args.strategies,
                max_concurrency=args.max_concurrency,
            )
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for strategy in args.strategies:
            subset = [s for s in augmented if s.augmentation_type == strategy]
            if subset:
                _write_samples(subset, args.output_dir / f"augmented_{strategy}.xml", args.mode)
        if augmented:
            _write_samples(augmented, args.output_dir / "augmented_all.xml", args.mode)
            _write_samples(source + augmented, args.output_dir / "combined_all.xml", args.mode)
        print(f"Generated {len(augmented)} augmented samples in {args.output_dir}")
    elif args.command == "elaborate":
        augmented = asyncio.run(
            augment_elaboration(
                source,
                client,
                persona=args.persona,
                cache_path=args.cache,
                max_samples=args.max_samples,
                max_concurrency=args.max_concurrency,
            )
        )
        if augmented:
            _write_samples(augmented, args.output, args.mode)
        print(f"Generated {len(augmented)} elaborated samples -> {args.output}")
    return 0


def train_main(argv: Sequence[str] | None = None) -> int:
    args = build_train_parser().parse_args(argv)
    datasets = load_dataset_configs(args.datasets_config)
    if args.experiment not in datasets:
        available = ", ".join(sorted(datasets))
        raise SystemExit(f"Unknown experiment '{args.experiment}'. Available: {available}")

    dataset_cfg = datasets[args.experiment]
    model_cfg, train_cfg = load_training_bundle(args.config)

    model_cfg = replace(
        model_cfg,
        architecture=args.arch or model_cfg.architecture,
        backbone=args.backbone or model_cfg.backbone,
        rnn_type=args.rnn_type or model_cfg.rnn_type,
        dropout=args.dropout if args.dropout is not None else model_cfg.dropout,
    )
    train_cfg = replace(
        train_cfg,
        seed=args.seed if args.seed is not None else train_cfg.seed,
        num_train_epochs=args.epochs if args.epochs is not None else train_cfg.num_train_epochs,
        learning_rate=args.lr if args.lr is not None else train_cfg.learning_rate,
        train_batch_size=args.batch_size if args.batch_size is not None else train_cfg.train_batch_size,
    )

    if args.search_seed:
        best_seed, result = search_best_seed(
            dataset_cfg,
            model_cfg,
            train_cfg,
            start_seed=args.start_seed,
            max_trials=args.max_trials,
            target_accuracy=args.target_acc,
            include_augmented=args.include_augmented,
        )
        print(
            f"Best seed={best_seed} | acc={result.accuracy:.4f} | "
            f"weighted_f1={result.weighted_f1:.4f} | macro_f1={result.macro_f1:.4f} | "
            f"checkpoint={result.checkpoint_dir}"
        )
    else:
        result, train_seconds = train_and_evaluate(
            dataset_cfg, model_cfg, train_cfg, include_augmented=args.include_augmented
        )
        print(
            f"Done in {train_seconds:.1f}s | acc={result.accuracy:.4f} | "
            f"weighted_f1={result.weighted_f1:.4f} | macro_f1={result.macro_f1:.4f} | "
            f"checkpoint={result.checkpoint_dir}"
        )
    return 0


def visualize_main(argv: Sequence[str] | None = None) -> int:
    args = build_visualize_parser().parse_args(argv)
    examples = visualize_checkpoint(args.checkpoint, args.text, args.aspects, args.output_dir)
    for example in examples:
        print(f'Aspect "{example.aspect}" -> {example.predicted_label}')
    print(f"Saved figures to {args.output_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Top-level `absa` CLI dispatching to preprocess, augment, train, or visualize."""
    import sys

    tokens = list(sys.argv[1:] if argv is None else argv)
    dispatch = {
        "preprocess": preprocess_main,
        "augment": augment_main,
        "train": train_main,
        "visualize": visualize_main,
    }
    if not tokens or tokens[0] in ("-h", "--help"):
        print("usage: absa {preprocess,augment,train,visualize} [args ...]")
        return 0
    tool, rest = tokens[0], tokens[1:]
    if tool not in dispatch:
        raise SystemExit(f"Unknown subcommand {tool!r}. Choose from: {', '.join(dispatch)}")
    return dispatch[tool](rest)


if __name__ == "__main__":
    raise SystemExit(main())
