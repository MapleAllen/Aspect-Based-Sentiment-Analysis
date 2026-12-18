"""CLI for training and evaluating ABSA ELECTRA models."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from absa_electra.config import load_dataset_configs, load_training_bundle
from absa_electra.training.trainer import search_best_seed, train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="absa-train",
        description="Train and evaluate an ABSA ELECTRA classifier.",
    )
    parser.add_argument("--experiment", type=str, required=True, help="Dataset preset key in configs/datasets.yaml.")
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
    parser.add_argument("--training-config", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = load_dataset_configs(args.datasets_config)
    if args.experiment not in datasets:
        available = ", ".join(sorted(datasets))
        raise SystemExit(f"Unknown experiment '{args.experiment}'. Available: {available}")

    dataset_cfg = datasets[args.experiment]
    model_cfg, train_cfg = load_training_bundle(args.training_config)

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
            dataset_cfg,
            model_cfg,
            train_cfg,
            include_augmented=args.include_augmented,
        )
        print(
            f"Done in {train_seconds:.1f}s | acc={result.accuracy:.4f} | "
            f"weighted_f1={result.weighted_f1:.4f} | macro_f1={result.macro_f1:.4f} | "
            f"checkpoint={result.checkpoint_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
