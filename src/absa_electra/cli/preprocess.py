"""CLI for XML cleaning, offset correction, splitting, and sanitization."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from absa_electra.data.cleaning import (
    clean_atsa_xml,
    correct_aspect_offsets,
    split_xml_file,
)
from absa_electra.data.parsers import sanitize_xml_file


def build_parser() -> argparse.ArgumentParser:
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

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
            args.input,
            args.train_output,
            args.val_output,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        print(
            f"Split {report.total} sentences -> train: {report.train_count} ({report.train_path}), "
            f"val: {report.val_count} ({report.val_path})"
        )
    elif args.command == "sanitize":
        out = sanitize_xml_file(args.input, args.output)
        print(f"Sanitized XML written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
