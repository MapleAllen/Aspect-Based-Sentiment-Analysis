"""CLI for LLM data augmentation (CDA/ADA, elaboration) and optional EDU segmentation."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

from absa_electra.augmentation.cda_ada import augment_cda_ada
from absa_electra.augmentation.edu_segmenter import SegBotSegmenter, segment_xml_sentences
from absa_electra.augmentation.elaboration import PERSONA_PROMPTS, augment_elaboration
from absa_electra.augmentation.llm_client import LLMClient, LLMSettings
from absa_electra.data.parsers import parse_xml_samples, write_acsa_xml, write_atsa_xml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="absa-augment",
        description="Run LLM data augmentation or optional SegBot EDU segmentation.",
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

    edu_p = sub.add_parser("segment-edu", help="Segment XML sentences into EDUs using external SegBot.")
    edu_p.add_argument("--input", type=Path, required=True)
    edu_p.add_argument("--output", type=Path, required=True)
    edu_p.add_argument("--mode", choices=["term", "category"], required=True)
    edu_p.add_argument("--segbot-dir", type=Path, default=Path("segbot_tool"))
    edu_p.add_argument("--model-path", type=Path, default=None)
    edu_p.add_argument("--vocab-path", type=Path, default=None)

    return parser


def _write_samples(samples: list, output_path: Path, mode: str) -> Path:
    return write_atsa_xml(samples, output_path) if mode == "term" else write_acsa_xml(samples, output_path)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if os.name == "nt" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    if args.command == "cda-ada":
        settings = LLMSettings.from_env(base_url=args.base_url, model=args.model)
        client = LLMClient(settings)
        source = parse_xml_samples(args.input, args.mode)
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
        settings = LLMSettings.from_env(base_url=args.base_url, model=args.model)
        client = LLMClient(settings)
        source = parse_xml_samples(args.input, args.mode)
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
    elif args.command == "segment-edu":
        model_path = args.model_path or (args.segbot_dir / "models" / "trained_model.torchsave")
        vocab_path = args.vocab_path or (args.segbot_dir / "models" / "all_vocabulary.pickle")
        segmenter = SegBotSegmenter(args.segbot_dir, model_path, vocab_path)
        out = segment_xml_sentences(args.input, args.output, segmenter, mode=args.mode)
        print(f"EDU-segmented XML written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
