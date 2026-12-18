"""XML cleaning, offset correction, and deterministic train/val splitting."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class OffsetReport:
    """Summary of aspect term character offset corrections."""

    corrected: int
    missing: int
    output_path: Path


@dataclass(frozen=True, slots=True)
class SplitReport:
    """Summary of an XML train/validation split."""

    total: int
    train_count: int
    val_count: int
    train_path: Path
    val_path: Path


def clean_atsa_xml(
    input_path: Path | str,
    output_path: Path | str,
    *,
    remove_categories: bool = True,
    drop_empty_sentences: bool = True,
) -> Path:
    """Remove conflict aspect terms, optional aspectCategories, and empty sentences."""
    src = Path(input_path)
    dst = Path(output_path)
    tree = ET.parse(src)
    root = tree.getroot()

    for sentence in list(root.findall("sentence")):
        if remove_categories:
            for cats in list(sentence.findall("aspectCategories")):
                sentence.remove(cats)

        terms_node = sentence.find("aspectTerms")
        if terms_node is not None:
            for term in list(terms_node.findall("aspectTerm")):
                if (term.get("polarity") or "").strip().lower() == "conflict":
                    terms_node.remove(term)
            if len(terms_node) == 0:
                sentence.remove(terms_node)

        if drop_empty_sentences and sentence.find("aspectTerms") is None:
            root.remove(sentence)

    dst.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return dst


def drop_sentences_without_aspect_terms(input_path: Path | str, output_path: Path | str) -> Path:
    """Remove any <sentence> element that has no <aspectTerms> children."""
    return clean_atsa_xml(
        input_path,
        output_path,
        remove_categories=False,
        drop_empty_sentences=True,
    )


def _find_all_indices(text: str, term: str) -> list[int]:
    indices: list[int] = []
    start = 0
    while True:
        idx = text.find(term, start)
        if idx == -1:
            break
        indices.append(idx)
        start = idx + 1
    return indices


def correct_aspect_offsets(input_path: Path | str, output_path: Path | str) -> OffsetReport:
    """Recompute from/to character offsets for each <aspectTerm> closest to its original index."""
    src = Path(input_path)
    dst = Path(output_path)
    tree = ET.parse(src)
    root = tree.getroot()

    corrected = 0
    missing = 0

    for sentence in root.findall("sentence"):
        text_elem = sentence.find("text")
        terms_elem = sentence.find("aspectTerms")
        if text_elem is None or text_elem.text is None or terms_elem is None:
            continue
        text = text_elem.text.strip()

        for term_elem in terms_elem.findall("aspectTerm"):
            term = term_elem.get("term")
            if not term:
                continue
            try:
                original_from = int(term_elem.get("from", "0"))
            except ValueError:
                original_from = 0

            indices = _find_all_indices(text, term)
            if not indices:
                missing += 1
                continue

            new_from = min(indices, key=lambda idx: abs(idx - original_from))
            new_to = new_from + len(term)
            term_elem.set("from", str(new_from))
            term_elem.set("to", str(new_to))
            corrected += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return OffsetReport(corrected=corrected, missing=missing, output_path=dst)


def split_xml_file(
    input_path: Path | str,
    train_output_path: Path | str,
    val_output_path: Path | str,
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> SplitReport:
    """Deterministically split top-level XML <sentence> elements into train and validation XMLs."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    src = Path(input_path)
    train_out = Path(train_output_path)
    val_out = Path(val_output_path)

    tree = ET.parse(src)
    root = tree.getroot()
    samples = list(root)
    if not samples:
        raise ValueError(f"No child elements found under <{root.tag}> in {src}")

    indices = list(range(len(samples)))
    random.Random(seed).shuffle(indices)
    val_size = max(1, round(len(samples) * val_ratio))
    val_indices = set(indices[:val_size])

    train_samples = [el for i, el in enumerate(samples) if i not in val_indices]
    val_samples = [el for i, el in enumerate(samples) if i in val_indices]

    train_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)

    train_root = ET.Element(root.tag, root.attrib)
    train_root.extend(train_samples)
    ET.ElementTree(train_root).write(train_out, encoding="utf-8", xml_declaration=True)

    val_root = ET.Element(root.tag, root.attrib)
    val_root.extend(val_samples)
    ET.ElementTree(val_root).write(val_out, encoding="utf-8", xml_declaration=True)

    return SplitReport(
        total=len(samples),
        train_count=len(train_samples),
        val_count=len(val_samples),
        train_path=train_out,
        val_path=val_out,
    )
