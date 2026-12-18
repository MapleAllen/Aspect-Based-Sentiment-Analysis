"""XML parsing, cleaning, offset correction, splitting, and Hugging Face dataset loading."""

from __future__ import annotations

import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from absa_electra.config import LABEL2ID, VALID_POLARITIES, ABSASample, DatasetConfig, Polarity, TaskMode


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


@dataclass(frozen=True, slots=True)
class LoadedSplits:
    """Train, validation, and test splits for one experiment."""

    train: list[ABSASample]
    val: list[ABSASample]
    test: list[ABSASample]


def escape_xml_text(text: str) -> str:
    """Escape illegal XML characters and strip control characters."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"&(?![a-zA-Z0-9#]+;)", "&amp;", text)
    return "".join(ch for ch in text if ord(ch) >= 32 or ch in "\t\n\r")


def sanitize_xml_file(src_path: Path | str, dst_path: Path | str | None = None) -> Path:
    """Repair and escape an XML file (useful for LLM-generated XML outputs)."""
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(src)

    try:
        tree = ET.parse(src)
        root = tree.getroot()
    except ET.ParseError:
        from lxml import etree

        parser = etree.XMLParser(recover=True, encoding="utf-8")
        tree = etree.parse(str(src), parser)
        root = tree.getroot()

    for elem in root.iter():
        if elem.text:
            elem.text = escape_xml_text(elem.text)
        if elem.tail:
            elem.tail = escape_xml_text(elem.tail)

    out = Path(dst_path) if dst_path else src.with_suffix(".clean.xml")
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out), encoding="utf-8", xml_declaration=True)
    return out


def _normalize_polarity(raw: str | None) -> Polarity | None:
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered in VALID_POLARITIES:
        return lowered  # type: ignore[return-value]
    return None


def _parse_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def parse_atsa_xml(xml_path: Path | str) -> list[ABSASample]:
    """Parse SemEval14 or MAMS XML files for Aspect Term Sentiment Analysis (ATSA)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    samples: list[ABSASample] = []

    for sentence in root.findall("sentence"):
        text_elem = sentence.find("text")
        if text_elem is None or not text_elem.text:
            continue
        text = text_elem.text
        terms_elem = sentence.find("aspectTerms")
        if terms_elem is None:
            continue
        for term_elem in terms_elem.findall("aspectTerm"):
            term = term_elem.get("term")
            polarity = _normalize_polarity(term_elem.get("polarity"))
            if not term or polarity is None:
                continue
            samples.append(
                ABSASample(
                    text=text,
                    target=term,
                    polarity=polarity,
                    mode="term",
                    char_from=_parse_int(term_elem.get("from")),
                    char_to=_parse_int(term_elem.get("to")),
                    augmentation_type=term_elem.get("augmentation_type"),
                )
            )
    return samples


def parse_acsa_xml(xml_path: Path | str) -> list[ABSASample]:
    """Parse SemEval14 or MAMS XML files for Aspect Category Sentiment Analysis (ACSA)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    samples: list[ABSASample] = []

    for sentence in root.findall("sentence"):
        text_elem = sentence.find("text")
        if text_elem is None or not text_elem.text:
            continue
        text = text_elem.text
        cats_elem = sentence.find("aspectCategories")
        if cats_elem is None:
            continue
        for cat_elem in cats_elem.findall("aspectCategory"):
            category = cat_elem.get("category")
            polarity = _normalize_polarity(cat_elem.get("polarity"))
            if not category or polarity is None:
                continue
            samples.append(
                ABSASample(
                    text=text,
                    target=category,
                    polarity=polarity,
                    mode="category",
                    augmentation_type=cat_elem.get("augmentation_type"),
                )
            )
    return samples


def parse_xml_samples(xml_path: Path | str, mode: TaskMode) -> list[ABSASample]:
    """Dispatch XML parsing by task mode ('term' or 'category')."""
    if mode == "term":
        return parse_atsa_xml(xml_path)
    if mode == "category":
        return parse_acsa_xml(xml_path)
    raise ValueError(f"Unsupported task mode: {mode!r}")


def write_atsa_xml(samples: list[ABSASample], output_path: Path | str) -> Path:
    """Write ATSA samples grouped by sentence text into SemEval/MAMS XML format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[ABSASample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.text].append(sample)

    root = ET.Element("sentences")
    for idx, (text, group) in enumerate(grouped.items(), start=1):
        sentence_node = ET.SubElement(root, "sentence", id=str(idx))
        text_node = ET.SubElement(sentence_node, "text")
        text_node.text = text
        terms_node = ET.SubElement(sentence_node, "aspectTerms")
        for sample in group:
            attrs: dict[str, str] = {"term": sample.target, "polarity": sample.polarity}
            if sample.char_from is not None:
                attrs["from"] = str(sample.char_from)
            if sample.char_to is not None:
                attrs["to"] = str(sample.char_to)
            if sample.augmentation_type:
                attrs["augmentation_type"] = sample.augmentation_type
            ET.SubElement(terms_node, "aspectTerm", attrs)

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def write_acsa_xml(samples: list[ABSASample], output_path: Path | str) -> Path:
    """Write ACSA samples grouped by sentence text into SemEval/MAMS XML format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[ABSASample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.text].append(sample)

    root = ET.Element("sentences")
    for idx, (text, group) in enumerate(grouped.items(), start=1):
        sentence_node = ET.SubElement(root, "sentence", id=str(idx))
        text_node = ET.SubElement(sentence_node, "text")
        text_node.text = text
        cats_node = ET.SubElement(sentence_node, "aspectCategories")
        for sample in group:
            attrs: dict[str, str] = {"category": sample.target, "polarity": sample.polarity}
            if sample.augmentation_type:
                attrs["augmentation_type"] = sample.augmentation_type
            ET.SubElement(cats_node, "aspectCategory", attrs)

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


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
            term_elem.set("from", str(new_from))
            term_elem.set("to", str(new_from + len(term)))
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
    val_indices = set(indices[: max(1, round(len(samples) * val_ratio))])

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


def _load_file(path: Path, mode: TaskMode, *, sanitize_deepseek: bool = True) -> list[ABSASample]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    file_to_parse = sanitize_xml_file(path) if (sanitize_deepseek and "deepseek" in path.name.lower()) else path
    return parse_xml_samples(file_to_parse, mode)


def _stratified_split(
    samples: list[ABSASample],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[ABSASample], list[ABSASample]]:
    from sklearn.model_selection import train_test_split

    labels = [s.polarity for s in samples]
    try:
        train_part, val_part = train_test_split(samples, test_size=val_ratio, random_state=seed, stratify=labels)
    except ValueError:
        train_part, val_part = train_test_split(samples, test_size=val_ratio, random_state=seed)
    return list(train_part), list(val_part)


def load_dataset_splits(
    config: DatasetConfig,
    *,
    include_augmented: bool = False,
    val_ratio: float = 0.2,
    split_seed: int = 42,
) -> LoadedSplits:
    """Load train, validation, and test splits according to DatasetConfig."""
    train_files = list(config.train_files)
    if include_augmented:
        train_files.extend(config.augmented_train_files)

    train_samples: list[ABSASample] = []
    val_samples: list[ABSASample] = []

    primary = config.primary_train_file_for_val_split
    if primary is not None and not config.val_files:
        primary_train, primary_val = _stratified_split(
            _load_file(primary, config.mode), val_ratio=val_ratio, seed=split_seed
        )
        train_samples.extend(primary_train)
        val_samples.extend(primary_val)
        remaining_train_files = [p for p in train_files if p != primary]
    else:
        remaining_train_files = train_files

    for path in remaining_train_files:
        train_samples.extend(_load_file(path, config.mode))
    for path in config.val_files:
        val_samples.extend(_load_file(path, config.mode))

    if not val_samples and train_samples:
        train_samples, val_samples = _stratified_split(train_samples, val_ratio=val_ratio, seed=split_seed)

    test_samples = [s for path in config.test_files for s in _load_file(path, config.mode)]
    if not train_samples or not test_samples:
        raise ValueError(f"Dataset '{config.name}' has empty train or test split.")

    return LoadedSplits(train=train_samples, val=val_samples, test=test_samples)


def to_hf_dataset(samples: list[ABSASample], tokenizer: Any, *, max_length: int = 128) -> Any:
    """Convert ABSASamples into a tokenized Hugging Face Dataset with token_type_ids."""
    from datasets import Dataset

    dataset = Dataset.from_dict(
        {
            "text": [s.text for s in samples],
            "target": [s.target for s in samples],
            "labels": [LABEL2ID[s.polarity] for s in samples],
        }
    )

    def _tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            batch["target"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        if "token_type_ids" not in encoded:
            raise ValueError("Tokenizer did not return token_type_ids required for aspect masking.")
        return encoded

    return dataset.map(_tokenize, batched=True)
