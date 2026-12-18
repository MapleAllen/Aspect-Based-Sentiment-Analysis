"""Unified XML parsers, writers, and sanitizer for SemEval14 and MAMS datasets."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from absa_electra.types import VALID_POLARITIES, ABSASample, Polarity, TaskMode


def escape_xml_text(text: str) -> str:
    """Escape illegal XML characters and strip control characters."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"&(?![a-zA-Z0-9#]+;)", "&amp;", text)
    return "".join(ch for ch in text if ord(ch) >= 32 or ch in "\t\n\r")


def sanitize_xml_file(src_path: Path, dst_path: Path | None = None) -> Path:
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
            attrs: dict[str, str] = {
                "term": sample.target,
                "polarity": sample.polarity,
            }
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
            attrs: dict[str, str] = {
                "category": sample.target,
                "polarity": sample.polarity,
            }
            if sample.augmentation_type:
                attrs["augmentation_type"] = sample.augmentation_type
            ET.SubElement(cats_node, "aspectCategory", attrs)

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out
