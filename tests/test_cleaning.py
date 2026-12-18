"""Unit tests for XML cleaning, offset correction, and deterministic splitting."""

from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from absa_electra.data.cleaning import (
    clean_atsa_xml,
    correct_aspect_offsets,
    split_xml_file,
)
from absa_electra.data.parsers import parse_atsa_xml

SAMPLE_XML = """<?xml version="1.0" encoding="utf-8"?>
<sentences>
  <sentence id="1">
    <text>The battery and the screen are good, though battery drains under load.</text>
    <aspectTerms>
      <aspectTerm term="battery" polarity="positive" from="0" to="7"/>
      <aspectTerm term="battery" polarity="negative" from="40" to="47"/>
      <aspectTerm term="screen" polarity="conflict" from="20" to="26"/>
    </aspectTerms>
    <aspectCategories>
      <aspectCategory category="hardware" polarity="positive"/>
    </aspectCategories>
  </sentence>
  <sentence id="2">
    <text>Only conflict term here.</text>
    <aspectTerms>
      <aspectTerm term="term" polarity="conflict" from="14" to="18"/>
    </aspectTerms>
  </sentence>
  <sentence id="3">
    <text>Keyboard feels crisp.</text>
    <aspectTerms>
      <aspectTerm term="Keyboard" polarity="positive" from="0" to="8"/>
    </aspectTerms>
  </sentence>
</sentences>
"""


class TestCleaningAndSplitting(unittest.TestCase):
    def test_clean_removes_conflict_categories_and_empty_sentences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw.xml"
            dst = Path(tmp) / "cleaned.xml"
            src.write_text(SAMPLE_XML, encoding="utf-8")

            clean_atsa_xml(src, dst)
            root = ET.parse(dst).getroot()
            sentences = root.findall("sentence")

            self.assertEqual([s.get("id") for s in sentences], ["1", "3"])
            self.assertIsNone(sentences[0].find("aspectCategories"))
            terms = [t.get("term") for t in sentences[0].findall("./aspectTerms/aspectTerm")]
            self.assertEqual(terms, ["battery", "battery"])

    def test_correct_offsets_picks_closest_occurrence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw.xml"
            dst = Path(tmp) / "fixed.xml"
            src.write_text(SAMPLE_XML, encoding="utf-8")

            report = correct_aspect_offsets(src, dst)
            self.assertEqual(report.missing, 0)
            self.assertEqual(report.corrected, 5)

            parsed = parse_atsa_xml(dst)
            battery_spans = [(s.char_from, s.char_to) for s in parsed if s.target == "battery"]
            self.assertEqual(battery_spans, [(4, 11), (44, 51)])

    def test_split_xml_is_deterministic_and_preserves_total(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.xml"
            src.write_text(SAMPLE_XML, encoding="utf-8")
            tr1, va1 = Path(tmp) / "tr1.xml", Path(tmp) / "va1.xml"
            tr2, va2 = Path(tmp) / "tr2.xml", Path(tmp) / "va2.xml"

            r1 = split_xml_file(src, tr1, va1, val_ratio=0.33, seed=42)
            r2 = split_xml_file(src, tr2, va2, val_ratio=0.33, seed=42)

            self.assertEqual(r1.total, 3)
            self.assertEqual(r1.train_count + r1.val_count, 3)
            self.assertEqual(tr1.read_text(encoding="utf-8"), tr2.read_text(encoding="utf-8"))
            self.assertEqual(va1.read_text(encoding="utf-8"), va2.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
