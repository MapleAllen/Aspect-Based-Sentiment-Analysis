"""Characterization tests pinning exact sample counts against real SemEval and MAMS XML files."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from absa_electra.config import find_repo_root, load_dataset_configs
from absa_electra.data.parsers import (
    escape_xml_text,
    parse_acsa_xml,
    parse_atsa_xml,
    parse_xml_samples,
    sanitize_xml_file,
    write_acsa_xml,
    write_atsa_xml,
)
from absa_electra.types import ABSASample


class TestDatasetCharacterization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_repo_root()
        cls.datasets = load_dataset_configs(repo_root=cls.root)

    def _counts(self, samples: list[ABSASample]) -> tuple[int, dict[str, int]]:
        pols = Counter(s.polarity for s in samples)
        return len(samples), dict(sorted(pols.items()))

    def test_semeval14_laptop_counts_match_baseline(self) -> None:
        cfg = self.datasets["semeval14_laptop"]
        raw_train = parse_atsa_xml(self.root / "data/raw/semeval14/laptop/Laptop_Train_v2.xml")
        self.assertEqual(self._counts(raw_train), (2313, {"negative": 866, "neutral": 460, "positive": 987}))

        train_0 = parse_xml_samples(cfg.train_files[0], cfg.mode)
        val_0 = parse_xml_samples(cfg.val_files[0], cfg.mode)
        test = parse_xml_samples(cfg.test_files[0], cfg.mode)

        self.assertEqual(self._counts(train_0), (1842, {"negative": 704, "neutral": 361, "positive": 777}))
        self.assertEqual(self._counts(val_0), (471, {"negative": 162, "neutral": 99, "positive": 210}))
        self.assertEqual(self._counts(test), (638, {"negative": 128, "neutral": 169, "positive": 341}))

    def test_semeval14_restaurant_atsa_and_acsa_counts_match_baseline(self) -> None:
        atsa_cfg = self.datasets["semeval14_restaurant_atsa"]
        acsa_cfg = self.datasets["semeval14_restaurant_acsa"]

        self.assertEqual(
            self._counts(parse_xml_samples(atsa_cfg.train_files[0], "term")),
            (2862, {"negative": 646, "neutral": 497, "positive": 1719}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(atsa_cfg.val_files[0], "term")),
            (740, {"negative": 159, "neutral": 136, "positive": 445}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(atsa_cfg.test_files[0], "term")),
            (1120, {"negative": 196, "neutral": 196, "positive": 728}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(acsa_cfg.train_files[0], "category")),
            (3518, {"negative": 839, "neutral": 500, "positive": 2179}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(acsa_cfg.test_files[0], "category")),
            (973, {"negative": 222, "neutral": 94, "positive": 657}),
        )

    def test_mams_counts_match_baseline(self) -> None:
        atsa_cfg = self.datasets["mams_atsa"]
        acsa_cfg = self.datasets["mams_acsa"]

        self.assertEqual(
            self._counts(parse_xml_samples(atsa_cfg.train_files[0], "term")),
            (11186, {"negative": 2764, "neutral": 5042, "positive": 3380}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(atsa_cfg.val_files[0], "term")),
            (1332, {"negative": 325, "neutral": 604, "positive": 403}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(atsa_cfg.test_files[0], "term")),
            (1336, {"negative": 329, "neutral": 607, "positive": 400}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(acsa_cfg.train_files[0], "category")),
            (7090, {"negative": 2084, "neutral": 3077, "positive": 1929}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(acsa_cfg.val_files[0], "category")),
            (888, {"negative": 259, "neutral": 388, "positive": 241}),
        )
        self.assertEqual(
            self._counts(parse_xml_samples(acsa_cfg.test_files[0], "category")),
            (901, {"negative": 263, "neutral": 393, "positive": 245}),
        )

    def test_xml_roundtrip_and_sanitization(self) -> None:
        atsa_samples = [
            ABSASample("The screen is bright.", "screen", "positive", "term", 4, 10, "CDA"),
            ABSASample("The screen is bright.", "bright", "neutral", "term", 14, 20, "original"),
        ]
        acsa_samples = [
            ABSASample("Great pasta and quick service.", "food", "positive", "category", augmentation_type="CDA"),
            ABSASample("Great pasta and quick service.", "service", "positive", "category"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            atsa_path = write_atsa_xml(atsa_samples, Path(tmp) / "atsa.xml")
            acsa_path = write_acsa_xml(acsa_samples, Path(tmp) / "acsa.xml")
            self.assertEqual(parse_atsa_xml(atsa_path), atsa_samples)
            self.assertEqual(parse_acsa_xml(acsa_path), acsa_samples)

            clean_path = sanitize_xml_file(atsa_path, Path(tmp) / "sanitized.xml")
            self.assertTrue(clean_path.is_file())
            self.assertEqual(len(parse_atsa_xml(clean_path)), 2)

        self.assertEqual(escape_xml_text("a & b < c > d\x00"), "a &amp; b &lt; c &gt; d")


if __name__ == "__main__":
    unittest.main()
