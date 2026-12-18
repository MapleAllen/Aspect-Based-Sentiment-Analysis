"""Unit tests for CDA/ADA, elaboration caching, LLM settings, and EDU XML annotation."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from absa_electra.augmentation.cda_ada import augment_cda_ada
from absa_electra.augmentation.edu_segmenter import segment_xml_sentences
from absa_electra.augmentation.elaboration import augment_elaboration
from absa_electra.augmentation.llm_client import LLMSettings
from absa_electra.types import ABSASample


class FakeChatClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def complete(self, prompt: str, **kwargs: object) -> str | None:
        self.calls += 1
        return self._responses.pop(0) if self._responses else None


class FakeSegmenter:
    def segment(self, text: str) -> list[str]:
        return [part.strip() for part in text.split(",") if part.strip()]


class TestAugmentation(unittest.TestCase):
    def test_llm_settings_requires_env_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                LLMSettings.from_env()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-placeholder"}, clear=True):
            settings = LLMSettings.from_env()
            self.assertEqual(settings.api_key, "test-placeholder")
            self.assertEqual(settings.model, "deepseek-chat")

    def test_cda_ada_cada_for_atsa_and_acsa(self) -> None:
        atsa_sample = ABSASample("The screen is crisp.", "screen", "positive", "term", 4, 10)
        client = FakeChatClient(
            [
                "The screen looks very sharp.",  # CDA
                "display",  # ADA
                "The screen looks super clear.",  # CADA -> context
                "panel",  # CADA -> aspect
            ]
        )
        out = asyncio.run(
            augment_cda_ada([atsa_sample], client, mode="term", strategies=("CDA", "ADA", "CADA"))
        )
        self.assertEqual([s.augmentation_type for s in out], ["CDA", "ADA", "CADA"])
        self.assertEqual(out[0].target, "screen")
        self.assertEqual(out[1].target, "display")
        self.assertEqual(out[1].text[out[1].char_from : out[1].char_to], "display")
        self.assertEqual(out[2].target, "panel")
        self.assertEqual(out[2].text[out[2].char_from : out[2].char_to], "panel")

        acsa_sample = ABSASample("Service is great.", "service", "positive", "category")
        acsa_client = FakeChatClient(["The staff is attentive and helpful."])
        acsa_out = asyncio.run(augment_cda_ada([acsa_sample], acsa_client, mode="category", strategies=("CDA",)))
        self.assertEqual(len(acsa_out), 1)
        self.assertEqual(acsa_out[0].mode, "category")

    def test_elaboration_uses_md5_resume_cache(self) -> None:
        sample = ABSASample("Service is good.", "service", "positive", "category")
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "cache.json"
            client1 = FakeChatClient(["Service is good; the staff is very attentive."])
            first = asyncio.run(augment_elaboration([sample], client1, cache_path=cache_path))
            self.assertEqual(len(first), 1)
            self.assertEqual(client1.calls, 1)
            self.assertIn("the staff is very attentive.", first[0].text)

            # Second run with same cache skips already-processed sample.
            client2 = FakeChatClient(["should not be called"])
            second = asyncio.run(augment_elaboration([sample], client2, cache_path=cache_path))
            self.assertEqual(second, [])
            self.assertEqual(client2.calls, 0)

    def test_edu_segmenter_annotates_xml(self) -> None:
        xml_in = (
            "<sentences><sentence id='1'><text>Great food, slow service.</text>"
            "<aspectTerms><aspectTerm term='food' polarity='positive' from='6' to='10'/></aspectTerms>"
            "</sentence></sentences>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.xml"
            dst = Path(tmp) / "out.xml"
            src.write_text(xml_in, encoding="utf-8")

            segment_xml_sentences(src, dst, FakeSegmenter(), mode="term")
            root = ET.parse(dst).getroot()
            edus = [e.text for e in root.findall("./sentence/edus/edu")]
            self.assertEqual(edus, ["Great food", "slow service."])
            self.assertEqual(len(root.findall("./sentence/aspectTerms/aspectTerm")), 1)


if __name__ == "__main__":
    unittest.main()
