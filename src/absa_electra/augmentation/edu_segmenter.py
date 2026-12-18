"""Optional Elementary Discourse Unit (EDU) segmentation powered by external SegBot.

SegBot model weights and source code are not bundled in this repository.
Place the external `segbot_tool` package and its checkpoint/vocabulary files
under the path passed to `--segbot-dir` before invoking this module.
"""

from __future__ import annotations

import pickle
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from absa_electra.types import TaskMode


class SegBotSegmenter:
    """Thin wrapper around an external SegBot PointerNetworks checkpoint."""

    def __init__(self, segbot_dir: Path, model_path: Path, vocab_path: Path) -> None:
        import torch

        if not segbot_dir.exists():
            raise FileNotFoundError(
                f"External segbot_tool directory not found at {segbot_dir}. "
                "See README.md for optional SegBot setup instructions."
            )
        if not model_path.exists() or not vocab_path.exists():
            raise FileNotFoundError(
                f"SegBot model ({model_path}) or vocabulary ({vocab_path}) not found."
            )

        segbot_parent = str(segbot_dir.parent.resolve())
        if segbot_parent not in sys.path:
            sys.path.insert(0, segbot_parent)

        from segbot_tool.solver import TrainSolver  # type: ignore[import-not-found]

        self._train_solver_cls = TrainSolver
        self._torch = torch
        self.device = "cpu"

        with vocab_path.open("rb") as handle:
            class Lang:
                pass

            if "__main__" in sys.modules:
                sys.modules["__main__"].Lang = Lang  # type: ignore[attr-defined]
            vocab = pickle.load(handle)

        self.voca_dict: dict[str, int] = vocab.word2index
        self.model = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model.use_cuda = False
        self.model.to(self.device)
        self.model.eval()

    def _tokenize(self, text: str) -> tuple[list[str], list[str], list[int]]:
        from nltk.tokenize import word_tokenize

        digits_replaced = re.sub(r"\d*[\d,]*\d+", "RE_DIGITS", text)
        norm_tokens = word_tokenize(digits_replaced)
        orig_tokens = word_tokenize(text)
        mapped: list[str] = []
        originals: list[str] = []
        for idx in range(min(len(norm_tokens), len(orig_tokens))):
            tok = norm_tokens[idx]
            mapped.append("UNKNOWN" if tok not in self.voca_dict and tok != "RE_DIGITS" else tok)
            originals.append(orig_tokens[idx])
        labels = [0] * len(mapped)
        if labels:
            labels[-1] = 1
        return originals, mapped, labels

    def segment(self, text: str) -> list[str]:
        """Split a sentence into elementary discourse units (EDUs)."""
        import numpy as np

        if not text or not text.strip():
            return [text]
        orig_tokens, mapped_tokens, labels = self._tokenize(text)
        if not orig_tokens:
            return [text]

        x_ids = [self.voca_dict.get(w, self.voca_dict["UNKNOWN"]) for w in mapped_tokens]
        x_in = np.array([x_ids], dtype=object)
        y_in = np.array([labels], dtype=object)
        solver = self._train_solver_cls(
            self.model, "", "", "", "", "",
            batch_size=1, eval_size=1, epoch=1, lr=1e-2,
            lr_decay_epoch=1, weight_decay=1e-4, use_cuda=False,
        )
        with self._torch.no_grad():
            _, _, _, _, visdata = solver.check_accuracy(x_in, y_in)
        start_b, end_b = visdata[3][0], visdata[2][0] + 1
        segments = [" ".join(orig_tokens[start_b[i] : end_b[i]]) for i in range(len(end_b))]
        return segments or [text]


def segment_xml_sentences(
    input_xml: Path | str,
    output_xml: Path | str,
    segmenter: Any,
    *,
    mode: TaskMode = "term",
) -> Path:
    """Annotate every <sentence> in an ATSA or ACSA XML file with <edus> children."""
    tree = ET.parse(input_xml)
    root = tree.getroot()
    out_root = ET.Element("sentences")

    for sentence in root.findall("sentence"):
        text_elem = sentence.find("text")
        if text_elem is None or not text_elem.text:
            continue
        text = text_elem.text
        segments = segmenter.segment(text)

        new_sentence = ET.SubElement(out_root, "sentence")
        if sentence.get("id") is not None:
            new_sentence.set("id", sentence.get("id", ""))

        new_text = ET.SubElement(new_sentence, "text")
        new_text.text = text

        edus_node = ET.SubElement(new_sentence, "edus")
        for idx, seg in enumerate(segments, start=1):
            edu_node = ET.SubElement(edus_node, "edu", id=str(idx))
            edu_node.text = seg

        container_tag = "aspectTerms" if mode == "term" else "aspectCategories"
        existing = sentence.find(container_tag)
        if existing is not None:
            new_sentence.append(existing)

    out_path = Path(output_xml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(out_root, space="  ")
    ET.ElementTree(out_root).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
