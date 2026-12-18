"""Tests for YAML configs, CLI entrypoints, visualization helpers, and repo hygiene."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from absa_electra.cli import augment as cli_augment
from absa_electra.cli import preprocess as cli_preprocess
from absa_electra.cli import train as cli_train
from absa_electra.cli import visualize as cli_visualize
from absa_electra.config import find_repo_root, load_dataset_configs, load_training_bundle
from absa_electra.types import ModelConfig
from absa_electra.visualization.attention import (
    clean_token,
    filter_tokens_and_weights,
    normalize_weights,
)


class TestConfigCliAndHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = find_repo_root()

    def test_all_configured_dataset_files_exist(self) -> None:
        datasets = load_dataset_configs(repo_root=self.root)
        self.assertEqual(
            set(datasets.keys()),
            {
                "semeval14_laptop",
                "semeval14_restaurant_atsa",
                "semeval14_restaurant_acsa",
                "mams_atsa",
                "mams_acsa",
            },
        )
        for name, cfg in datasets.items():
            for path in (*cfg.train_files, *cfg.augmented_train_files, *cfg.val_files, *cfg.test_files):
                self.assertTrue(path.is_file(), f"Missing configured file for {name}: {path}")
            if cfg.primary_train_file_for_val_split is not None:
                self.assertTrue(cfg.primary_train_file_for_val_split.is_file())

    def test_training_bundle_and_model_config_roundtrip(self) -> None:
        model_cfg, train_cfg = load_training_bundle(repo_root=self.root)
        self.assertEqual(model_cfg.architecture, "interactive_attention")
        self.assertEqual(model_cfg.backbone, "google/electra-base-discriminator")
        self.assertEqual(train_cfg.max_length, 128)
        self.assertEqual(ModelConfig.from_dict(model_cfg.to_dict()), model_cfg)

    def test_cli_parsers_and_preprocess_end_to_end(self) -> None:
        for module in (cli_preprocess, cli_augment, cli_train, cli_visualize):
            parser = module.build_parser()
            self.assertIsNotNone(parser.format_help())

        with tempfile.TemporaryDirectory() as tmp:
            cleaned = Path(tmp) / "cleaned.xml"
            rc = cli_preprocess.main(
                [
                    "clean",
                    "--input",
                    str(self.root / "data/raw/semeval14/laptop/laptops-trial.xml"),
                    "--output",
                    str(cleaned),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(cleaned.is_file())

    def test_visualization_token_helpers(self) -> None:
        self.assertEqual(clean_token("[CLS]"), "")
        self.assertEqual(clean_token("##ing"), "ing")
        tokens, weights = filter_tokens_and_weights(
            ["[CLS]", "great", "##est", "food", "[SEP]"],
            [0.1, 0.2, 0.4, 0.6, 0.0],
        )
        self.assertEqual(tokens, ["great", "est", "food"])
        norm = normalize_weights(weights)
        for got, expected in zip(norm, [0.0, 0.5, 1.0]):
            self.assertAlmostEqual(got, expected, places=9)
        self.assertEqual(normalize_weights([0.5, 0.5]), [0.0, 0.0])

    def test_no_hardcoded_secrets_or_personal_paths(self) -> None:
        self.assertFalse((self.root / ".env").exists(), ".env must not exist in the repository")
        secret_pattern = re.compile(r"sk-[A-Za-z0-9]{20,}")
        personal_path_pattern = re.compile(r"[A-Za-z]:\\Users\\")

        for path in self.root.rglob("*"):
            if ".git" in path.parts or not path.is_file():
                continue
            if path.suffix not in {".py", ".yaml", ".yml", ".toml", ".md", ".txt", ".example"}:
                continue
            if path.name == "test_config_and_cli.py":
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(secret_pattern.search(content), f"Possible API key found in {path}")
            self.assertIsNone(personal_path_pattern.search(content), f"Hardcoded Windows path in {path}")


if __name__ == "__main__":
    unittest.main()
