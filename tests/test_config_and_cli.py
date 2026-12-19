"""Tests for YAML configs, experiment presets, CLI entrypoints, visualization, and repo hygiene."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from absa import cli
from absa.config import ModelConfig, find_repo_root, load_dataset_configs, load_training_bundle
from absa.trainer import _model_slug
from absa.visualization import clean_token, filter_tokens_and_weights, normalize_weights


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

    def test_experiment_presets_and_checkpoint_placeholders(self) -> None:
        expected = {
            "electra_baseline": ("baseline", "lstm"),
            "electra_bilstm": ("birnn", "lstm"),
            "electra_bigru": ("birnn", "gru"),
            "electra_interactive_attention": ("interactive_attention", "lstm"),
        }
        for slug, (arch, rnn_type) in expected.items():
            cfg_path = self.root / "configs" / "experiments" / f"{slug}.yaml"
            self.assertTrue(cfg_path.is_file(), f"Missing experiment config: {cfg_path}")
            model_cfg, train_cfg = load_training_bundle(cfg_path, repo_root=self.root)
            self.assertEqual(model_cfg.architecture, arch)
            self.assertEqual(model_cfg.rnn_type, rnn_type)
            self.assertEqual(train_cfg.max_length, 128)
            self.assertEqual(ModelConfig.from_dict(model_cfg.to_dict()), model_cfg)
            self.assertTrue((self.root / "outputs" / "checkpoints" / slug / ".gitkeep").is_file())

        self.assertTrue((self.root / "outputs" / "README.md").is_file())
        self.assertTrue((self.root / "model" / "README.md").is_file())
        for backbone in ("albert", "bert", "deberta", "distilbert", "electra", "roberta", "xlnet"):
            self.assertTrue((self.root / "model" / backbone / ".gitkeep").is_file())
        for asset in (
            "backbone_electra.png",
            "bilstm_encoder.png",
            "edian_overview.png",
            "interactive_attention.png",
            "mgpr_pipeline.png",
        ):
            self.assertTrue((self.root / "docs" / "assets" / asset).is_file())

        self.assertEqual(_model_slug(ModelConfig(architecture="baseline", backbone="bert-base-uncased")), "bert_baseline")
        self.assertEqual(_model_slug(ModelConfig(architecture="baseline", backbone="roberta-base")), "roberta_baseline")
        self.assertEqual(
            _model_slug(ModelConfig(architecture="birnn", backbone="google/electra-base-discriminator", rnn_type="gru")),
            "electra_bigru",
        )
        self.assertEqual(
            _model_slug(ModelConfig(architecture="interactive_attention", backbone="microsoft/deberta-v3-base")),
            "deberta_interactive_attention",
        )

    def test_cli_parsers_and_preprocess_end_to_end(self) -> None:
        for builder in (
            cli.build_preprocess_parser,
            cli.build_augment_parser,
            cli.build_train_parser,
            cli.build_visualize_parser,
        ):
            self.assertIsNotNone(builder().format_help())

        with tempfile.TemporaryDirectory() as tmp:
            cleaned = Path(tmp) / "cleaned.xml"
            rc = cli.preprocess_main(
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
        for got, expected in zip(normalize_weights(weights), [0.0, 0.5, 1.0]):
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
