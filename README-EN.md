# Aspect-Based Sentiment Analysis (ABSA)

[中文](README.md) | English

This repository contains my Final Year Project in Computer Science with Artificial Intelligence at the Faculty of Science and Engineering, University of Nottingham Ningbo China (UNNC), supervised by Chin Poo Lee.

The project implements Aspect-Based Sentiment Analysis for both Aspect Term Sentiment Analysis (ATSA) and Aspect Category Sentiment Analysis (ACSA), combining pretrained Transformer encoders (ELECTRA, BERT, RoBERTa, DeBERTa, and others), bidirectional RNNs, interactive attention, and LLM data augmentation.

## Repository layout

```text
aspect-based-sentiment-analysis/
├── configs/
│   ├── datasets.yaml                        # SemEval14 and MAMS dataset presets
│   ├── training.yaml                        # Default training hyperparameters
│   └── experiments/                         # Model experiment presets
│       ├── electra_baseline.yaml
│       ├── electra_bilstm.yaml
│       ├── electra_bigru.yaml
│       └── electra_interactive_attention.yaml
├── data/
│   ├── raw/                                 # Unmodified SemEval14 and MAMS XML files
│   └── processed/                           # Cleaned, split, and LLM-augmented XML files
├── model/                                   # Pretrained backbone placeholders (weights git-ignored)
│   ├── README.md
│   ├── albert/
│   ├── bert/
│   ├── deberta/
│   ├── distilbert/
│   ├── electra/
│   ├── roberta/
│   └── xlnet/
├── outputs/
│   ├── README.md                            # Checkpoint and figure layout notes
│   ├── checkpoints/                         # Per-model checkpoint placeholders (weights git-ignored)
│   │   ├── electra_baseline/
│   │   ├── electra_bilstm/
│   │   ├── electra_bigru/
│   │   └── electra_interactive_attention/
│   └── visualizations/                      # Attention figure output placeholder
├── src/absa/
│   ├── __init__.py                          # Public package exports
│   ├── config.py                            # Domain dataclasses and YAML loaders
│   ├── data.py                              # XML parsing, cleaning, offset repair, splits, HF datasets
│   ├── augmentation.py                      # OpenAI-compatible client, CDA/ADA, elaboration
│   ├── models.py                            # Baseline, BiRNN, InteractiveAttention, checkpoint I/O
│   ├── trainer.py                           # Seeding, metrics, Trainer loop, seed search
│   ├── visualization.py                     # Attention heatmaps, bar charts, text highlights
│   └── cli.py                               # Unified CLI entrypoints
└── tests/                                   # Unit and dataset characterization tests
```

## Model experiments

| Architecture | Config | Checkpoint placeholder | Notes |
| :--- | :--- | :--- | :--- |
| ELECTRA Baseline | `configs/experiments/electra_baseline.yaml` | `outputs/checkpoints/electra_baseline/` | ELECTRA sequence classification head |
| ELECTRA + BiLSTM | `configs/experiments/electra_bilstm.yaml` | `outputs/checkpoints/electra_bilstm/` | ELECTRA `[CLS]` + mean-pooled BiLSTM |
| ELECTRA + BiGRU | `configs/experiments/electra_bigru.yaml` | `outputs/checkpoints/electra_bigru/` | ELECTRA `[CLS]` + mean-pooled BiGRU |
| ELECTRA + BiLSTM + Interactive Attention | `configs/experiments/electra_interactive_attention.yaml` | `outputs/checkpoints/electra_interactive_attention/` | Proposed bidirectional interactive attention model |

Pretrained backbone placeholders for comparison experiments live under [model/](model/README.md) (`bert`, `electra`, `roberta`, `deberta`, `distilbert`, `albert`, `xlnet`).

## Installation

Clone the repository and install the core package in editable mode with Python 3.10 or newer:

```bash
git clone https://github.com/MapleAllen/aspect-based-sentiment-analysis.git
cd aspect-based-sentiment-analysis
pip install -e .
```

Install optional extras when you need LLM augmentation, plotting, or test tools:

```bash
pip install -e ".[aug,viz,dev]"
```

For LLM augmentation, copy `.env.example` to `.env` and fill in your credentials. Git ignores `.env`.

```bash
cp .env.example .env
```

## Preprocess XML datasets

Clean raw SemEval XML files by removing `conflict` labels, `<aspectCategories>`, and empty sentences:

```bash
absa-preprocess clean \
	--input data/raw/semeval14/laptop/Laptop_Train_v2.xml \
	--output data/processed/semeval14/laptop/Laptop_Train_v2_final.xml
```

Repair `from` and `to` character offsets or create a deterministic train and validation split:

```bash
absa-preprocess fix-offsets \
	--input data/processed/semeval14/laptop/Laptop_Train_v2_final.xml \
	--output data/processed/semeval14/laptop/Laptop_Train_v2_corrected.xml

absa-preprocess split \
	--input data/processed/semeval14/laptop/Laptop_Train_v2_final.xml \
	--train-output data/processed/semeval14/laptop/Laptop_Train_v2_train_0.xml \
	--val-output data/processed/semeval14/laptop/Laptop_Train_v2_val_0.xml \
	--val-ratio 0.2 --seed 42
```

## Run LLM data augmentation

Run CDA, ADA, or CADA augmentation with any OpenAI-compatible endpoint configured in `.env`:

```bash
absa-augment cda-ada \
	--input data/processed/semeval14/laptop/Laptop_Train_v2_train_0.xml \
	--output-dir data/interim/laptop_cda \
	--mode term \
	--strategies CDA ADA CADA
```

Run semicolon elaboration with MD5 checkpointing:

```bash
absa-augment elaborate \
	--input data/raw/mams/acsa/train.xml \
	--output data/interim/mams_acsa_elaborated.xml \
	--mode category \
	--persona expert \
	--cache data/interim/sample_mapping_acsa.json
```

## Train and evaluate models

Select a model preset via `--config` and a dataset preset via `--experiment` (`semeval14_laptop`, `semeval14_restaurant_atsa`, `semeval14_restaurant_acsa`, `mams_atsa`, `mams_acsa`):

```bash
absa-train \
	--config configs/experiments/electra_interactive_attention.yaml \
	--experiment semeval14_laptop \
	--seed 42
```

Pass `--backbone` to switch pretrained encoders (for example `bert-base-uncased`, `roberta-base`, `microsoft/deberta-v3-base`, `distilbert-base-uncased`, `albert-base-v2`, or `xlnet-base-cased`). Pass `--include-augmented` to include the augmented XML files listed in `configs/datasets.yaml`, or pass `--search-seed --target-acc 0.82` to run multi-seed search. All commands are also exposed under the single `absa` entrypoint (for example `absa train ...` or `PYTHONPATH=src python3 -m absa.cli train ...`).

## Visualize attention weights

Generate PDF and PNG attention heatmaps, top-K bar plots, inline token highlights, and multi-aspect comparison plots directly from a trained `interactive_attention` checkpoint:

```bash
absa-visualize \
	--checkpoint outputs/checkpoints/electra_interactive_attention/mams_atsa \
	--text "The food was delicious, but the service was slow." \
	--aspects food service \
	--output-dir outputs/visualizations
```

## Run tests

Run the unit and dataset characterization tests without installing GPU dependencies:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
