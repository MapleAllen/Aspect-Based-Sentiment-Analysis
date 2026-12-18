# ABSA-ELECTRA

[中文](README.md) | English

Aspect-Based Sentiment Analysis (ATSA and ACSA) using ELECTRA encoders, bidirectional RNNs, interactive attention, and LLM data augmentation.

## Repository layout

```text
ABSA-ELECTRA/
├── configs/
│   ├── datasets.yaml          # SemEval14 and MAMS dataset presets
│   └── training.yaml          # Default model and training hyperparameters
├── data/
│   ├── raw/                   # Unmodified SemEval14 and MAMS XML files
│   └── processed/             # Cleaned, split, and LLM-augmented XML files
├── src/absa_electra/
│   ├── types.py               # Domain dataclasses and polarity label maps
│   ├── config.py              # YAML configuration loader
│   ├── data/                  # XML parsers, cleaning, offset repair, HF datasets
│   ├── augmentation/          # CDA/ADA, elaboration, optional SegBot EDU segmenter
│   ├── models/                # baseline, birnn, and interactive_attention classifiers
│   ├── training/              # Trainer loop, metrics, seed search
│   ├── visualization/         # Attention heatmaps, bar charts, text highlights
│   └── cli/                   # Thin CLI entrypoints
└── tests/                     # Unit and dataset characterization tests
```

## Installation

Install the core package in editable mode with Python 3.10 or newer:

```bash
pip install -e .
```

Install optional extras when you need LLM augmentation, plotting, EDU segmentation, or test tools:

```bash
pip install -e ".[aug,viz,edu,dev]"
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

### Optional SegBot EDU segmentation

The external `segbot_tool` package and its pretrained weights are not stored in this repository. To run EDU segmentation, place `segbot_tool/` (including `models/trained_model.torchsave` and `models/all_vocabulary.pickle`) in the repository root and run:

```bash
absa-augment segment-edu \
	--input data/raw/semeval14/laptop/Laptop_Train_v2.xml \
	--output data/interim/laptop_edu.xml \
	--mode term \
	--segbot-dir segbot_tool
```

## Train and evaluate models

Train a model on any preset defined in `configs/datasets.yaml` (`semeval14_laptop`, `semeval14_restaurant_atsa`, `semeval14_restaurant_acsa`, `mams_atsa`, `mams_acsa`):

```bash
absa-train \
	--experiment semeval14_laptop \
	--arch interactive_attention \
	--rnn-type lstm \
	--seed 42
```

Pass `--include-augmented` to include the augmented XML files listed in `configs/datasets.yaml`, or pass `--search-seed --target-acc 0.82` to run multi-seed search. Available architectures are `baseline`, `birnn`, and `interactive_attention`.

## Visualize attention weights

Generate PDF and PNG attention heatmaps, top-K bar plots, inline token highlights, and multi-aspect comparison plots directly from a trained `interactive_attention` checkpoint:

```bash
absa-visualize \
	--checkpoint outputs/checkpoints/google_electra-base-discriminator_interactive_attention_mams_atsa \
	--text "The food was delicious, but the service was slow." \
	--aspects food service \
	--output-dir outputs/visualizations
```

## Run tests

Run the unit and dataset characterization tests without installing GPU dependencies:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
