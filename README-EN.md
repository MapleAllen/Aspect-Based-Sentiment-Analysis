# Aspect-Based Sentiment Analysis (ABSA)

[中文](README.md) | English

This repository presents my undergraduate Final Year Project (*Sentiment Analysis with Deep Learning*) completed in Computer Science with Artificial Intelligence at the Faculty of Science and Engineering, University of Nottingham Ningbo China, supervised by Dr. Chin Poo LEE.

The project implements Aspect-Based Sentiment Analysis for both Aspect Term Sentiment Analysis (ATSA) and Aspect Category Sentiment Analysis (ACSA). It proposes **EDIAN** (ELECTRA-based Dual-Interactive Attention Network), a parser-free architecture for target-conditioned sentiment modeling, together with **MGPR** (Metadata-Guided Polarity Rewriting), a controlled offline LLM data augmentation pipeline.

In retrospect, the original methodology was rudimentary and optimized primarily for benchmark scores. The repository also lacked a standard structure. I refactored the repository to address these issues and to preserve a record of my undergraduate years.

## Method overview

### 1. Model architecture: EDIAN

![EDIAN overview](docs/assets/edian_overview.png)

The **AI redraw** below was added on December 19, 2026. It shows the four stages of the hand-drawn original from top to bottom.

![AI redraw of EDIAN showing ELECTRA encoding, Bi-LSTM context encoding, dual-interactive attention, and sentiment classification](docs/assets/edian_overview_ai.png)

- **Backbone selection (ELECTRA)**: Unlike BERT MLM, which supervises only masked positions, ELECTRA Replaced Token Detection provides dense token-level supervision across the entire sequence.

![BERT vs ELECTRA pretraining](docs/assets/backbone_electra.png)

The **AI redraw** below was added on December 19, 2026. It uses the same example sentence as the hand-drawn original, “The food is good.”

![AI redraw comparing BERT predicting the masked word “food” with ELECTRA detecting “dish” as its replacement](docs/assets/backbone_electra_ai.png)

- **Sequential context encoding (Bi-LSTM)**: A 2-layer bidirectional LSTM refines encoder token representations to capture local phrase order, negation (such as `not good`), and aspect-adjacent modifiers.

![Bi-LSTM sequential context encoder](docs/assets/bilstm_encoder.png)

- **Dual-interactive attention**: Using `token_type_ids` to separate context mask $M_c$ and aspect mask $M_a$, the model applies bidirectional Aspect-to-Context and Context-to-Aspect attention, fuses both outputs with LayerNorm + Tanh, and concatenates the result with `[CLS]` for classification.

![Interactive attention mechanism](docs/assets/interactive_attention.png)

### 2. Data augmentation: MGPR (Metadata-Guided Polarity Rewriting)

MGPR generates polarity-preserving companion sentences offline (using DeepSeek-V3.2 for rewriting and Gemini-2.5-flash for consistency checks) behind a validation gate that enforces cleaning, anti-copy, length, and span recovery, backed by cache, retry, and source fallback. Validated samples are merged only into the fixed training split while validation and test splits remain untouched.

![MGPR data augmentation pipeline](docs/assets/mgpr_pipeline.png)

## Benchmark results (SemEval-2014)

### Dataset split before and after MGPR

| Dataset | Original Train | Train with MGPR | Val | Test |
| :--- | :---: | :---: | :---: | :---: |
| SemEval-2014 Laptop (`SE14-Lap`) | 1,842 | 3,684 | 471 | 638 |
| SemEval-2014 Restaurant (`SE14-Res`) | 2,862 | 5,724 | 740 | 1,120 |

### Comparison with existing ATSA models

| Model | Laptop Acc (%) | Laptop Macro-F1 (%) | Restaurant Acc (%) | Restaurant Macro-F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| KGAN-BERT [3] | 82.66 | 78.98 | 87.15 | 82.05 |
| HGNN-BERT [4] | 81.60 | 79.50 | 87.00 | 82.20 |
| GCNet [5] | 80.79 | 77.61 | 87.08 | 81.35 |
| FusionNet [6] | 81.80 | 78.63 | 87.26 | 83.08 |
| CABiLSTM-BERT [7] | 77.91 | 73.04 | 83.75 | 75.87 |
| MambaForGCN [8] | 81.80 | 78.59 | 86.68 | 80.86 |
| EIHBAt-ELECTRA [9] | 76.92 | 76.41 | 84.22 | 82.83 |
| **EDIAN + MGPR (Ours)** | **83.70** | **79.95** | **88.93** | **83.59** |

### Ablation study (EDIAN and MGPR)

| Config | Laptop Acc (%) | Laptop Macro-F1 (%) | Restaurant Acc (%) | Restaurant Macro-F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| ELECTRA-base | 80.41 | 76.98 | 85.80 | 77.78 |
| EDIAN | 82.92 | 79.69 | 87.50 | 81.03 |
| ELECTRA + MGPR | 81.19 | 77.21 | 87.95 | 81.88 |
| **EDIAN + MGPR** | **83.70** | **79.95** | **88.93** | **83.59** |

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
├── docs/
│   └── assets/                              # Architecture and pipeline figures for README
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
| EDIAN (ELECTRA + BiLSTM + Interactive Attention) | `configs/experiments/electra_interactive_attention.yaml` | `outputs/checkpoints/electra_interactive_attention/` | Proposed bidirectional interactive attention model |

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

Pass `--backbone` to switch pretrained encoders (for example `bert-base-uncased`, `roberta-base`, `microsoft/deberta-v3-base`, `distilbert-base-uncased`, `albert-base-v2`, or `xlnet-base-cased`). Pass `--include-augmented` to include the augmented XML files listed in `configs/datasets.yaml`, or pass `--search-seed --target-acc 0.82` to run multi-seed search. All commands are also exposed under the single `absa` entrypoint (for example `absa train ...` or `PYTHONPATH=src python3 -m absa.cli train ...`). Default training settings use `batch_size=16`, `lr=2e-5`, `max_length=128`, 2-layer Bi-LSTM (`hidden_size=256`, `dropout=0.2`), AdamW, and early stopping.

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

## References

1. M. Pontiki et al., "SemEval-2014 Task 4: Aspect Based Sentiment Analysis," *SemEval 2014*, pp. 27–35, 2014.
2. K. Clark, M.-T. Luong, Q. V. Le, and C. D. Manning, "ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators," *ICLR*, 2020.
3. Q. Zhong et al., "Knowledge Graph Augmented Network Towards Multiview Representation Learning for Aspect-Based Sentiment Analysis," *IEEE TKDE*, vol. 35, no. 10, pp. 10098–10111, 2023.
4. H. Zhao, C. Cui, and C. Wu, "Hybrid Graph Neural Network-Based Aspect-Level Sentiment Classification," *Electronics*, vol. 13, no. 16, p. 3263, 2024.
5. T. Zhou, Y. Shen, and Y. Li, "GCNet: Global-and-Context Collaborative Learning for Aspect-Based Sentiment Analysis," *LREC-COLING*, pp. 7570–7580, 2024.
6. M. Li, Y. Lei, and W. Zhou, "Fusion Network for Aspect-Level Sentiment Classification Based on Graph Neural Networks," *Applied Sciences*, vol. 14, no. 17, p. 7524, 2024.
7. B. He, R. Zhao, and D. Tang, "CABiLSTM-BERT: Aspect-Based Sentiment Analysis Model Based on Deep Implicit Feature Extraction," *Knowledge-Based Systems*, vol. 309, 2025.
8. A. Lawan et al., "Enhancing Long-Range Dependency with State Space Model and Kolmogorov-Arnold Networks for Aspect-Based Sentiment Analysis," *COLING*, pp. 2176–2186, 2025.
9. A. Ghanee Nezhad, K. Jahanbin, and A. Razzaghi Yamchi, "EIHBiAt: ELECTRA Pre-training Network Hybrid of BiLSTM, the Attention Layer to Aspect-Based Sentiment Analysis," *IEEE Access*, vol. 13, pp. 88342–88370, 2025.
