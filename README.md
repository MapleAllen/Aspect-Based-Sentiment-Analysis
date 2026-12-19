# Aspect-Based Sentiment Analysis (ABSA)

中文 | [English](README-EN.md)

本项目为宁波诺丁汉大学理工学院（Faculty of Science and Engineering, University of Nottingham Ningbo China）计算机科学与人工智能（Computer Science with Artificial Intelligence）专业本科毕业设计，指导教师为 Chin Poo Lee。

项目面向方面级情感分析任务，支持方面词情感分析（ATSA）与方面类别情感分析（ACSA），涵盖预训练 Transformer 编码器（ELECTRA、BERT、RoBERTa、DeBERTa 等）、双向 RNN、交互注意力机制与大语言模型数据增强。

## 仓库结构

```text
aspect-based-sentiment-analysis/
├── configs/
│   ├── datasets.yaml                        # SemEval14 与 MAMS 数据集预设
│   ├── training.yaml                        # 默认训练超参数
│   └── experiments/                         # 对比模型配置预设
│       ├── electra_baseline.yaml
│       ├── electra_bilstm.yaml
│       ├── electra_bigru.yaml
│       └── electra_interactive_attention.yaml
├── data/
│   ├── raw/                                 # 原始 SemEval14 与 MAMS XML 数据
│   └── processed/                           # 清洗、切分与 LLM 增强后的 XML 数据
├── model/                                   # 对比实验预训练编码器占位目录（权重不入 Git）
│   ├── README.md
│   ├── albert/
│   ├── bert/
│   ├── deberta/
│   ├── distilbert/
│   ├── electra/
│   ├── roberta/
│   └── xlnet/
├── outputs/
│   ├── README.md                            # 权重与图表产出说明
│   ├── checkpoints/                         # 各实验模型权重占位目录（权重不入 Git）
│   │   ├── electra_baseline/
│   │   ├── electra_bilstm/
│   │   ├── electra_bigru/
│   │   └── electra_interactive_attention/
│   └── visualizations/                      # 注意力可视化输出目录占位
├── src/absa/
│   ├── __init__.py                          # 包出口
│   ├── config.py                            # 领域数据结构与 YAML 配置加载
│   ├── data.py                              # XML 解析、清洗、偏移修复、切分与 HF Dataset
│   ├── augmentation.py                      # LLM 客户端、CDA/ADA 与分号扩写增强
│   ├── models.py                            # Baseline / BiRNN / InteractiveAttention 与权重存取
│   ├── trainer.py                           # 随机种子、指标计算、训练评估与种子搜索
│   ├── visualization.py                     # 注意力热力图、柱状图与高亮文本绘图
│   └── cli.py                               # 统一命令行入口
└── tests/                                   # 单元测试与数据集基线测试
```

## 对比模型与实验占位

| 模型架构 | 配置文件 | 权重占位目录 | 说明 |
| :--- | :--- | :--- | :--- |
| ELECTRA Baseline | `configs/experiments/electra_baseline.yaml` | `outputs/checkpoints/electra_baseline/` | ELECTRA 序列分类基线 |
| ELECTRA + BiLSTM | `configs/experiments/electra_bilstm.yaml` | `outputs/checkpoints/electra_bilstm/` | ELECTRA 拼接双向 LSTM 全局平均池化 |
| ELECTRA + BiGRU | `configs/experiments/electra_bigru.yaml` | `outputs/checkpoints/electra_bigru/` | ELECTRA 拼接双向 GRU 全局平均池化 |
| ELECTRA + BiLSTM + Interactive Attention | `configs/experiments/electra_interactive_attention.yaml` | `outputs/checkpoints/electra_interactive_attention/` | 双向交互注意力主模型，支持注意力可视化 |

对比过的预训练编码器占位目录位于 [model/](model/README.md)（包含 `bert`、`electra`、`roberta`、`deberta`、`distilbert`、`albert`、`xlnet`）。

## 安装环境

项目需要 Python 3.10 或更高版本。克隆仓库并安装核心包：

```bash
git clone https://github.com/MapleAllen/aspect-based-sentiment-analysis.git
cd aspect-based-sentiment-analysis
pip install -e .
```

如需运行 LLM 数据增强、注意力可视化或本地测试，安装对应的可选依赖：

```bash
pip install -e ".[aug,viz,dev]"
```

运行 LLM 数据增强前，将 `.env.example` 复制为 `.env` 并填入自己的 API 配置。Git 会自动忽略 `.env` 文件。

```bash
cp .env.example .env
```

## 预处理 XML 数据集

清洗原始 SemEval XML 文件，移除 `conflict` 标签、`<aspectCategories>` 节点以及空句子：

```bash
absa-preprocess clean \
	--input data/raw/semeval14/laptop/Laptop_Train_v2.xml \
	--output data/processed/semeval14/laptop/Laptop_Train_v2_final.xml
```

修复方面词的 `from` 和 `to` 字符偏移，或按固定随机种子划分训练集与验证集：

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

## 运行 LLM 数据增强

使用 `.env` 中配置的 OpenAI 兼容接口执行 CDA、ADA 或 CADA 数据增强：

```bash
absa-augment cda-ada \
	--input data/processed/semeval14/laptop/Laptop_Train_v2_train_0.xml \
	--output-dir data/interim/laptop_cda \
	--mode term \
	--strategies CDA ADA CADA
```

执行带 MD5 断点缓存的分号扩写增强：

```bash
absa-augment elaborate \
	--input data/raw/mams/acsa/train.xml \
	--output data/interim/mams_acsa_elaborated.xml \
	--mode category \
	--persona expert \
	--cache data/interim/sample_mapping_acsa.json
```

## 训练与评估模型

通过 `--config` 指定对比模型配置，通过 `--experiment` 指定 `configs/datasets.yaml` 中的数据集预设（可选：`semeval14_laptop`、`semeval14_restaurant_atsa`、`semeval14_restaurant_acsa`、`mams_atsa`、`mams_acsa`）：

```bash
absa-train \
	--config configs/experiments/electra_interactive_attention.yaml \
	--experiment semeval14_laptop \
	--seed 42
```

常用参数说明：
- `--config`：加载指定模型实验配置（如 `electra_baseline.yaml`、`electra_bilstm.yaml`、`electra_bigru.yaml`）。
- `--backbone`：切换预训练编码器（如 `bert-base-uncased`、`roberta-base`、`microsoft/deberta-v3-base`、`distilbert-base-uncased`、`albert-base-v2`、`xlnet-base-cased`）。
- `--include-augmented`：将 `configs/datasets.yaml` 中的增强训练文件并入训练集。
- `--search-seed --target-acc 0.82`：自动遍历随机种子，直到达到目标准确率或最大尝试次数。

所有入口也可以通过统一主命令调用，例如 `absa train ...` 或 `PYTHONPATH=src python3 -m absa.cli train ...`。

## 注意力权重可视化

直接加载训练好的 `interactive_attention` 检查点，生成 PDF 与 PNG 格式的注意力热力图、Top-K 柱状图、高亮文本图和多方面对比图：

```bash
absa-visualize \
	--checkpoint outputs/checkpoints/electra_interactive_attention/mams_atsa \
	--text "The food was delicious, but the service was slow." \
	--aspects food service \
	--output-dir outputs/visualizations
```

## 运行测试

无需安装 GPU 依赖即可运行单元测试与数据集基线校验：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
