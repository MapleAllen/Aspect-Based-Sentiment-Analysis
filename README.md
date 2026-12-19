# Aspect-Based Sentiment Analysis (ABSA)

中文 | [English](README-EN.md)

本项目为本人于宁波诺丁汉大学理工学院计算机科学与人工智能专业完成的本科毕业设计（课题名称：*Sentiment Analysis with Deep Learning*），指导教师为 Dr. Chin Poo LEE

项目面向方面级情感分析任务，支持方面词情感分析（ATSA）与方面类别情感分析（ACSA），提出基于无句法解析器架构的 **EDIAN**（ELECTRA-based Dual-Interactive Attention Network）与受控离线数据增强协议 **MGPR**（Metadata-Guided Polarity Rewriting），同时支持切换多种预训练编码器与交互注意力可视化。

回顾来看，早期实现的方法较为朴素，设计上主要面向基准测试指标，仓库的工程结构也不够规范。此次重构，为完善代码规范，更为纪念本人大学过往。

## 方法概览

### 1. 模型架构：EDIAN（ELECTRA-based Dual-Interactive Attention Network）

![EDIAN 总架构图](docs/assets/edian_overview.png)

下图为 2026 年 12 月 19 日补充的 **AI 重制图**，将上方手绘原图中的四个阶段从上到下排列。

![EDIAN 架构 AI 重制图，从 ELECTRA 编码、Bi-LSTM 上下文编码、双向交互注意力到情感分类](docs/assets/edian_overview_ai.png)

- **编码器选型（ELECTRA）**：相比 BERT 仅对被遮蔽的 15% token 提供监督，ELECTRA 的 Replaced Token Detection 在全部输入 token 上提供稠密梯度，更适合对局部情感词敏感的 ATSA 任务。

![BERT 与 ELECTRA 预训练对比](docs/assets/backbone_electra.png)

下图为 2026 年 12 月 19 日补充的 **AI 重制图**，沿用上方手绘原图中的例句 “The food is good”。

![预训练对比 AI 重制图，BERT 预测被遮蔽的 food，ELECTRA 识别出替换了 food 的 dish](docs/assets/backbone_electra_ai.png)

- **双向序列上下文编码（Bi-LSTM）**：在预训练编码器之后接入两层 Bi-LSTM，捕捉局部词序、否定修饰（如 `not good`）和邻近上下文依赖。

![Bi-LSTM 序列上下文编码](docs/assets/bilstm_encoder.png)

- **双向交互注意力机制（Dual-Interactive Attention）**：利用 `token_type_ids` 分离上下文掩码 $M_c$ 与方面掩码 $M_a$，执行 Aspect-to-Context 与 Context-to-Aspect 双向注意力，再经 LayerNorm + Tanh 融合并与 `[CLS]` 特征拼接分类。

![双向交互注意力机制](docs/assets/interactive_attention.png)

### 2. 数据增强：MGPR（Metadata-Guided Polarity Rewriting）

MGPR 是面向低资源 ATSA 场景的离线受控重写流程：利用大模型（如 DeepSeek-V3.2）在保持方面词与情感极性不变的前提下生成伴随样本，并通过校验门（清洗、防拷贝、长度检查、span 恢复与一致性校验）及缓存/重试/回退机制保证质量，仅合并进固定训练集，验证集与测试集保持不变。

![MGPR 数据增强流程](docs/assets/mgpr_pipeline.png)

## 基准实验结果（SemEval-2014）

### 数据集划分（MGPR 增强前后）

| 数据集 | 原始训练集 | MGPR 增强后训练集 | 验证集 | 测试集 |
| :--- | :---: | :---: | :---: | :---: |
| SemEval-2014 Laptop (`SE14-Lap`) | 1,842 | 3,684 | 471 | 638 |
| SemEval-2014 Restaurant (`SE14-Res`) | 2,862 | 5,724 | 740 | 1,120 |

### 与现有 ATSA 模型对比

| 模型 | Laptop Acc (%) | Laptop Macro-F1 (%) | Restaurant Acc (%) | Restaurant Macro-F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| KGAN-BERT [3] | 82.66 | 78.98 | 87.15 | 82.05 |
| HGNN-BERT [4] | 81.60 | 79.50 | 87.00 | 82.20 |
| GCNet [5] | 80.79 | 77.61 | 87.08 | 81.35 |
| FusionNet [6] | 81.80 | 78.63 | 87.26 | 83.08 |
| CABiLSTM-BERT [7] | 77.91 | 73.04 | 83.75 | 75.87 |
| MambaForGCN [8] | 81.80 | 78.59 | 86.68 | 80.86 |
| EIHBAt-ELECTRA [9] | 76.92 | 76.41 | 84.22 | 82.83 |
| **EDIAN + MGPR (Ours)** | **83.70** | **79.95** | **88.93** | **83.59** |

### 消融实验（EDIAN 与 MGPR）

| 实验配置 | Laptop Acc (%) | Laptop Macro-F1 (%) | Restaurant Acc (%) | Restaurant Macro-F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| ELECTRA-base | 80.41 | 76.98 | 85.80 | 77.78 |
| EDIAN | 82.92 | 79.69 | 87.50 | 81.03 |
| ELECTRA + MGPR | 81.19 | 77.21 | 87.95 | 81.88 |
| **EDIAN + MGPR** | **83.70** | **79.95** | **88.93** | **83.59** |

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
├── docs/
│   └── assets/                              # README 架构图与流程图静态资源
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
| EDIAN (ELECTRA + BiLSTM + Interactive Attention) | `configs/experiments/electra_interactive_attention.yaml` | `outputs/checkpoints/electra_interactive_attention/` | 双向交互注意力主模型，支持注意力可视化 |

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

所有入口也可以通过统一主命令调用，例如 `absa train ...` 或 `PYTHONPATH=src python3 -m absa.cli train ...`。默认训练超参数为 `batch_size=16`、`lr=2e-5`、`max_length=128`、2 层 Bi-LSTM（`hidden_size=256`、`dropout=0.2`）、AdamW 与早停策略。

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

## 参考文献

1. M. Pontiki et al., "SemEval-2014 Task 4: Aspect Based Sentiment Analysis," *SemEval 2014*, pp. 27–35, 2014.
2. K. Clark, M.-T. Luong, Q. V. Le, and C. D. Manning, "ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators," *ICLR*, 2020.
3. Q. Zhong et al., "Knowledge Graph Augmented Network Towards Multiview Representation Learning for Aspect-Based Sentiment Analysis," *IEEE TKDE*, vol. 35, no. 10, pp. 10098–10111, 2023.
4. H. Zhao, C. Cui, and C. Wu, "Hybrid Graph Neural Network-Based Aspect-Level Sentiment Classification," *Electronics*, vol. 13, no. 16, p. 3263, 2024.
5. T. Zhou, Y. Shen, and Y. Li, "GCNet: Global-and-Context Collaborative Learning for Aspect-Based Sentiment Analysis," *LREC-COLING*, pp. 7570–7580, 2024.
6. M. Li, Y. Lei, and W. Zhou, "Fusion Network for Aspect-Level Sentiment Classification Based on Graph Neural Networks," *Applied Sciences*, vol. 14, no. 17, p. 7524, 2024.
7. B. He, R. Zhao, and D. Tang, "CABiLSTM-BERT: Aspect-Based Sentiment Analysis Model Based on Deep Implicit Feature Extraction," *Knowledge-Based Systems*, vol. 309, 2025.
8. A. Lawan et al., "Enhancing Long-Range Dependency with State Space Model and Kolmogorov-Arnold Networks for Aspect-Based Sentiment Analysis," *COLING*, pp. 2176–2186, 2025.
9. A. Ghanee Nezhad, K. Jahanbin, and A. Razzaghi Yamchi, "EIHBiAt: ELECTRA Pre-training Network Hybrid of BiLSTM, the Attention Layer to Aspect-Based Sentiment Analysis," *IEEE Access*, vol. 13, pp. 88342–88370, 2025.
