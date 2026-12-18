# ABSA-ELECTRA

中文 | [English](README-EN.md)

基于 ELECTRA、双向 RNN、交互注意力机制与大语言模型数据增强的方面级情感分析项目，支持方面词情感分析（ATSA）与方面类别情感分析（ACSA）。

## 仓库结构

```text
ABSA-ELECTRA/
├── configs/
│   ├── datasets.yaml          # SemEval14 与 MAMS 数据集预设
│   └── training.yaml          # 默认模型与训练超参数
├── data/
│   ├── raw/                   # 原始 SemEval14 与 MAMS XML 数据
│   └── processed/             # 清洗、切分与 LLM 增强后的 XML 数据
├── src/absa_electra/
│   ├── types.py               # 领域数据结构与极性标签映射
│   ├── config.py              # YAML 配置加载器
│   ├── data/                  # XML 解析、清洗、偏移修复与 HF 数据集构建
│   ├── augmentation/          # CDA/ADA、分号扩写与可选 SegBot EDU 切分
│   ├── models/                # baseline、birnn 与 interactive_attention 分类器
│   ├── training/              # 训练循环、评估指标与多种子搜索
│   ├── visualization/         # 注意力热力图、柱状图与高亮文本绘图
│   └── cli/                   # 命令行入口
└── tests/                     # 单元测试与数据集基线测试
```

## 安装环境

项目需要 Python 3.10 或更高版本。安装核心包：

```bash
pip install -e .
```

如需运行 LLM 数据增强、注意力可视化、EDU 切分或本地测试，安装对应的可选依赖：

```bash
pip install -e ".[aug,viz,edu,dev]"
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

### 可选模块：SegBot EDU 切分

外部 `segbot_tool` 代码与预训练权重不包含在本仓库内。如需使用 EDU 切分，请将 `segbot_tool/`（包含 `models/trained_model.torchsave` 和 `models/all_vocabulary.pickle`）放置到仓库根目录，然后执行：

```bash
absa-augment segment-edu \
	--input data/raw/semeval14/laptop/Laptop_Train_v2.xml \
	--output data/interim/laptop_edu.xml \
	--mode term \
	--segbot-dir segbot_tool
```

## 训练与评估模型

使用 `configs/datasets.yaml` 中定义的任意数据集预设进行训练和评估（可选：`semeval14_laptop`、`semeval14_restaurant_atsa`、`semeval14_restaurant_acsa`、`mams_atsa`、`mams_acsa`）：

```bash
absa-train \
	--experiment semeval14_laptop \
	--arch interactive_attention \
	--rnn-type lstm \
	--seed 42
```

常用参数说明：
- `--arch`：选择模型结构，支持 `baseline`、`birnn` 和 `interactive_attention`。
- `--include-augmented`：将 `configs/datasets.yaml` 中的增强训练文件并入训练集。
- `--search-seed --target-acc 0.82`：自动遍历随机种子，直到达到目标准确率或最大尝试次数。

## 注意力权重可视化

直接加载训练好的 `interactive_attention` 检查点，生成 PDF 与 PNG 格式的注意力热力图、Top-K 柱状图、高亮文本图和多方面对比图：

```bash
absa-visualize \
	--checkpoint outputs/checkpoints/google_electra-base-discriminator_interactive_attention_mams_atsa \
	--text "The food was delicious, but the service was slow." \
	--aspects food service \
	--output-dir outputs/visualizations
```

## 运行测试

无需安装 GPU 依赖即可运行单元测试与数据集基线校验：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
