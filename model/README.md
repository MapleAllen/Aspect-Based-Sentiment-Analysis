# 预训练编码器对比目录（占位）

本目录用于记录实验中对比过的预训练语言模型编码器，并作为本地离线模型权重或微调产物的存放占位目录。权重文件体积较大，已通过 `.gitignore` 排除，不提交至 Git。

| 目录 | 对应模型 | Hugging Face 标识 |
| :--- | :--- | :--- |
| `model/bert/` | BERT | `bert-base-uncased` |
| `model/electra/` | ELECTRA（主模型编码器） | `google/electra-base-discriminator` |
| `model/roberta/` | RoBERTa | `roberta-base` |
| `model/deberta/` | DeBERTa-v3 | `microsoft/deberta-v3-base` |
| `model/distilbert/` | DistilBERT | `distilbert-base-uncased` |
| `model/albert/` | ALBERT | `albert-base-v2` |
| `model/xlnet/` | XLNet | `xlnet-base-cased` |

训练时可通过 `--backbone` 切换任意预训练模型或本地权重路径，例如：

```bash
absa-train \
	--config configs/experiments/electra_baseline.yaml \
	--experiment semeval14_laptop \
	--backbone bert-base-uncased
```
