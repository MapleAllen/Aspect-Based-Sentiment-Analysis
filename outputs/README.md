# 实验输出与模型权重占位目录

本目录用于存放训练生成的模型权重、评估混淆矩阵和注意力可视化图表。权重文件体积较大，已通过 `.gitignore` 排除在 Git 版本控制之外，仅保留各对比实验的目录占位结构。

```text
outputs/
├── checkpoints/
│   ├── electra_baseline/               # ELECTRA 基线分类模型权重
│   ├── electra_bilstm/                 # ELECTRA + BiLSTM 模型权重
│   ├── electra_bigru/                  # ELECTRA + BiGRU 模型权重
│   └── electra_interactive_attention/  # ELECTRA + BiLSTM + 交互注意力模型权重
└── visualizations/                     # 注意力热力图、柱状图与多方面对比图（PDF/PNG）
```

每个模型对应的完整超参数配置位于 `configs/experiments/` 目录。
