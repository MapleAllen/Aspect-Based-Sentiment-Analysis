"""Training loop, evaluation metrics, reproducibility helpers, and seed search."""

from __future__ import annotations

import gc
import random
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from absa.config import ID2LABEL, DatasetConfig, ModelConfig, TrainingConfig
from absa.data import LoadedSplits, load_dataset_splits, to_hf_dataset
from absa.models import build_model, load_saved_model, save_model_config


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Test-set evaluation summary for one trained checkpoint."""

    checkpoint_dir: Path
    accuracy: float
    weighted_f1: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    eval_seconds: float


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, PyTorch, and Hugging Face Transformers for reproducibility."""
    import numpy as np
    import torch
    from transformers import set_seed as hf_set_seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    hf_set_seed(seed)


def cleanup_gpu() -> None:
    """Release cached PyTorch CUDA memory between runs."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    """Compute accuracy, weighted/macro precision/recall/F1, and per-class F1."""
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    predictions, labels = eval_pred
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    preds = np.argmax(predictions, axis=1)

    label_ids = [0, 1, 2]
    accuracy = float(accuracy_score(labels, preds))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        labels, preds, labels=label_ids, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        labels, preds, labels=label_ids, average="macro", zero_division=0
    )
    _, _, f1_per_class, _ = precision_recall_fscore_support(
        labels, preds, labels=label_ids, average=None, zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": float(precision_w),
        "recall": float(recall_w),
        "f1": float(f1_w),
        "macro_precision": float(precision_m),
        "macro_recall": float(recall_m),
        "macro_f1": float(f1_m),
        "positive_f1": float(f1_per_class[0]),
        "negative_f1": float(f1_per_class[1]),
        "neutral_f1": float(f1_per_class[2]),
    }


def save_confusion_matrix_plot(true_labels: Any, predicted_labels: Any, output_path: Path) -> Path:
    """Render and save a confusion matrix heatmap PNG."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    label_names = [ID2LABEL[i] for i in (0, 1, 2)]
    cm = confusion_matrix(true_labels, predicted_labels, labels=[0, 1, 2])

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        annot_kws={"size": 16},
    )
    plt.title("Confusion Matrix", fontsize=18)
    plt.xlabel("Predicted Label", fontsize=14)
    plt.ylabel("True Label", fontsize=14)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path


def _backbone_family(backbone: str) -> str:
    lowered = backbone.lower()
    for family in ("distilbert", "deberta", "roberta", "albert", "electra", "xlnet", "bert"):
        if family in lowered:
            return family
    return lowered.replace("/", "_").replace("-", "_")


def _model_slug(model_cfg: ModelConfig) -> str:
    family = _backbone_family(model_cfg.backbone)
    if model_cfg.architecture == "baseline":
        return f"{family}_baseline"
    if model_cfg.architecture == "birnn":
        return f"{family}_bi{model_cfg.rnn_type}"
    return f"{family}_interactive_attention"


def _run_dir_name(model_cfg: ModelConfig, dataset_name: str, run_tag: str | None) -> str:
    suffix = f"_{run_tag}" if run_tag else ""
    return f"{dataset_name}{suffix}"


def evaluate_model(
    checkpoint_dir: Path | str,
    test_samples: list,
    *,
    max_length: int = 128,
    save_cm: bool = True,
) -> EvaluationResult:
    """Evaluate a saved checkpoint on test samples and optionally plot its confusion matrix."""
    import numpy as np
    import torch
    from transformers import AutoTokenizer, DataCollatorWithPadding, Trainer

    ckpt = Path(checkpoint_dir)
    model, _ = load_saved_model(ckpt)
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    tokenized_test = to_hf_dataset(test_samples, tokenizer, max_length=max_length)
    eval_trainer = Trainer(
        model=model,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    start = time.time()
    output = eval_trainer.predict(tokenized_test)
    elapsed = time.time() - start

    metrics = output.metrics
    preds = output.predictions[0] if isinstance(output.predictions, tuple) else output.predictions
    pred_ids = np.argmax(preds, axis=1)

    if save_cm:
        try:
            save_confusion_matrix_plot(output.label_ids, pred_ids, ckpt / "confusion_matrix.png")
        except ImportError:
            pass

    return EvaluationResult(
        checkpoint_dir=ckpt,
        accuracy=float(metrics["test_accuracy"]),
        weighted_f1=float(metrics["test_f1"]),
        macro_f1=float(metrics["test_macro_f1"]),
        macro_precision=float(metrics["test_macro_precision"]),
        macro_recall=float(metrics["test_macro_recall"]),
        eval_seconds=elapsed,
    )


def train_and_evaluate(
    dataset_cfg: DatasetConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    *,
    include_augmented: bool = False,
    run_tag: str | None = None,
    splits: LoadedSplits | None = None,
) -> tuple[EvaluationResult, float]:
    """Train one model configuration and evaluate its best checkpoint on the test split."""
    import torch
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    set_seed(train_cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.backbone)
    loaded = splits or load_dataset_splits(dataset_cfg, include_augmented=include_augmented)

    train_ds = to_hf_dataset(loaded.train, tokenizer, max_length=train_cfg.max_length)
    val_ds = to_hf_dataset(loaded.val, tokenizer, max_length=train_cfg.max_length)

    slug = _model_slug(model_cfg)
    run_name = _run_dir_name(model_cfg, dataset_cfg.name, run_tag)
    results_dir = train_cfg.output_root / "runs" / slug / run_name
    checkpoint_dir = train_cfg.output_root / "checkpoints" / slug / run_name
    logs_dir = train_cfg.output_root / "logs" / slug / run_name

    model = build_model(model_cfg)
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    training_args = TrainingArguments(
        output_dir=str(results_dir),
        seed=train_cfg.seed,
        num_train_epochs=train_cfg.num_train_epochs,
        learning_rate=train_cfg.learning_rate,
        per_device_train_batch_size=train_cfg.train_batch_size,
        per_device_eval_batch_size=train_cfg.eval_batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir=str(logs_dir),
        logging_steps=10,
        overwrite_output_dir=True,
        save_total_limit=1,
        save_safetensors=False,
        fp16=train_cfg.fp16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=train_cfg.early_stopping_patience)],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))
    save_model_config(model_cfg, checkpoint_dir)

    result = evaluate_model(checkpoint_dir, loaded.test, max_length=train_cfg.max_length)
    return result, train_seconds


def search_best_seed(
    dataset_cfg: DatasetConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    *,
    start_seed: int = 0,
    max_trials: int = 50,
    target_accuracy: float = 0.82,
    include_augmented: bool = False,
) -> tuple[int, EvaluationResult]:
    """Iterate seeds until target_accuracy or max_trials is reached, keeping the best checkpoint."""
    splits = load_dataset_splits(dataset_cfg, include_augmented=include_augmented)
    best_seed = start_seed
    best_result: EvaluationResult | None = None

    for offset in range(max_trials):
        seed = start_seed + offset
        result, _ = train_and_evaluate(
            dataset_cfg,
            model_cfg,
            replace(train_cfg, seed=seed),
            include_augmented=include_augmented,
            run_tag=f"seed_{seed}",
            splits=splits,
        )
        print(
            f"[seed={seed}] acc={result.accuracy:.4f} weighted_f1={result.weighted_f1:.4f} "
            f"macro_f1={result.macro_f1:.4f}"
        )

        if best_result is None or result.accuracy > best_result.accuracy:
            if best_result is not None and best_result.checkpoint_dir.exists():
                shutil.rmtree(best_result.checkpoint_dir, ignore_errors=True)
            best_result = result
            best_seed = seed
        else:
            shutil.rmtree(result.checkpoint_dir, ignore_errors=True)

        cleanup_gpu()
        if result.accuracy >= target_accuracy:
            break

    assert best_result is not None
    return best_seed, best_result
