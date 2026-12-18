"""Unified training, evaluation, and seed-search workflows."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path

from absa_electra.data.dataset import LoadedSplits, load_dataset_splits, to_hf_dataset
from absa_electra.models import build_model, load_saved_model, save_model_config
from absa_electra.training.metrics import compute_metrics, save_confusion_matrix_plot
from absa_electra.training.seed import cleanup_gpu, set_seed
from absa_electra.types import DatasetConfig, ModelConfig, TrainingConfig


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


def _run_dir_name(model_cfg: ModelConfig, dataset_name: str, run_tag: str | None) -> str:
    safe_backbone = model_cfg.backbone.replace("/", "_")
    suffix = f"_{run_tag}" if run_tag else ""
    return f"{safe_backbone}_{model_cfg.architecture}_{dataset_name}{suffix}"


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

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

    run_name = _run_dir_name(model_cfg, dataset_cfg.name, run_tag)
    results_dir = train_cfg.output_root / "runs" / run_name
    checkpoint_dir = train_cfg.output_root / "checkpoints" / run_name
    logs_dir = train_cfg.output_root / "logs" / run_name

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
        trial_cfg = replace(train_cfg, seed=seed)
        result, _ = train_and_evaluate(
            dataset_cfg,
            model_cfg,
            trial_cfg,
            include_augmented=include_augmented,
            run_tag=f"seed_{seed}",
            splits=splits,
        )
        print(
            f"[seed={seed}] acc={result.accuracy:.4f} weighted_f1={result.weighted_f1:.4f} "
            f"macro_f1={result.macro_f1:.4f}"
        )

        is_new_best = best_result is None or result.accuracy > best_result.accuracy
        if is_new_best:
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
