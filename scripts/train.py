import time

import numpy as np
import torch
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold, train_test_split

from configs.config import (
    DATA_DIR,
    FIGURES_DIR,
    FINAL_VALIDATION_RATIO,
    METRIC_KEYS,
    MODEL_DIR,
    N_FOLDS,
    SEED,
)
from src.data_loader import load_audio_paths, split_dataset
from src.evaluator import evaluate_test_set
from src.metrics import full_metrics
from src.preprocessing import load_processor, preprocess_dataset
from src.trainer import build_trainer
from src.utils import create_output_directories, save_json, set_seed
from src.visualization import (
    plot_confusion_matrix,
    plot_data_distribution,
    plot_loss_curves,
    plot_metric_comparison,
    plot_roc,
)


def main() -> None:
    create_output_directories()
    set_seed()

    items = load_audio_paths(DATA_DIR)
    if not items:
        raise RuntimeError(f"Veri bulunamadı: {DATA_DIR}")

    plot_data_distribution(items, FIGURES_DIR / "data_distribution.png")
    trainval_items, test_items = split_dataset(items)
    trainval_labels = [item["label"] for item in trainval_items]

    processor = load_processor()
    trainval_processed = preprocess_dataset(trainval_items, processor)
    test_processed = preprocess_dataset(test_items, processor)

    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    x = np.arange(len(trainval_processed))
    y = np.array(trainval_labels)

    fold_metrics: list[dict] = []
    fold_histories: list[dict] = []
    total_cv_time = 0.0

    for fold_index, (train_indices, validation_indices) in enumerate(splitter.split(x, y), start=1):
        train_dataset = Dataset.from_list([trainval_processed[i] for i in train_indices])
        validation_dataset = Dataset.from_list([trainval_processed[i] for i in validation_indices])
        trainer, callback = build_trainer(
            train_dataset,
            validation_dataset,
            MODEL_DIR / f"fold_{fold_index}",
        )

        start = time.time()
        trainer.train()
        train_time = time.time() - start
        total_cv_time += train_time

        output = trainer.predict(validation_dataset)
        predictions = np.argmax(output.predictions, axis=-1)
        probabilities = torch.softmax(torch.tensor(output.predictions), dim=-1).numpy()[:, 1]
        metrics = full_metrics(output.label_ids, predictions, probabilities)
        metrics["train_time"] = train_time
        fold_metrics.append(metrics)
        fold_histories.append({"train": callback.train_losses, "val": callback.eval_losses})

        print(f"Fold {fold_index}")
        for key in METRIC_KEYS:
            print(f"  {key}: {metrics[key]:.4f}")

    final_train, final_validation = train_test_split(
        trainval_processed,
        test_size=FINAL_VALIDATION_RATIO,
        random_state=SEED,
        stratify=trainval_labels,
    )
    final_trainer, final_callback = build_trainer(
        Dataset.from_list(final_train),
        Dataset.from_list(final_validation),
        MODEL_DIR / "final",
    )

    final_start = time.time()
    final_trainer.train()
    final_train_time = time.time() - final_start
    final_trainer.save_model(MODEL_DIR / "final")
    processor.save_pretrained(MODEL_DIR / "final")

    test_metrics, test_labels, test_predictions, inference_time_ms = evaluate_test_set(
        final_trainer,
        test_processed,
    )

    plot_loss_curves(
        fold_histories,
        {"train": final_callback.train_losses, "val": final_callback.eval_losses},
        FIGURES_DIR / "loss_curves.png",
    )
    plot_confusion_matrix(test_labels, test_predictions, FIGURES_DIR / "confusion_matrix.png")
    plot_roc(fold_metrics, test_metrics, FIGURES_DIR / "roc_curve.png")
    plot_metric_comparison(fold_metrics, test_metrics, FIGURES_DIR / "metrics_comparison.png")

    serializable_folds = []
    for metrics in fold_metrics:
        serializable_folds.append({
            key: value
            for key, value in metrics.items()
            if key not in {"fpr", "tpr"}
        })
    serializable_test = {
        key: value for key, value in test_metrics.items() if key not in {"fpr", "tpr"}
    }
    save_json(
        {
            "fold_metrics": serializable_folds,
            "test_metrics": serializable_test,
            "total_cv_time_seconds": total_cv_time,
            "final_train_time_seconds": final_train_time,
            "inference_time_ms": inference_time_ms,
        },
        FIGURES_DIR.parent / "metrics" / "results.json",
    )


if __name__ == "__main__":
    main()
