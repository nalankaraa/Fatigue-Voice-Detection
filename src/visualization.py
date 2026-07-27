from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

from configs.config import LABEL2ID, METRIC_KEYS, N_FOLDS
from src.data_loader import AudioItem, get_duration_safe


def plot_data_distribution(items: list[AudioItem], output_path: Path) -> None:
    durations = {label: [] for label in LABEL2ID}
    id_to_label = {value: key for key, value in LABEL2ID.items()}

    for item in items:
        duration = get_duration_safe(item["path"])
        if duration is not None:
            durations[id_to_label[item["label"]]].append(duration)

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    counts = {label: len(values) for label, values in durations.items()}
    axes[0].bar(counts.keys(), counts.values())
    axes[0].set_title("Sınıf Dağılımı")
    axes[0].set_ylabel("Dosya Sayısı")

    for label, values in durations.items():
        if values:
            axes[1].hist(values, bins=20, alpha=0.6, label=label)
    axes[1].axvline(3, linestyle="--", label="3 saniye")
    axes[1].axvline(5, linestyle="--", label="5 saniye")
    axes[1].set_title("Ses Süresi Dağılımı")
    axes[1].legend()

    axes[2].boxplot([durations[label] for label in LABEL2ID], tick_labels=list(LABEL2ID))
    axes[2].set_title("Sınıfa Göre Süre")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_loss_curves(fold_histories: list[dict], final_history: dict, output_path: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    histories = fold_histories + [final_history]

    for index, history in enumerate(histories):
        axes[index].plot(history["train"], label="Train Loss")
        axes[index].plot(history["val"], label="Validation Loss")
        axes[index].set_title(f"Fold {index + 1}" if index < N_FOLDS else "Final Model")
        axes[index].set_xlabel("Epoch")
        axes[index].set_ylabel("Loss")
        axes[index].legend()
        axes[index].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(labels, predictions, output_path: Path) -> None:
    matrix = confusion_matrix(labels, predictions)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        xticklabels=list(LABEL2ID),
        yticklabels=list(LABEL2ID),
        cmap="Blues",
        ax=axis,
    )
    axis.set_xlabel("Tahmin")
    axis.set_ylabel("Gerçek")
    axis.set_title("Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_roc(fold_metrics: list[dict], test_metrics: dict, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 7))
    for index, metrics in enumerate(fold_metrics):
        axis.plot(metrics["fpr"], metrics["tpr"], label=f"Fold {index + 1}")
    axis.plot(test_metrics["fpr"], test_metrics["tpr"], linewidth=2.5, label="Test")
    axis.plot([0, 1], [0, 1], linestyle="--", label="Rastgele")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("ROC Eğrisi")
    axis.legend()
    axis.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_metric_comparison(fold_metrics: list[dict], test_metrics: dict, output_path: Path) -> None:
    cv_means = [np.mean([metrics[key] for metrics in fold_metrics]) for key in METRIC_KEYS]
    cv_stds = [np.std([metrics[key] for metrics in fold_metrics]) for key in METRIC_KEYS]
    test_values = [test_metrics[key] for key in METRIC_KEYS]

    x = np.arange(len(METRIC_KEYS))
    width = 0.35
    figure, axis = plt.subplots(figsize=(13, 6))
    axis.bar(x - width / 2, cv_means, width, yerr=cv_stds, label="CV Ortalama")
    axis.bar(x + width / 2, test_values, width, label="Test")
    axis.set_xticks(x)
    axis.set_xticklabels(METRIC_KEYS)
    axis.set_ylim(0, 1.15)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(figure)
