"""
EEG Model Evaluation Suite for NeuroFusion.
Evaluates trained EEG 1D-CNN and EEG CNN-BiLSTM checkpoints on the untouched test split,
computes metrics (Accuracy, Macro/Per-Class Precision, Recall, F1), measures inference latency,
and generates confusion matrices and comparison charts.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn

from config.config import Config
from datasets.eeg_dataset import get_eeg_dataloaders
from models.eeg_cnn import EEG1DCNN
from models.eeg_cnn_bilstm import EEGCNNBiLSTM


def load_model_from_checkpoint(
    checkpoint_path: Path,
    architecture_cls: Any,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load model architecture and weights from checkpoint file."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = architecture_cls(
        in_channels=Config.EEG_NUM_CHANNELS,
        num_classes=Config.EEG_NUM_CLASSES,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def evaluate_model_on_test_set(
    model: nn.Module,
    test_loader: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Run inference on test set and calculate empirical classification metrics
    and per-sample inference latency.
    """
    all_preds = []
    all_targets = []
    all_probs = []

    # Warmup pass
    dummy = torch.randn(1, Config.EEG_NUM_CHANNELS, Config.EEG_TIME_POINTS, device=device)
    for _ in range(5):
        _ = model(dummy)

    # Inference timing over all test samples
    start_time = time.perf_counter()
    sample_count = 0

    for x_batch, y_batch in test_loader:
        x_batch = x_batch.to(device)
        logits = model(x_batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        all_probs.append(probs)
        all_preds.extend(preds.tolist())
        all_targets.extend(y_batch.numpy().tolist())
        sample_count += len(y_batch)

    total_latency_sec = time.perf_counter() - start_time
    avg_latency_ms = (total_latency_sec / sample_count) * 1000.0

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    all_probs = np.concatenate(all_probs, axis=0)

    # Compute metrics
    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    target_names = [Config.EEG_CLASSES[i] for i in sorted(Config.EEG_CLASSES.keys())]
    clf_report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    conf_mat = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": clf_report,
        "confusion_matrix": conf_mat.tolist(),
        "total_test_samples": int(sample_count),
        "inference_latency_ms_per_sample": float(round(avg_latency_ms, 3)),
        "predictions": [int(p) for p in y_pred],
        "ground_truth": [int(t) for t in y_true],
    }


def plot_confusion_matrix(
    conf_matrix: List[List[int]],
    model_name: str,
    save_path: Path,
):
    """Plot and save a styled confusion matrix heatmap."""
    labels = [Config.EEG_CLASSES[i] for i in sorted(Config.EEG_CLASSES.keys())]
    mat = np.array(conf_matrix)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    sns.heatmap(
        mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title(f"Confusion Matrix — {model_name}\n(Test Set: N={mat.sum()})", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("Ground Truth Label", fontsize=10, fontweight="bold")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_charts(
    comparison_df: pd.DataFrame,
    save_dir: Path,
):
    """Generate comparative visualization charts between evaluated architectures."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    # 1. Performance metrics bar chart
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    metric_cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    x = np.arange(len(metrics))
    width = 0.35

    m1 = comparison_df.iloc[0]
    m2 = comparison_df.iloc[1]

    vals1 = [m1[c] * 100 for c in metric_cols]
    vals2 = [m2[c] * 100 for c in metric_cols]

    rects1 = axes[0].bar(x - width / 2, vals1, width, label=m1["architecture"], color="#2563eb", edgecolor="black", alpha=0.85)
    rects2 = axes[0].bar(x + width / 2, vals2, width, label=m2["architecture"], color="#7c3aed", edgecolor="black", alpha=0.85)

    axes[0].set_title("Test Set Classification Performance Comparison", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Score (%)", fontsize=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 115)
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Add value annotations
    for rect in rects1:
        h = rect.get_height()
        axes[0].text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        axes[0].text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # 2. Computational efficiency: Parameters vs Inference Latency
    models = comparison_df["architecture"].tolist()
    params_k = [p / 1000 for p in comparison_df["parameters_count"]]
    latencies = comparison_df["inference_latency_ms"].tolist()

    ax2 = axes[1]
    ax2_twin = ax2.twinx()

    x_models = np.arange(len(models))
    w = 0.35

    bar1 = ax2.bar(x_models - w / 2, params_k, w, label="Parameters (K)", color="#059669", alpha=0.85, edgecolor="black")
    bar2 = ax2_twin.bar(x_models + w / 2, latencies, w, label="Latency (ms/sample)", color="#d97706", alpha=0.85, edgecolor="black")

    ax2.set_title("Computational Efficiency & Complexity Comparison", fontsize=11, fontweight="bold")
    ax2.set_xticks(x_models)
    ax2.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Trainable Parameters (Thousands)", fontsize=10, color="#059669", fontweight="bold")
    ax2_twin.set_ylabel("Inference Latency (ms / sample)", fontsize=10, color="#d97706", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Combine legends
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    plt.suptitle("NeuroFusion EEG Benchmark: 1D-CNN vs CNN-BiLSTM on Untouched Test Set",
                 fontsize=13, fontweight="bold", y=1.00)
    plt.tight_layout()
    comp_plot_path = save_dir / "eeg_model_comparison_metrics.png"
    fig.savefig(comp_plot_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def run_eeg_evaluation_pipeline() -> Dict[str, Any]:
    """Execute evaluation for both trained model checkpoints on the test partition."""
    Config.ensure_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, _ = get_eeg_dataloaders(
        batch_size=Config.EEG_BATCH_SIZE, seed=Config.SEED
    )

    models_config = [
        ("eeg_cnn", "EEG 1D-CNN", EEG1DCNN),
        ("eeg_cnn_bilstm", "EEG CNN-BiLSTM", EEGCNNBiLSTM),
    ]

    evaluation_results = {}
    summary_records = []

    for key, name, model_cls in models_config:
        ckpt_path = Config.CHECKPOINTS_DIR / f"best_{key}.pt"
        if not ckpt_path.exists():
            print(f"[!] Checkpoint for {name} does not exist at {ckpt_path}. Skipping.")
            continue

        model, ckpt_data = load_model_from_checkpoint(ckpt_path, model_cls, device)
        eval_metrics = evaluate_model_on_test_set(model, test_loader, device)

        # Plot confusion matrix
        cm_path = Config.RESULTS_EEG_DIR / f"{key}_confusion_matrix.png"
        plot_confusion_matrix(eval_metrics["confusion_matrix"], name, cm_path)

        evaluation_results[key] = {
            "model_key": key,
            "architecture": name,
            "best_epoch": ckpt_data["best_epoch"],
            "best_val_loss": ckpt_data["best_val_loss"],
            "best_val_acc": ckpt_data["best_val_acc"],
            "parameters_count": ckpt_data["parameters_count"],
            "training_time_seconds": ckpt_data["training_time_seconds"],
            "test_accuracy": eval_metrics["accuracy"],
            "macro_precision": eval_metrics["macro_precision"],
            "macro_recall": eval_metrics["macro_recall"],
            "macro_f1": eval_metrics["macro_f1"],
            "weighted_f1": eval_metrics["weighted_f1"],
            "inference_latency_ms_per_sample": eval_metrics["inference_latency_ms_per_sample"],
            "classification_report": eval_metrics["classification_report"],
            "confusion_matrix": eval_metrics["confusion_matrix"],
            "test_samples": eval_metrics["total_test_samples"],
        }

        summary_records.append({
            "model_key": key,
            "architecture": name,
            "accuracy": eval_metrics["accuracy"],
            "macro_precision": eval_metrics["macro_precision"],
            "macro_recall": eval_metrics["macro_recall"],
            "macro_f1": eval_metrics["macro_f1"],
            "weighted_f1": eval_metrics["weighted_f1"],
            "parameters_count": ckpt_data["parameters_count"],
            "training_time_sec": ckpt_data["training_time_seconds"],
            "inference_latency_ms": eval_metrics["inference_latency_ms_per_sample"],
        })

        print(f"\n[+] {name} Evaluation:")
        print(f"    Test Accuracy:     {eval_metrics['accuracy']*100:.2f}%")
        print(f"    Macro F1-Score:    {eval_metrics['macro_f1']*100:.2f}%")
        print(f"    Macro Precision:   {eval_metrics['macro_precision']*100:.2f}%")
        print(f"    Macro Recall:      {eval_metrics['macro_recall']*100:.2f}%")
        print(f"    Inference Latency: {eval_metrics['inference_latency_ms_per_sample']:.3f} ms/sample")
        print(f"    Confusion Matrix:\n{np.array(eval_metrics['confusion_matrix'])}")

    if summary_records:
        df = pd.DataFrame(summary_records)
        csv_path = Config.REPORTS_DIR / "eeg_model_evaluation.csv"
        df.to_csv(csv_path, index=False)

        json_path = Config.REPORTS_DIR / "eeg_model_evaluation.json"
        with open(json_path, "w") as f:
            json.dump(evaluation_results, f, indent=2)

        if len(summary_records) >= 2:
            plot_model_comparison_charts(df, Config.RESULTS_EEG_DIR)

        print("\n" + "=" * 60)
        print("EEG MODEL BENCHMARK SUMMARY (TEST SET)")
        print("=" * 60)
        print(df.to_string(index=False))
        print("=" * 60)

    return evaluation_results


if __name__ == "__main__":
    run_eeg_evaluation_pipeline()
