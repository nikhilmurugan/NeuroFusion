"""
Brain MRI Deep Learning Evaluation Suite for NeuroFusion.
Evaluates the trained MRICNN checkpoint on the untouched holdout test partition (N=120).
Generates confusion matrix, per-class performance charts, sample predictions gallery,
Grad-CAM explainability visualizations, and structured evaluation reports.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn.functional as F

from config.config import Config
from datasets.mri_dataset import get_mri_dataloaders
from models.mri_cnn import MRICNN
from utils.gradcam import generate_gradcam_gallery


def plot_mri_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    accuracy: float,
    save_path: Path,
):
    """Plot and save high-resolution Seaborn confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6), dpi=Config.FIGURE_DPI)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
        cbar_kws={"label": "Sample Count"},
    )

    ax.set_title(
        f"Brain MRI 2D-CNN: Holdout Confusion Matrix\nTest Accuracy: {accuracy:.2f}% (N={cm.sum()} Samples)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Simulated Category", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Simulated Ground Truth", fontsize=10, fontweight="bold", labelpad=8)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved confusion matrix heatmap to: {save_path}")


def plot_mri_per_class_metrics(
    report_dict: Dict[str, Any],
    class_names: List[str],
    save_path: Path,
):
    """Plot grouped bar chart of per-class Precision, Recall, and F1-Scores."""
    classes = class_names
    precisions = [report_dict[c]["precision"] * 100 for c in classes]
    recalls = [report_dict[c]["recall"] * 100 for c in classes]
    f1s = [report_dict[c]["f1-score"] * 100 for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5), dpi=Config.FIGURE_DPI)

    rects1 = ax.bar(x - width, precisions, width, label="Precision", color="#3b82f6", alpha=0.85)
    rects2 = ax.bar(x, recalls, width, label="Recall", color="#10b981", alpha=0.85)
    rects3 = ax.bar(x + width, f1s, width, label="F1-Score", color="#8b5cf6", alpha=0.85)

    ax.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("Brain MRI 2D-CNN: Per-Class Evaluation Metrics (Test Set)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=10, fontweight="600")
    ax.set_ylim(0, 115)
    ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")

    # Add value annotations
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved per-class metrics chart to: {save_path}")


def plot_mri_prediction_gallery(
    image_names: List[str],
    true_labels: List[int],
    pred_labels: List[int],
    probabilities: List[float],
    class_names: Dict[int, str],
    save_path: Path,
    num_samples: int = 8,
):
    """
    Generate an illustrative gallery of sample test predictions showcasing
    both correct predictions and any borderline/misclassified cases.
    """
    # Select samples (balanced selection from test set)
    selected_indices = []
    classes = sorted(class_names.keys())
    per_cls = max(1, num_samples // len(classes))

    for c in classes:
        cls_idx = [i for i, y in enumerate(true_labels) if y == c]
        selected_indices.extend(cls_idx[:per_cls])

    if len(selected_indices) < num_samples:
        selected_indices.extend([i for i in range(len(true_labels)) if i not in selected_indices][: num_samples - len(selected_indices)])

    rows = 2
    cols = 4
    fig, axes = plt.subplots(rows, cols, figsize=(13, 6.5), dpi=Config.FIGURE_DPI)
    axes = axes.flatten()

    for idx, sample_idx in enumerate(selected_indices[:num_samples]):
        img_name = image_names[sample_idx]
        true_lbl = true_labels[sample_idx]
        pred_lbl = pred_labels[sample_idx]
        conf = probabilities[sample_idx] * 100.0

        img_path = Config.MRI_IMAGES_DIR / img_name
        with Image.open(img_path) as raw_img:
            arr = np.array(raw_img.convert("L"))

        is_correct = (true_lbl == pred_lbl)
        color = "#15803d" if is_correct else "#b91c1c"
        status_text = "PASS" if is_correct else "MISMATCH"

        axes[idx].imshow(arr, cmap="gray")
        axes[idx].set_title(
            f"True: {class_names[true_lbl]}\nPred: {class_names[pred_lbl]} ({conf:.1f}%)\n[{status_text}]",
            fontsize=9.5,
            fontweight="bold",
            color=color,
            pad=6,
        )
        axes[idx].axis("off")

    plt.suptitle("NeuroFusion Milestone 03: Brain MRI 2D-CNN Sample Predictions Gallery\n(Grayscale 128×128 Holdout Test Illustrations)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved prediction gallery to: {save_path}")


def evaluate_mri_pipeline():
    """Execute complete evaluation suite on the holdout test partition."""
    Config.ensure_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Config.CHECKPOINTS_DIR / "best_mri_cnn.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint_path}")

    print("=" * 70)
    print(" NEUROFUSION MILESTONE 03: BRAIN MRI MODEL EVALUATION")
    print("=" * 70)

    # 1. Load DataLoaders
    _, _, test_loader, prep_data = get_mri_dataloaders(batch_size=Config.MRI_BATCH_SIZE)
    test_dataset = test_loader.dataset

    # 2. Instantiate and Load Checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MRICNN(
        in_channels=Config.MRI_CHANNELS,
        num_classes=Config.MRI_NUM_CLASSES,
        dropout_rate=0.25,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_params = checkpoint.get("total_parameters", sum(p.numel() for p in model.parameters()))
    print(f" Loaded Checkpoint from: {checkpoint_path}")
    print(f" Best Validation Loss:   {checkpoint.get('val_loss', 0.0):.6f}")
    print(f" Best Validation Acc:    {checkpoint.get('val_acc', 0.0):.2f}%")
    print(f" Total Parameters:       {total_params:,}")
    print(f" Test Set Size:          {len(test_dataset)} samples")
    print("-" * 70)

    # 3. Inference on Untouched Test Set
    all_preds = []
    all_labels = []
    all_confs = []
    total_infer_time = 0.0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            t0 = time.time()
            logits = model(x)
            t1 = time.time()
            total_infer_time += (t1 - t0)

            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            confs = probs.gather(1, preds.unsqueeze(1)).squeeze(1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())
            all_confs.extend(confs.cpu().numpy().tolist())

    n_test = len(all_labels)
    latency_ms_per_sample = (total_infer_time / n_test) * 1000.0

    # 4. Compute Metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100.0
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )[2]

    class_names_list = Config.MRI_CLASS_NAMES
    cm = confusion_matrix(all_labels, all_preds)
    clf_report_dict = classification_report(
        all_labels, all_preds, target_names=class_names_list, output_dict=True, zero_division=0
    )

    print("\n--- Empirical Holdout Test Set Performance ---")
    print(f" Test Accuracy:          {accuracy:.2f}%")
    print(f" Macro Precision:        {macro_prec:.4f}")
    print(f" Macro Recall:           {macro_rec:.4f}")
    print(f" Macro F1-Score:         {macro_f1:.4f}")
    print(f" Weighted F1-Score:      {weighted_f1:.4f}")
    print(f" Inference Latency:      {latency_ms_per_sample:.3f} ms / sample (CPU)")
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names_list, zero_division=0))

    # 5. Export Reports
    # JSON report
    eval_json_path = Config.REPORTS_DIR / "mri_model_evaluation.json"
    eval_summary = {
        "model_key": "mri_cnn",
        "architecture": "Brain MRI 2D-CNN",
        "best_epoch": checkpoint.get("epoch", 0),
        "best_val_loss": checkpoint.get("val_loss", 0.0),
        "best_val_acc": checkpoint.get("val_acc", 0.0),
        "parameters_count": total_params,
        "training_time_seconds": checkpoint.get("training_time_seconds", 0.0),
        "test_samples": n_test,
        "test_accuracy": accuracy / 100.0,
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "inference_latency_ms_per_sample": round(latency_ms_per_sample, 3),
        "classification_report": clf_report_dict,
        "confusion_matrix": cm.tolist(),
        "class_mapping": Config.MRI_CLASSES,
    }
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"[INFO] Saved evaluation JSON report to: {eval_json_path}")

    # CSV report
    eval_csv_path = Config.REPORTS_DIR / "mri_model_evaluation.csv"
    report_rows = []
    for cls_name in class_names_list:
        report_rows.append({
            "class": cls_name,
            "precision": round(clf_report_dict[cls_name]["precision"], 4),
            "recall": round(clf_report_dict[cls_name]["recall"], 4),
            "f1_score": round(clf_report_dict[cls_name]["f1-score"], 4),
            "support": int(clf_report_dict[cls_name]["support"]),
        })
    pd.DataFrame(report_rows).to_csv(eval_csv_path, index=False)
    print(f"[INFO] Saved evaluation CSV report to: {eval_csv_path}")

    # 6. Generate Visualizations
    cm_path = Config.RESULTS_MRI_DIR / "mri_cnn_confusion_matrix.png"
    plot_mri_confusion_matrix(cm, class_names_list, accuracy, cm_path)

    per_class_path = Config.RESULTS_MRI_DIR / "mri_per_class_metrics.png"
    plot_mri_per_class_metrics(clf_report_dict, class_names_list, per_class_path)

    pred_gallery_path = Config.RESULTS_MRI_DIR / "mri_prediction_gallery.png"
    plot_mri_prediction_gallery(
        image_names=test_dataset.image_names,
        true_labels=all_labels,
        pred_labels=all_preds,
        probabilities=all_confs,
        class_names=Config.MRI_CLASSES,
        save_path=pred_gallery_path,
        num_samples=8,
    )

    # 7. Generate Grad-CAM Explainability Gallery
    gradcam_gallery_path = Config.RESULTS_MRI_DIR / "mri_gradcam_gallery.png"
    generate_gradcam_gallery(
        model=model,
        test_dataset=test_dataset,
        class_names=Config.MRI_CLASSES,
        device=device,
        save_path=gradcam_gallery_path,
        samples_per_class=1,
    )

    print("=" * 70)
    print("BRAIN MRI EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)
    return eval_summary


if __name__ == "__main__":
    evaluate_mri_pipeline()
