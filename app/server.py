"""
NeuroFusion Application Server
==============================
Production Flask application powering the NeuroFusion Analytics Platform.
Features real-time data exploration, interactive charting, publication metrics,
and live CPU inference for EEG, Brain MRI, and Adaptive Multimodal Feature Fusion.
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from PIL import Image
from flask import Flask, render_template, jsonify, send_from_directory, request

import torch
import torch.nn.functional as F

from config.config import Config
from utils.data_loader import load_eeg_dataset, load_mri_metadata
from utils.validation import run_full_validation

# Initialize Flask Application
app = Flask(
    __name__,
    template_folder=str(Config.PROJECT_ROOT / "templates"),
    static_folder=str(Config.PROJECT_ROOT / "static"),
)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "neurofusion-dev-secret-key-2026")

print("[INFO] Initializing NeuroFusion application server...")

# Preload Dataset Metadata and Core Arrays into Memory
try:
    eeg_signals, eeg_labels, eeg_metadata, eeg_preview = load_eeg_dataset()
    print(f"[INFO] Loaded EEG signals {eeg_signals.shape} and {len(eeg_labels)} labels.")
except Exception as e:
    print(f"[WARN] Failed to load EEG dataset: {e}")
    eeg_signals, eeg_labels, eeg_metadata, eeg_preview = None, None, None, None

try:
    mri_metadata = load_mri_metadata()
    print(f"[INFO] Loaded MRI metadata for {len(mri_metadata)} images.")
except Exception as e:
    print(f"[WARN] Failed to load MRI metadata: {e}")
    mri_metadata = None

# Validation report cache
val_report_path = Config.REPORTS_DIR / "dataset_validation_report.json"
if not val_report_path.exists():
    print("[INFO] Validation report not found. Generating now...")
    validation_report = run_full_validation()
else:
    with open(val_report_path, "r", encoding="utf-8") as f:
        validation_report = json.load(f)


# ==============================================================================
# Helper Functions
# ==============================================================================

def _safe_load_json(filename: str) -> dict:
    """Helper to safely read a JSON report file."""
    p = Config.REPORTS_DIR / filename
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load {filename}: {e}")
    return {}


# ==============================================================================
# Static Asset Routes
# ==============================================================================

@app.route("/results/<path:filename>")
def serve_results(filename: str):
    """Serve generated visual analysis plots from results directory."""
    return send_from_directory(Config.RESULTS_DIR, filename)


@app.route("/mri-images/<path:filename>")
def serve_mri_image(filename: str):
    """Serve synthetic MRI images directly from MRI_like/images directory."""
    return send_from_directory(Config.MRI_IMAGES_DIR, filename)


# ==============================================================================
# Web Page Routes
# ==============================================================================

@app.route("/")
def page_overview():
    """Main dashboard overview page."""
    eeg_stats = validation_report.get("eeg", {})
    mri_stats = validation_report.get("mri", {})
    pipeline_status = validation_report.get("overall_status", "UNKNOWN")

    eeg_classes = {
        "Normal": 240,
        "Seizure-like": 240,
        "Artifact-like": 240,
    }

    mri_classes = {
        "Normal": 200,
        "Glioma-like": 200,
        "Meningioma-like": 200,
        "Pituitary-like": 200,
    }

    return render_template(
        "overview.html",
        active_page="overview",
        eeg_stats=eeg_stats,
        mri_stats=mri_stats,
        eeg_classes=eeg_classes,
        mri_classes=mri_classes,
        pipeline_status=pipeline_status,
        validation_report=validation_report,
    )


@app.route("/eeg")
def page_eeg():
    """Interactive EEG signal analysis & frequency exploration page."""
    return render_template("eeg.html", active_page="eeg")


@app.route("/mri")
def page_mri():
    """Brain MRI image inspection & class distribution page."""
    return render_template("mri.html", active_page="mri")


@app.route("/models")
def page_models():
    """Deep learning architectures, validation tracking, and model lab page."""
    eeg_eval = _safe_load_json("eeg_model_evaluation.json")
    mri_eval = _safe_load_json("mri_model_evaluation.json")
    fusion_eval = _safe_load_json("fusion_model_evaluation.json")
    ablation = _safe_load_json("fusion_ablation_study.json")
    paired_prep = _safe_load_json("paired_preprocessing_config.json")

    return render_template(
        "models.html",
        active_page="models",
        eeg_eval=eeg_eval,
        mri_eval=mri_eval,
        fusion_eval=fusion_eval,
        ablation=ablation,
        paired_prep=paired_prep,
    )


@app.route("/benchmarking")
def page_benchmarking():
    """Comprehensive Model Benchmarking & Statistical Analysis page (Milestone 05)."""
    benchmark_metrics = _safe_load_json("benchmark_comprehensive_metrics.json")
    statistical_analysis = _safe_load_json("benchmark_statistical_analysis.json")
    robustness_analysis = _safe_load_json("benchmark_robustness_analysis.json")
    modality_contributions = _safe_load_json("benchmark_modality_contributions.json")
    computational_profile = _safe_load_json("benchmark_computational_profile.json")
    ablation_summary = _safe_load_json("benchmark_ablation_summary.json")

    return render_template(
        "benchmarking.html",
        active_page="benchmarking",
        benchmark_metrics=benchmark_metrics,
        statistical_analysis=statistical_analysis,
        robustness_analysis=robustness_analysis,
        modality_contributions=modality_contributions,
        computational_profile=computational_profile,
        ablation_summary=ablation_summary,
    )


@app.route("/research")
def page_research():
    """Research and theoretical documentation page."""
    return render_template("research.html", active_page="research")


# ==============================================================================
# Model Evaluation & Exploration REST APIs
# ==============================================================================

@app.route("/api/status")
@app.route("/api/stats")
def api_stats():
    """Return high-level summary statistics across both modalities."""
    return jsonify({
        "success": True,
        "project": "NeuroFusion",
        "eeg": {
            "samples": len(eeg_signals) if eeg_signals is not None else 720,
            "channels": Config.EEG_NUM_CHANNELS,
            "time_points": Config.EEG_TIME_POINTS,
            "sampling_rate_hz": Config.EEG_SAMPLING_RATE_HZ,
            "classes": Config.EEG_CLASSES,
        },
        "mri": {
            "images": len(mri_metadata) if mri_metadata is not None else 800,
            "dimensions": [Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT],
            "channels": Config.MRI_CHANNELS,
            "classes": Config.MRI_CLASSES,
        },
        "validation_status": validation_report.get("overall_status", "UNKNOWN"),
    })


@app.route("/api/eeg/sample/<int:sample_id>")
def api_eeg_sample(sample_id: int):
    """Return time-series vectors for a specific EEG sample."""
    if eeg_signals is None or sample_id < 0 or sample_id >= len(eeg_signals):
        return jsonify({"success": False, "error": f"Invalid sample_id: {sample_id}"}), 404

    sample_signal = eeg_signals[sample_id]
    label_id = int(eeg_labels[sample_id])
    class_name = Config.EEG_CLASSES.get(label_id, "unknown")
    time_axis = (np.arange(Config.EEG_TIME_POINTS) / Config.EEG_SAMPLING_RATE_HZ).tolist()

    channels_data = [
        sample_signal[ch].round(4).tolist()
        for ch in range(Config.EEG_NUM_CHANNELS)
    ]

    return jsonify({
        "success": True,
        "sample_id": sample_id,
        "label_id": label_id,
        "class_name": class_name,
        "time": time_axis,
        "channels": channels_data,
        "channel_names": Config.EEG_CHANNEL_NAMES,
    })


@app.route("/api/mri/images")
def api_mri_images():
    """Return filtered or paginated list of synthetic MRI images with metadata."""
    if mri_metadata is None:
        return jsonify({"success": False, "error": "MRI metadata unavailable"}), 500

    cls_filter = request.args.get("filter", "all").strip().lower()
    limit = int(request.args.get("limit", 32))

    df = mri_metadata
    if cls_filter != "all":
        df = df[df["label"] == cls_filter]

    sampled_df = df.head(limit)
    records = sampled_df.to_dict(orient="records")

    return jsonify({
        "success": True,
        "total_available": len(df),
        "count_returned": len(records),
        "filter": cls_filter,
        "images": records,
    })


@app.route("/api/mri/image-stats/<path:image_name>")
def api_mri_image_stats(image_name: str):
    """Compute and return live pixel statistics and histogram for a single MRI image."""
    img_path = Config.MRI_IMAGES_DIR / image_name
    if not img_path.exists():
        return jsonify({"success": False, "error": "Image file not found"}), 404

    try:
        with Image.open(img_path) as img:
            arr = np.array(img.convert("L"), dtype=np.float32)

        hist, bin_edges = np.histogram(arr, bins=16, range=(0, 256))

        return jsonify({
            "success": True,
            "image_name": image_name,
            "min": int(arr.min()),
            "max": int(arr.max()),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "histogram": {
                "counts": hist.tolist(),
                "bins": [int(b) for b in bin_edges[:-1]],
            },
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/models/eeg")
def api_models_eeg():
    """Return JSON evaluation metrics for trained EEG models."""
    data = _safe_load_json("eeg_model_evaluation.json")
    if not data:
        return jsonify({"success": False, "error": "EEG models not yet evaluated"}), 404
    return jsonify({"success": True, "models": data})


@app.route("/api/models/mri")
def api_models_mri():
    """Return JSON evaluation metrics for trained Brain MRI 2D-CNN model."""
    data = _safe_load_json("mri_model_evaluation.json")
    if not data:
        return jsonify({"success": False, "error": "MRI model not yet evaluated"}), 404
    return jsonify({"success": True, "model": data})


@app.route("/api/models/fusion")
def api_models_fusion():
    """Return JSON evaluation metrics for all 5 Multimodal Fusion ablation models."""
    data = _safe_load_json("fusion_model_evaluation.json")
    if not data:
        return jsonify({"success": False, "error": "Fusion models not yet evaluated"}), 404
    return jsonify({"success": True, "models": data})


@app.route("/api/models/ablation")
def api_models_ablation():
    """Return JSON summary of Multimodal Feature Fusion ablation study."""
    data = _safe_load_json("fusion_ablation_study.json")
    if not data:
        return jsonify({"success": False, "error": "Ablation study report not found"}), 404
    return jsonify({"success": True, "ablation": data})


# ==============================================================================
# Benchmarking REST APIs (Milestone 05)
# ==============================================================================

@app.route("/api/benchmarking/metrics")
def api_benchmarking_metrics():
    """Return JSON standardized evaluation metrics across all 8 models."""
    data = _safe_load_json("benchmark_comprehensive_metrics.json")
    if not data:
        return jsonify({"success": False, "error": "Benchmark metrics report not found"}), 404
    return jsonify({"success": True, "models": data})


@app.route("/api/benchmarking/statistics")
def api_benchmarking_statistics():
    """Return JSON statistical analysis including bootstrap CIs and McNemar paired tests."""
    data = _safe_load_json("benchmark_statistical_analysis.json")
    if not data:
        return jsonify({"success": False, "error": "Statistical analysis report not found"}), 404
    return jsonify({"success": True, "statistics": data})


@app.route("/api/benchmarking/robustness")
def api_benchmarking_robustness():
    """Return JSON robustness perturbation evaluations."""
    data = _safe_load_json("benchmark_robustness_analysis.json")
    if not data:
        return jsonify({"success": False, "error": "Robustness analysis report not found"}), 404
    return jsonify({"success": True, "robustness": data})


@app.route("/api/benchmarking/contributions")
def api_benchmarking_contributions():
    """Return JSON modality contribution and gating weight distributions."""
    data = _safe_load_json("benchmark_modality_contributions.json")
    if not data:
        return jsonify({"success": False, "error": "Modality contributions report not found"}), 404
    return jsonify({"success": True, "contributions": data})


@app.route("/api/benchmarking/computational")
def api_benchmarking_computational():
    """Return JSON computational efficiency profile (latency, throughput, memory)."""
    data = _safe_load_json("benchmark_computational_profile.json")
    if not data:
        return jsonify({"success": False, "error": "Computational profile report not found"}), 404
    return jsonify({"success": True, "profile": data})


@app.route("/api/benchmarking/ablation")
def api_benchmarking_ablation():
    """Return JSON multimodal ablation study summary."""
    data = _safe_load_json("benchmark_ablation_summary.json")
    if not data:
        return jsonify({"success": False, "error": "Ablation summary report not found"}), 404
    return jsonify({"success": True, "ablation": data})


# ==============================================================================
# Live Model Prediction & Inference Endpoints
# ==============================================================================

_PREDICTION_MODELS = {}

def _get_prediction_model(model_type: str):
    """Lazy loader and in-memory cache for trained model checkpoints."""
    if model_type not in _PREDICTION_MODELS:
        if model_type == "eeg":
            from models.eeg_cnn_bilstm import EEGCNNBiLSTM
            m = EEGCNNBiLSTM()
            ckpt = torch.load(Config.CHECKPOINTS_DIR / "best_eeg_cnn_bilstm.pt", map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            m.load_state_dict(sd)
            m.eval()
            _PREDICTION_MODELS["eeg"] = m
        elif model_type == "mri":
            from models.mri_cnn import MRICNN
            m = MRICNN()
            ckpt = torch.load(Config.CHECKPOINTS_DIR / "best_mri_cnn.pt", map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            m.load_state_dict(sd)
            m.eval()
            _PREDICTION_MODELS["mri"] = m
        elif model_type == "fusion":
            from models.adaptive_fusion import NeuroFusionAdaptiveCrossFusion
            m = NeuroFusionAdaptiveCrossFusion()
            ckpt = torch.load(Config.CHECKPOINTS_DIR / "best_fusion_adaptive_cross.pt", map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            m.load_state_dict(sd)
            m.eval()
            _PREDICTION_MODELS["fusion"] = m
    return _PREDICTION_MODELS[model_type]


@app.route("/api/eeg/predict/<int:sample_id>")
def api_eeg_predict(sample_id: int):
    """Execute live forward pass on an EEG trial using trained best_eeg_cnn_bilstm.pt."""
    if eeg_signals is None or sample_id < 0 or sample_id >= len(eeg_signals):
        return jsonify({"success": False, "error": f"Invalid sample_id: {sample_id}"}), 404

    try:
        model = _get_prediction_model("eeg")
        raw = eeg_signals[sample_id].copy()

        # Training set normalization parameters
        means = np.array([0.0005015, 0.0002725, -0.0003620, -0.0006202], dtype=np.float32).reshape(4, 1)
        stds = np.array([0.85465, 0.65434, 0.84203, 0.65174], dtype=np.float32).reshape(4, 1)
        norm_signal = (raw - means) / stds
        tensor_in = torch.tensor(norm_signal, dtype=torch.float32).unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(tensor_in)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        true_idx = int(eeg_labels[sample_id])
        class_names = ["normal", "seizure_like", "artifact_like"]

        return jsonify({
            "success": True,
            "sample_id": sample_id,
            "true_label": true_idx,
            "true_class": class_names[true_idx] if true_idx < len(class_names) else "unknown",
            "predicted_label": pred_idx,
            "predicted_class": class_names[pred_idx],
            "is_correct": bool(pred_idx == true_idx),
            "confidence": float(probs[pred_idx]),
            "latency_ms": round(latency_ms, 2),
            "probabilities": {
                c: float(probs[i]) for i, c in enumerate(class_names)
            },
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/mri/predict/<path:image_name>")
def api_mri_predict(image_name: str):
    """Execute live forward pass on an MRI image using trained best_mri_cnn.pt."""
    img_path = Config.MRI_IMAGES_DIR / image_name
    if not img_path.exists():
        return jsonify({"success": False, "error": f"Image not found: {image_name}"}), 404

    try:
        model = _get_prediction_model("mri")
        with Image.open(img_path) as img:
            arr = np.array(img.convert("L"), dtype=np.float32) / 255.0

        # Training set normalization parameters
        arr_norm = (arr - 0.1277208) / 0.1592937
        tensor_in = torch.tensor(arr_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(tensor_in)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        class_names = ["normal", "glioma_like", "meningioma_like", "pituitary_like"]

        # Find true label from metadata if available
        true_class = "unknown"
        if mri_metadata is not None:
            match = mri_metadata[mri_metadata["image_name"] == image_name]
            if len(match) > 0:
                true_class = match.iloc[0]["label"]

        return jsonify({
            "success": True,
            "image_name": image_name,
            "true_class": true_class,
            "predicted_label": pred_idx,
            "predicted_class": class_names[pred_idx],
            "is_correct": bool(class_names[pred_idx] == true_class),
            "confidence": float(probs[pred_idx]),
            "latency_ms": round(latency_ms, 2),
            "probabilities": {
                c: float(probs[i]) for i, c in enumerate(class_names)
            },
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/fusion/subjects")
def api_fusion_subjects():
    """Return list of sample paired subjects for interactive multimodal testing."""
    p_meta_path = Config.PAIRED_DIR / "paired_metadata.csv"
    if not p_meta_path.exists():
        return jsonify({"success": False, "error": "Paired dataset metadata not found"}), 404
    try:
        df = pd.read_csv(p_meta_path)
        # Select representative subjects (e.g. 6 per class)
        sampled = pd.concat([
            df[df["label"] == 0].head(6),
            df[df["label"] == 1].head(6),
            df[df["label"] == 2].head(6),
        ])
        records = sampled[["subject_id", "label", "label_name", "mri_image_name"]].to_dict(orient="records")
        return jsonify({"success": True, "subjects": records})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/fusion/predict/<path:subject_id>")
def api_fusion_predict(subject_id: str):
    """Execute live multimodal forward pass on a paired subject using best_fusion_adaptive_cross.pt."""
    p_meta_path = Config.PAIRED_DIR / "paired_metadata.csv"
    p_eeg_path = Config.PAIRED_DIR / "eeg_signals.npy"

    if not p_meta_path.exists() or not p_eeg_path.exists():
        return jsonify({"success": False, "error": "Paired dataset not available"}), 404

    try:
        df = pd.read_csv(p_meta_path)
        match = df[df["subject_id"] == subject_id]
        if len(match) == 0:
            return jsonify({"success": False, "error": f"Subject not found: {subject_id}"}), 404

        row = match.iloc[0]
        paired_eeg = np.load(p_eeg_path)
        sub_idx = int(row["eeg_sample_id"])

        # EEG normalization
        raw_eeg = paired_eeg[sub_idx].copy()
        eeg_m = np.array([0.00219984, 0.00137938, 0.00047093, 0.00078395], dtype=np.float32).reshape(4, 1)
        eeg_s = np.array([0.603383, 0.6041329, 0.5055908, 0.5059626], dtype=np.float32).reshape(4, 1)
        norm_eeg = (raw_eeg - eeg_m) / eeg_s
        tensor_eeg = torch.tensor(norm_eeg, dtype=torch.float32).unsqueeze(0)

        # MRI normalization
        img_path = Config.PAIRED_IMAGES_DIR / row["mri_image_name"]
        with Image.open(img_path) as img:
            arr_mri = np.array(img.convert("L"), dtype=np.float32) / 255.0
        norm_mri = (arr_mri - 0.240063) / 0.248516
        tensor_mri = torch.tensor(norm_mri, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        model = _get_prediction_model("fusion")
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, weights = model(tensor_eeg, tensor_mri)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            w_np = weights.cpu().numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        class_names = ["baseline_pattern", "simulated_pattern_A", "simulated_pattern_B"]
        true_label = int(row["label"])

        return jsonify({
            "success": True,
            "subject_id": subject_id,
            "true_label": true_label,
            "true_class": class_names[true_label],
            "predicted_label": pred_idx,
            "predicted_class": class_names[pred_idx],
            "is_correct": bool(pred_idx == true_label),
            "confidence": float(probs[pred_idx]),
            "latency_ms": round(latency_ms, 2),
            "modality_weights": {
                "eeg": round(float(w_np[0]), 3),
                "mri": round(float(w_np[1]), 3),
            },
            "probabilities": {
                c: float(probs[i]) for i, c in enumerate(class_names)
            },
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500
