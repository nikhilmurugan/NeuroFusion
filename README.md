# NeuroFusion

### A Multimodal Deep Learning Framework for EEG Signal Analysis and Brain MRI Classification Using Adaptive Feature Fusion

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-6366F1?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-16A34A?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

## About the Project

**NeuroFusion** is an end-to-end multimodal deep learning research framework that integrates temporal EEG signal analysis and spatial brain MRI-like image classification through adaptive feature fusion.

The framework combines specialized neural networks, bidirectional cross-modal attention, and dynamic modality gating to investigate how complementary data representations can improve predictive intelligence and robustness.

It incorporates an interactive research dashboard, real-time neural inference, explainable AI, statistical benchmarking, and controlled multimodal experiments within a unified CPU-compatible platform.

## System Architecture

NeuroFusion integrates temporal EEG representations and spatial MRI-like image features through a dual-branch deep learning architecture, adaptive cross-modal attention, and dynamic modality gating.

```mermaid
flowchart TD
    A["NeuroFusion Multimodal Input"] --> B["4-Channel EEG Signals"]
    A --> C["Brain MRI-like Images"]

    B --> D["Signal Preprocessing"]
    C --> E["Image Preprocessing"]

    D --> F["1D CNN + BiLSTM"]
    E --> G["4-Stage 2D CNN"]

    F --> H["Temporal Feature Embedding"]
    G --> I["Spatial Feature Embedding"]

    H --> J["Cross-Modal Co-Attention"]
    I --> J

    J --> K["Adaptive Softmax Gating"]
    K --> L["Multimodal Feature Fusion"]
    L --> M["Neural Classification Head"]
    M --> N["Synthetic Pattern Prediction"]

    N --> O["NeuroFusion Intelligence Dashboard"]

    O --> P["Live Inference"]
    O --> Q["Explainable AI"]
    O --> R["Statistical Benchmarking"]
    O --> S["Robustness Analysis"]

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef processing fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef model fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef fusion fill:#FCE7F3,stroke:#DB2777,color:#831843
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A,B,C input
    class D,E,H,I processing
    class F,G,M model
    class J,K,L fusion
    class N,O,P,Q,R,S output
```

The adaptive fusion mechanism dynamically integrates modality-specific representations, enabling controlled investigation of multimodal classification, feature importance, and robustness under degraded or missing inputs.

## Key Features

- Interactive four-channel EEG waveform analysis.
- Fast Fourier Transform and Welch Power Spectral Density analysis.
- CNN-based MRI-like image classification.
- Adaptive cross-modal attention and dynamic modality weighting.
- Real-time CPU-based neural inference.
- Grad-CAM visual feature attribution.
- Multimodal ablation studies across eight neural architectures.
- Noise perturbation and missing-modality stress testing.
- Statistical confidence intervals and significance testing.
- Interactive research dashboard and experimental documentation.

## Application Preview

| EEG Waveform Analysis | EEG Frequency Intelligence |
| :---: | :---: |
| ![EEG Waveforms](screenshots/02_eeg_waveform_analysis.webp.png) | ![Frequency Analysis](screenshots/03_eeg_frequency_analysis.webp.png) |
| Interactive multichannel signal visualization | FFT and power spectral density analysis |

| Brain MRI Classification | Deep Learning Model Laboratory |
| :---: | :---: |
| ![MRI Classification](screenshots/05_mri_classification.webp.png) | ![Model Laboratory](screenshots/06_deep_learning_models.webp.png) |
| Image classification and Grad-CAM attribution | Neural architecture and performance exploration |

| Adaptive Multimodal Fusion | Robustness & Stress Testing |
| :---: | :---: |
| ![Adaptive Fusion](screenshots/07_multimodal_adaptive_fusion.webp.png) | ![Robustness Testing](screenshots/08_robustness_stress_testing.webp.png) |
| Cross-modal attention and dynamic gating | Noise sensitivity and missing-modality evaluation |

| Statistical Benchmarking | Research Intelligence |
| :---: | :---: |
| ![Benchmarking](screenshots/09_benchmarking_statistics.webp.png) | ![Research Documentation](screenshots/10_research_documentation.webp.png) |
| Comparative evaluation of eight neural models | Experimental methodology and scientific validation |

## Dataset Specifications

| Dataset | Samples | Input Dimensions | Classes |
| :--- | ---: | :--- | ---: |
| Synthetic EEG | 720 | 4 × 512 | 3 |
| Synthetic MRI-like Images | 800 | 128 × 128 | 4 |
| Paired Multimodal Dataset | 600 | EEG + MRI-like | 3 |

The EEG signals are sampled at 128 Hz with a duration of four seconds per sample. All datasets are synthetically generated for controlled deep learning experimentation.

## Model Training & Performance

The framework implements eight neural architectures using PyTorch, with stratified training, validation, and holdout test partitions in a 70:15:15 ratio.

| Model Architecture | Parameters | Test Accuracy | Macro F1 |
| :--- | ---: | ---: | ---: |
| EEG 1D-CNN | 44,611 | 100.00% | 1.0000 |
| EEG CNN-BiLSTM | 189,828 | 100.00% | 1.0000 |
| MRI 2D-CNN | 421,732 | 100.00% | 1.0000 |
| EEG-Only Baseline | 190,212 | 98.89% | 0.9889 |
| MRI-Only Baseline | 430,051 | 100.00% | 1.0000 |
| Early Concatenation | 636,644 | 100.00% | 1.0000 |
| Adaptive Gated Fusion | 653,350 | 100.00% | 1.0000 |
| **NeuroFusion Adaptive Cross-Modal** | **918,310** | **100.00%** | **1.0000** |

All reported metrics represent performance on controlled synthetic holdout datasets, not real-world clinical accuracy.

## Key Experimental Validations

| Validation | Methodology |
| :--- | :--- |
| Dataset Integrity | Shape, label, consistency and invalid-value checks |
| Data Separation | Stratified holdout partitions and overlap auditing |
| Classification Performance | Accuracy, precision, recall and macro F1 |
| Statistical Analysis | 1,000-iteration bootstrap confidence intervals |
| Significance Testing | Paired McNemar statistical tests |
| Model Explainability | Grad-CAM and modality-weight visualization |
| Robustness Evaluation | Gaussian noise and zero-modality stress tests |
| Computational Efficiency | CPU inference latency and batch throughput |
| Comparative Analysis | Eight-model benchmarking and fusion ablation |

## System Testing

The framework includes evaluation procedures covering:

- Dataset validation and preprocessing.
- Neural network training and checkpoint compatibility.
- Holdout classification and confusion matrix analysis.
- Multimodal fusion and dynamic gating behavior.
- Noise sensitivity and missing-input robustness.
- Flask API integration and live inference.
- Dashboard visualization and interactive functionality.

Detailed experimental findings and verification records are available in the [Final Audit Report](reports/FINAL_AUDIT_REPORT.md).

## Key Experimental Outcomes

- Achieved near-ceiling classification performance across eight architectures on synthetic benchmarks.
- Demonstrated sample-dependent adaptive modality weighting through cross-modal feature fusion.
- Preserved 100% synthetic test accuracy under missing MRI-like input using adaptive fusion, compared with 66.7% for early concatenation.
- Identified limitations under missing EEG input, where fusion accuracy declined to 33.3%.
- Established an integrated framework for multimodal learning, explainability, statistical evaluation, and CPU-based inference.

Clean-data experiments showed no statistically significant advantage of the proposed architecture over competing fusion models, motivating further investigation using more challenging and real-world datasets.

## Technology Stack

| Category | Technologies |
| :--- | :--- |
| Programming | Python, JavaScript |
| Deep Learning | PyTorch, CNN, BiLSTM, Cross-Attention |
| Scientific Computing | NumPy, Pandas, SciPy |
| Machine Learning | Scikit-learn |
| Computer Vision | OpenCV, Pillow |
| Explainable AI | Grad-CAM, Adaptive Modality Gating |
| Backend | Flask, REST API |
| Frontend | HTML5, CSS3, JavaScript, Chart.js |
| Visualization | Matplotlib, Seaborn |
| Research Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## System Requirements

- Python 3.8 — original development environment.
- PyTorch and required scientific computing libraries.
- 4 GB RAM minimum; 8 GB recommended.
- Standard CPU execution; dedicated GPU not required.
- Modern web browser for dashboard access.
- Project dependencies specified in `requirements.txt`.

## Scientific Scope & Limitations

NeuroFusion is a research-oriented engineering proof of concept developed using synthetic EEG signals, MRI-like illustrations, and controlled synthetic multimodal pairings.

The experimental results demonstrate software functionality and learning behavior under simulated conditions. They do not establish clinical validity, medical diagnostic accuracy, or generalization to human patient data.

The framework is intended exclusively for educational, experimental, and research purposes.

---

## Author

**Nikhil Murugan D P**

## License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <b>NeuroFusion — Integrating Temporal Intelligence and Spatial Learning.</b>
</p>