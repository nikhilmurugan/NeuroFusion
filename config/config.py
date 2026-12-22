"""
NeuroFusion Project Configuration.
Defines paths, dataset constants, random seeds, and plotting aesthetics.
"""

from pathlib import Path


class Config:
    """Central configuration for NeuroFusion project modules and pipelines."""

    # Reproducibility
    SEED = 42

    # Project Directories (relative to project root)
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    EEG_DIR = PROJECT_ROOT / "EEG"
    MRI_DIR = PROJECT_ROOT / "MRI_like"
    MRI_IMAGES_DIR = MRI_DIR / "images"

    NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
    MODELS_DIR = PROJECT_ROOT / "models"
    CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
    DATASETS_DIR = PROJECT_ROOT / "datasets"
    UTILS_DIR = PROJECT_ROOT / "utils"
    RESULTS_DIR = PROJECT_ROOT / "results"
    RESULTS_EEG_DIR = RESULTS_DIR / "eeg"
    RESULTS_MRI_DIR = RESULTS_DIR / "mri"
    RESULTS_FUSION_DIR = RESULTS_DIR / "fusion"
    RESULTS_VIZ_DIR = RESULTS_DIR / "visualizations"
    REPORTS_DIR = PROJECT_ROOT / "reports"

    # Paired Synthetic Multimodal Dataset Specifications (Milestone 04)
    PAIRED_DIR = DATASETS_DIR / "paired_synthetic"
    PAIRED_IMAGES_DIR = PAIRED_DIR / "mri_images"
    PAIRED_TOTAL_SUBJECTS = 600
    PAIRED_NUM_CLASSES = 3
    PAIRED_CLASSES = {
        0: "baseline_pattern",
        1: "simulated_pattern_A",
        2: "simulated_pattern_B",
    }
    PAIRED_CLASS_NAMES = ["baseline_pattern", "simulated_pattern_A", "simulated_pattern_B"]
    PAIRED_TRAIN_RATIO = 0.70
    PAIRED_VAL_RATIO = 0.15
    PAIRED_TEST_RATIO = 0.15

    # Adaptive Multimodal Fusion Hyperparameters
    FUSION_EMBEDDING_DIM = 128
    FUSION_BATCH_SIZE = 16
    FUSION_LEARNING_RATE = 0.0005
    FUSION_WEIGHT_DECAY = 1e-4
    FUSION_EPOCHS = 25
    FUSION_EARLY_STOPPING_PATIENCE = 6

    # EEG Dataset Specifications
    EEG_SAMPLING_RATE_HZ = 128
    EEG_NUM_CHANNELS = 4
    EEG_TIME_POINTS = 512
    EEG_DURATION_SECONDS = 4.0
    EEG_TOTAL_SAMPLES = 720
    EEG_NUM_CLASSES = 3
    EEG_CLASSES = {
        0: "normal",
        1: "seizure_like",
        2: "artifact_like",
    }
    EEG_CHANNEL_NAMES = ["Channel 1", "Channel 2", "Channel 3", "Channel 4"]

    # EEG Training & Preprocessing Hyperparameters
    EEG_TRAIN_RATIO = 0.70
    EEG_VAL_RATIO = 0.15
    EEG_TEST_RATIO = 0.15
    EEG_BATCH_SIZE = 32
    EEG_LEARNING_RATE = 0.001
    EEG_WEIGHT_DECAY = 1e-4
    EEG_EPOCHS = 30
    EEG_EARLY_STOPPING_PATIENCE = 7

    # MRI Dataset Specifications
    MRI_IMAGE_WIDTH = 128
    MRI_IMAGE_HEIGHT = 128
    MRI_CHANNELS = 1
    MRI_TOTAL_SAMPLES = 800
    MRI_NUM_CLASSES = 4
    MRI_CLASSES = {
        0: "normal",
        1: "glioma_like",
        2: "meningioma_like",
        3: "pituitary_like",
    }
    MRI_CLASS_NAMES = ["normal", "glioma_like", "meningioma_like", "pituitary_like"]

    # MRI Training & Preprocessing Hyperparameters
    MRI_TRAIN_RATIO = 0.70
    MRI_VAL_RATIO = 0.15
    MRI_TEST_RATIO = 0.15
    MRI_BATCH_SIZE = 32
    MRI_LEARNING_RATE = 0.001
    MRI_WEIGHT_DECAY = 1e-4
    MRI_EPOCHS = 30
    MRI_EARLY_STOPPING_PATIENCE = 7

    # Visualization Style
    FIGURE_DPI = 300
    STYLE = "seaborn-v0_8-whitegrid"

    @classmethod
    def ensure_directories(cls):
        """Ensure all required output and artifact directories exist."""
        for d in [
            cls.CHECKPOINTS_DIR,
            cls.RESULTS_DIR,
            cls.RESULTS_EEG_DIR,
            cls.RESULTS_MRI_DIR,
            cls.RESULTS_FUSION_DIR,
            cls.RESULTS_VIZ_DIR,
            cls.REPORTS_DIR,
            cls.PAIRED_DIR,
            cls.PAIRED_IMAGES_DIR,
        ]:
            d.mkdir(parents=True, exist_ok=True)
