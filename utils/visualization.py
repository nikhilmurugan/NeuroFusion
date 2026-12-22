"""
Visualization utilities for NeuroFusion EEG and Brain MRI analysis.
Generates publication-quality figures and saves them in results directories.
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import scipy.signal
import seaborn as sns

from config.config import Config

# Set global aesthetic styles
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


# ==============================================================================
# EEG Visualizations
# ==============================================================================

def plot_eeg_class_distribution(
    labels: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot the class distribution of EEG dataset as count and percentage."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    unique, counts = np.unique(labels, return_counts=True)
    class_names = [Config.EEG_CLASSES[k] for k in unique]
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    # Bar chart
    bars = axes[0].bar(class_names, counts, color=colors, width=0.55, edgecolor="black", alpha=0.85)
    axes[0].set_title("EEG Sample Count per Class", fontsize=12, fontweight="bold", pad=10)
    axes[0].set_ylabel("Number of Samples", fontsize=11)
    axes[0].set_ylim(0, max(counts) * 1.2)
    for bar in bars:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, yval + 5, f"{int(yval)}", ha="center", va="bottom", fontweight="bold")

    # Donut chart
    axes[1].pie(counts, labels=class_names, colors=colors, autopct="%1.1f%%", startangle=90,
               wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2))
    axes[1].set_title("EEG Class Proportion", fontsize=12, fontweight="bold", pad=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_single_channel_eeg(
    signal: np.ndarray,
    sample_idx: int,
    channel_idx: int,
    class_name: str,
    fs: int = Config.EEG_SAMPLING_RATE_HZ,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a single EEG channel time-series with amplitude envelope."""
    time_axis = np.arange(len(signal)) / fs

    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=150)
    ax.plot(time_axis, signal, color="#1f77b4", linewidth=1.2, label=f"Channel {channel_idx + 1}")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.7)

    # Rolling standard deviation envelope
    window = int(fs * 0.25)
    series = pd.Series(signal)
    roll_mean = series.rolling(window, center=True).mean().bfill().ffill()
    roll_std = series.rolling(window, center=True).std().bfill().ffill()
    ax.fill_between(time_axis, roll_mean - roll_std, roll_mean + roll_std, color="#1f77b4", alpha=0.18, label="±1σ Envelope")

    ax.set_title(f"EEG Time-Series — Sample #{sample_idx} (Class: {class_name.upper()}, Channel {channel_idx + 1})",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)", fontsize=10)
    ax.set_ylabel("Normalized Amplitude (a.u.)", fontsize=10)
    ax.set_xlim(0, time_axis[-1])
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_multichannel_eeg(
    sample_signals: np.ndarray,
    sample_idx: int,
    class_name: str,
    fs: int = Config.EEG_SAMPLING_RATE_HZ,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot all 4 channels for a given EEG sample in a vertically stacked layout.
    sample_signals shape: (4, 512)
    """
    num_channels, time_points = sample_signals.shape
    time_axis = np.arange(time_points) / fs
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(num_channels, 1, figsize=(12, 7.5), sharex=True, dpi=150)

    for ch in range(num_channels):
        ax = axes[ch]
        ax.plot(time_axis, sample_signals[ch], color=colors[ch % len(colors)], linewidth=1.1)
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.6, alpha=0.6)
        ax.set_ylabel(f"Ch {ch+1}\n(Norm)", fontsize=9, fontweight="bold")
        ax.set_xlim(0, time_axis[-1])
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[0].set_title(f"Four-Channel EEG Signal — Sample #{sample_idx} [Class: {class_name.upper()}] (Sampling Rate: {fs} Hz)",
                      fontsize=12, fontweight="bold", pad=10)
    axes[-1].set_xlabel("Time (seconds)", fontsize=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_frequency_domain_fft(
    signals: np.ndarray,
    labels: np.ndarray,
    fs: int = Config.EEG_SAMPLING_RATE_HZ,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Compute FFT for each class and plot the average magnitude spectrum.
    signals shape: (720, 4, 512)
    """
    num_samples, num_channels, time_points = signals.shape
    freqs = np.fft.rfftfreq(time_points, d=1.0 / fs)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=150)
    axes = axes.flatten()

    colors = {"normal": "#1f77b4", "seizure_like": "#d62728", "artifact_like": "#9467bd"}

    for ch in range(num_channels):
        ax = axes[ch]
        for class_id, class_name in Config.EEG_CLASSES.items():
            mask = labels == class_id
            class_signals = signals[mask, ch, :]  # (N_c, 512)
            fft_vals = np.abs(np.fft.rfft(class_signals, axis=-1))
            mean_spectrum = np.mean(fft_vals, axis=0)
            std_spectrum = np.std(fft_vals, axis=0) / np.sqrt(mask.sum())

            ax.plot(freqs, mean_spectrum, label=class_name, color=colors[class_name], linewidth=1.5)
            ax.fill_between(freqs, mean_spectrum - std_spectrum, mean_spectrum + std_spectrum,
                            color=colors[class_name], alpha=0.15)

        ax.set_title(f"Channel {ch+1} Magnitude Spectrum", fontsize=11, fontweight="bold")
        ax.set_xlabel("Frequency (Hz)", fontsize=9)
        ax.set_ylabel("FFT Magnitude", fontsize=9)
        ax.set_xlim(0, fs / 2)  # Nyquist limit: 64 Hz
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Frequency-Domain FFT Spectrum Across Channels and Classes (Nyquist: 64 Hz)",
                 fontsize=13, fontweight="bold", y=1.00)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_power_spectral_density(
    signals: np.ndarray,
    labels: np.ndarray,
    fs: int = Config.EEG_SAMPLING_RATE_HZ,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Compute and plot Power Spectral Density (PSD) using Welch's method for each class.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150, sharey=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for class_id, class_name in Config.EEG_CLASSES.items():
        ax = axes[class_id]
        mask = labels == class_id
        class_signals = signals[mask]  # (N_c, 4, 512)

        for ch in range(Config.EEG_NUM_CHANNELS):
            freqs, psd = scipy.signal.welch(class_signals[:, ch, :], fs=fs, nperseg=128, axis=-1)
            mean_psd = np.mean(psd, axis=0)
            mean_psd_db = 10 * np.log10(mean_psd + 1e-12)
            ax.plot(freqs, mean_psd_db, color=colors[ch], label=f"Ch {ch+1}", linewidth=1.4)

        ax.set_title(f"Class: {class_name.upper()} (N={mask.sum()})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Frequency (Hz)", fontsize=10)
        if class_id == 0:
            ax.set_ylabel("Power Spectral Density (dB/Hz)", fontsize=10)
        ax.set_xlim(0, fs / 2)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Power Spectral Density (PSD - Welch's Method) per Class Across 4 Channels",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_class_comparison_waveform(
    signals: np.ndarray,
    labels: np.ndarray,
    fs: int = Config.EEG_SAMPLING_RATE_HZ,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Compare representative and mean waveforms across the three simulated classes."""
    time_axis = np.arange(signals.shape[2]) / fs
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, dpi=150)
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    for class_id, class_name in Config.EEG_CLASSES.items():
        ax = axes[class_id]
        mask = labels == class_id
        # Channel 1 mean and standard deviation
        ch1_signals = signals[mask, 0, :]
        mean_sig = np.mean(ch1_signals, axis=0)
        std_sig = np.std(ch1_signals, axis=0)

        # Plot 3 individual sample traces lightly
        for i in range(3):
            ax.plot(time_axis, ch1_signals[i], color=colors[class_id], alpha=0.25, linewidth=0.8)

        # Plot ensemble mean and shaded std
        ax.plot(time_axis, mean_sig, color=colors[class_id], linewidth=2.0, label=f"Mean Signal ({class_name})")
        ax.fill_between(time_axis, mean_sig - std_sig, mean_sig + std_sig, color=colors[class_id], alpha=0.15, label="±1σ Range")

        ax.set_title(f"Class: {class_name.upper()} — Channel 1 Dynamics (Samples + Mean ± σ)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Amplitude", fontsize=9)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[-1].set_xlabel("Time (seconds)", fontsize=10)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_channel_correlation_heatmap(
    signals: np.ndarray,
    labels: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Compute and display pairwise channel correlation matrices overall and per-class."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), dpi=150)

    # 1. Overall correlation matrix
    all_ch_data = signals.transpose(1, 0, 2).reshape(Config.EEG_NUM_CHANNELS, -1)
    overall_corr = np.corrcoef(all_ch_data)

    ch_labels = [f"Ch {i+1}" for i in range(Config.EEG_NUM_CHANNELS)]
    sns.heatmap(overall_corr, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1,
                xticklabels=ch_labels, yticklabels=ch_labels, ax=axes[0], cbar=False)
    axes[0].set_title("Overall Correlation", fontsize=11, fontweight="bold")

    # 2. Per class correlation
    for class_id, class_name in Config.EEG_CLASSES.items():
        ax = axes[class_id + 1]
        mask = labels == class_id
        class_ch = signals[mask].transpose(1, 0, 2).reshape(Config.EEG_NUM_CHANNELS, -1)
        corr_matrix = np.corrcoef(class_ch)
        im = sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1,
                         xticklabels=ch_labels, yticklabels=ch_labels, ax=ax, cbar=(class_id == 2))
        ax.set_title(f"Class: {class_name}", fontsize=11, fontweight="bold")

    plt.suptitle("Inter-Channel Pearson Correlation Analysis (Overall and Per Class)",
                 fontsize=13, fontweight="bold", y=1.05)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ==============================================================================
# Brain MRI Visualizations
# ==============================================================================

def plot_mri_class_distribution(
    metadata: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot distribution of Brain MRI image classes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    counts = metadata["label"].value_counts()
    classes = counts.index.tolist()
    values = counts.values.tolist()
    colors = ["#2b5c8f", "#e41a1c", "#4daf4a", "#984ea3"]

    bars = axes[0].bar(classes, values, color=colors, width=0.55, edgecolor="black", alpha=0.85)
    axes[0].set_title("MRI Image Count per Class", fontsize=12, fontweight="bold", pad=10)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].set_ylim(0, max(values) * 1.2)
    axes[0].tick_params(axis="x", rotation=15)
    for bar in bars:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, yval + 5, f"{int(yval)}", ha="center", va="bottom", fontweight="bold")

    axes[1].pie(values, labels=classes, colors=colors, autopct="%1.1f%%", startangle=90,
               wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2))
    axes[1].set_title("MRI Class Proportion", fontsize=12, fontweight="bold", pad=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_mri_random_grid(
    metadata: pd.DataFrame,
    images_dir: Optional[Union[str, Path]] = None,
    samples_per_class: int = 4,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a grid of random MRI images for each synthetic class."""
    if images_dir is None:
        images_dir = Config.MRI_IMAGES_DIR
    images_dir = Path(images_dir)

    classes = list(Config.MRI_CLASSES.values())
    fig, axes = plt.subplots(len(classes), samples_per_class, figsize=(samples_per_class * 2.5, len(classes) * 2.5), dpi=150)

    np.random.seed(Config.SEED)
    for row, cls in enumerate(classes):
        subset = metadata[metadata["label"] == cls]
        sampled = subset.sample(n=samples_per_class, random_state=Config.SEED + row)
        for col, (_, item) in enumerate(sampled.iterrows()):
            ax = axes[row, col]
            img_path = images_dir / item["image_name"]
            img = Image.open(img_path)
            ax.imshow(img, cmap="gray")
            ax.axis("off")
            if col == 0:
                ax.set_title(f"{cls.upper()}", fontsize=11, fontweight="bold", loc="left")
            else:
                ax.set_title(f"{item['image_name'][:12]}...", fontsize=8, color="#555555")

    plt.suptitle("Sample Brain MRI Illustrations Across All 4 Synthetic Classes (128×128)",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_mri_pixel_intensity_distribution(
    metadata: pd.DataFrame,
    images_dir: Optional[Union[str, Path]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Analyze pixel intensity distribution overall and across synthetic MRI classes."""
    if images_dir is None:
        images_dir = Config.MRI_IMAGES_DIR
    images_dir = Path(images_dir)

    class_pixels = {cls: [] for cls in Config.MRI_CLASSES.values()}

    # Sample 40 images per class for representative histogram
    np.random.seed(Config.SEED)
    for cls in Config.MRI_CLASSES.values():
        subset = metadata[metadata["label"] == cls].sample(40, random_state=Config.SEED)
        for _, row in subset.iterrows():
            arr = np.array(Image.open(images_dir / row["image_name"]))
            class_pixels[cls].append(arr.flatten())
        class_pixels[cls] = np.concatenate(class_pixels[cls])

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)
    colors = {"normal": "#2b5c8f", "glioma_like": "#e41a1c", "meningioma_like": "#4daf4a", "pituitary_like": "#984ea3"}

    # KDE / Density Histogram
    for cls, px in class_pixels.items():
        sns.kdeplot(px, ax=axes[0], label=cls, color=colors[cls], linewidth=1.8, bw_adjust=0.5)

    axes[0].set_title("Pixel Intensity Density per Class", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Pixel Value (0-255)", fontsize=10)
    axes[0].set_ylabel("Density", fontsize=10)
    axes[0].set_xlim(0, 255)
    axes[0].legend(loc="upper right", frameon=True)

    # Boxplot of intensities
    box_data = [class_pixels[cls] for cls in Config.MRI_CLASSES.values()]
    axes[1].boxplot(box_data, labels=list(Config.MRI_CLASSES.values()), patch_artist=True,
                    boxprops=dict(facecolor="#c6dbef", color="#1f77b4"),
                    medianprops=dict(color="#d62728", linewidth=1.5),
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))
    axes[1].set_title("Pixel Intensity Spread (Boxplot)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Pixel Value", fontsize=10)
    axes[1].set_ylim(0, 255)
    axes[1].tick_params(axis="x", rotation=15)

    plt.suptitle("Pixel Intensity Distribution Analysis Across MRI Classes", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_mri_class_mean_and_difference(
    metadata: pd.DataFrame,
    images_dir: Optional[Union[str, Path]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Compute and visualize the mean image and standard deviation map for each class,
    along with difference from the normal class mean.
    """
    if images_dir is None:
        images_dir = Config.MRI_IMAGES_DIR
    images_dir = Path(images_dir)

    classes = list(Config.MRI_CLASSES.values())
    class_stacks = {}

    for cls in classes:
        subset = metadata[metadata["label"] == cls]
        images = [np.array(Image.open(images_dir / row["image_name"]), dtype=np.float32)
                  for _, row in subset.iterrows()]
        class_stacks[cls] = np.stack(images, axis=0)

    normal_mean = np.mean(class_stacks["normal"], axis=0)

    fig, axes = plt.subplots(3, 4, figsize=(14, 10), dpi=150)

    for idx, cls in enumerate(classes):
        mean_img = np.mean(class_stacks[cls], axis=0)
        std_img = np.std(class_stacks[cls], axis=0)
        diff_img = np.abs(mean_img - normal_mean)

        # Row 1: Mean Image
        axes[0, idx].imshow(mean_img, cmap="bone")
        axes[0, idx].set_title(f"{cls.upper()}\nMean Image", fontsize=10, fontweight="bold")
        axes[0, idx].axis("off")

        # Row 2: Standard Deviation
        im_std = axes[1, idx].imshow(std_img, cmap="magma")
        axes[1, idx].set_title(f"{cls.upper()}\nPixel Std Dev", fontsize=10, fontweight="bold")
        axes[1, idx].axis("off")

        # Row 3: Absolute Difference from Normal Mean
        axes[2, idx].imshow(diff_img, cmap="inferno", vmin=0, vmax=60)
        axes[2, idx].set_title(f"|Diff from Normal|\n{cls.upper()}", fontsize=10, fontweight="bold")
        axes[2, idx].axis("off")

    plt.suptitle("Brain MRI Class Synthesis Comparison: Mean, Standard Deviation, and Difference from Normal",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    return fig
