NEUROFUSION — SYNTHETIC DEVELOPMENT DATASETS
================================================

This package contains two independently generated synthetic datasets.

1) EEG/
   eeg_signals.npy : shape (720, 4, 512), float32
   eeg_labels.npy  : shape (720,), int64
   eeg_metadata.csv
   eeg_preview.csv

   Label IDs:
     0 = normal
     1 = seizure_like
     2 = artifact_like

   Sampling rate: 128 Hz
   Channels: 4 simulated channels
   Duration: 4 seconds per sample

2) MRI_like/
   images/          : 800 synthetic grayscale 128x128 illustrations
   mri_metadata.csv

   Label IDs:
     0 = normal
     1 = glioma_like
     2 = meningioma_like
     3 = pituitary_like

IMPORTANT SCIENTIFIC LIMITATIONS
--------------------------------
These data are algorithmically generated toy examples, not real EEG recordings,
not real MRI scans, and not clinically realistic medical data. The MRI-like
images use abstract shapes and textures. Labels are simulation labels only.
They are suitable for software pipeline development, debugging, and controlled
experiments—not clinical diagnosis, medical claims, or reporting real-world
medical accuracy.

EEG and MRI examples are generated independently. There is no patient-level
pairing between modalities. Therefore, do not train or evaluate a patient-level
multimodal medical prediction task using these files. Initially train and
evaluate the two modality-specific branches separately. A fusion prototype can
be tested on explicitly synthetic paired examples, clearly labelled as such.

Suggested first steps:
- Load EEG arrays with numpy.load().
- Load MRI images with PIL / torchvision ImageFolder or a custom Dataset.
- Split by sample/image, using stratification.
- Keep a fixed random seed for reproducibility.
