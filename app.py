"""
NeuroFusion Application Launcher.
Starts the Flask-based Light-Theme Analytics Dashboard Server.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.server import app

if __name__ == "__main__":
    port = 5000
    print("=" * 70)
    print(" NeuroFusion: Multimodal Deep Learning Research Platform")
    print(" Light-Theme Analytics Dashboard Server")
    print("=" * 70)
    print(f" * Dashboard URL: http://127.0.0.1:{port}")
    print(f" * EEG Analysis:  http://127.0.0.1:{port}/eeg")
    print(f" * Brain MRI:     http://127.0.0.1:{port}/mri")
    print(f" * Model Lab:     http://127.0.0.1:{port}/models")
    print(f" * Research:      http://127.0.0.1:{port}/research")
    print("=" * 70)
    app.run(host="127.0.0.1", port=port, debug=False)
