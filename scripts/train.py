"""Command-line launcher for sample-efficient DDPG training.

Usage:
    python scripts/train.py

The current implementation runs the full GPU-vectorized training script.
Configuration constants are defined in src/quad_ddpg/train_sample_efficient_ddpg.py.
"""

from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "src" / "quad_ddpg" / "train_sample_efficient_ddpg.py"

if __name__ == "__main__":
    runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")
