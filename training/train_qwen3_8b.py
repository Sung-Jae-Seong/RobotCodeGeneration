from pathlib import Path

from full_train_core import train_model


project_dir = Path(__file__).resolve().parents[1]

train_model(
    "qwen3_8b",
    "Qwen/Qwen3-8B",
    project_dir / "training/output/qwen3_8b",
)
