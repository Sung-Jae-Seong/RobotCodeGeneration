import sys
from pathlib import Path


project_dir = Path(__file__).resolve().parents[1]
sys.path.append(str(project_dir / "training"))

from full_train_core import infer_model  # noqa: E402


infer_model(
    "qwen3_8b",
    "Qwen/Qwen3-8B",
    project_dir / "training/output/qwen3_8b/best_adapter",
    project_dir / "inference/lora/outputs/latest_full",
)
