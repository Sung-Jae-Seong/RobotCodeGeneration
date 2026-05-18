# RobotCodeGenerator

RobotCodeGenerator is a small research artifact for translating natural-language robot commands into executable Python snippets.

The target snippets call a compact Go2-style tool API such as `avoid_api_move`, `client_thread_on`, and `backtracking_via_second`. The repository is arranged so the dataset can be regenerated deterministically and LoRA adapters can be trained/evaluated without the original lab workspace.

This is not a production robot controller. It is a reproducible code-generation experiment packaged for public reading and rerunning.

## Repository Layout

- `dataset/`: deterministic train/val/test JSONL splits.
- `resources/symbolic_spec.yaml`: machine-readable source for symbolic command variants.
- `resources/generate_symbolic_dataset.py`: dataset generator and validator.
- `resources/tool_signature.json`: public tool API that target code is allowed to call.
- `resources/robot_tool_stubs.py`: offline stub implementations for reading or testing generated snippets without ROS.
- `training/`: Qwen3-8B LoRA training code.
- `inference/`: Qwen3-8B LoRA adapter evaluation script.
- `code_executor/`: optional Python extraction and syntax/static/execution checker.

## Dataset

Each row has this shape:

```json
{"id": "...", "natural_language": "...", "target_code": "..."}
```

The checked-in split currently contains 1,655 rows:

- train: 1,474
- validation: 81
- test: 100

Regenerate the dataset:

```bash
python resources/generate_symbolic_dataset.py
```

Generation is deterministic. The script rewrites `resources/sources/*/examples.jsonl`, validates target-code ASTs and direction signs, then rewrites `dataset/train.jsonl`, `dataset/val.jsonl`, `dataset/test.jsonl`, and `dataset/dataset_manifest.json`.

## Environment

Install Python dependencies:

```bash
pip install -r requirements.txt
```

For development checks:

```bash
pip install -r requirements-dev.txt
ruff check .
python -m compileall -q code_executor resources training inference
```

For CUDA systems, install the PyTorch build that matches your driver before running the training script. The included `Dockerfile` records the environment used for the original experiment family.

## Training

Train one adapter from the included dataset:

```bash
python training/train_qwen3_8b.py
```

Outputs are written under `training/output/qwen3_8b/` and are intentionally gitignored.

## Inference

After training an adapter, evaluate it on the test split:

```bash
python inference/qwen3_8b.py
```

Predictions and metrics are written under `inference/lora/outputs/latest_full/`.

The main metrics are:

- `prediction_parseable`
- `compile_ok`
- `exact_match`
- `ast_match`

## Reproducibility Notes

- Dataset generation uses fixed hashing and fixed pseudo-random seeds.
- Model choices and output directories are fixed in the scripts rather than hidden behind many runtime options.
- Large artifacts such as LoRA adapters, checkpoints, logs, notebooks, and previous experiment outputs are excluded.
- ROS/InternVLN runtime wrappers are not required for dataset generation or model training. The public repository keeps only the tool signatures and offline stubs.
