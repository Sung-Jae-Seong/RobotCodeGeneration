# RobotCodeGenerator Source Rows

Each `examples.jsonl` row groups multiple English natural-language variants for one target-code label.

Schema:
```json
{"natural_language": ["..."], "target_code": ["..."]}
```

Generation rule:
- Symbolic source rows are generated from `resources/symbolic_spec.yaml`.
- `direct_navigation` instructions are read only from `direct_navigation/interndata_n1_r2r_train_instructions.txt`.
- Final dataset splits are written by `resources/generate_symbolic_dataset.py`.

System prompts and tool descriptions are intentionally kept outside each row.
