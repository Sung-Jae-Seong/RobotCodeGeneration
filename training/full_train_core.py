import ast
import gc
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


project_dir = Path(__file__).resolve().parents[1]


seed = 42
max_length = 384
micro_batch_size = 1
gradient_accumulation_steps = 8
eval_every_steps = 25
eval_generation_limit = 16
max_new_tokens = 128
system_prompt = (project_dir / "resources/system_prompt_robot_light.txt").read_text(encoding="utf-8").strip()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False) + "\n")


def read_jsonl(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def set_seed():
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def quant_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=model_dtype(),
        bnb_4bit_use_double_quant=True,
    )


def model_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def mask_special_token_labels(tokenizer, token_ids):
    special_ids = set(tokenizer.all_special_ids or [])
    return [-100 if token_id in special_ids else token_id for token_id in token_ids]


def completion_tensors(tokenizer, prompt, answer):
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if len(answer_ids) >= max_length:
        input_ids = answer_ids[:max_length]
        labels = mask_special_token_labels(tokenizer, input_ids)
    else:
        prompt_ids = prompt_ids[-(max_length - len(answer_ids)):]
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + mask_special_token_labels(tokenizer, answer_ids)
    return input_ids, labels


def causal_loss(model, batch):
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)
    labels = batch["labels"].to(model.device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    return torch.nn.functional.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
        labels[:, 1:].contiguous().view(-1),
        ignore_index=-100,
    )


def pad_batch(encoded_rows, tokenizer):
    max_len = max(len(input_ids) for input_ids, *_rest in encoded_rows)
    pad_id = tokenizer.pad_token_id
    input_tensors = []
    label_tensors = []
    attention_tensors = []
    for row in encoded_rows:
        input_ids = row[0]
        labels = row[1]
        pad_len = max_len - len(input_ids)
        input_tensors.append(input_ids + [pad_id] * pad_len)
        label_tensors.append(labels + [-100] * pad_len)
        attention_tensors.append([1] * len(input_ids) + [0] * pad_len)
    return {
        "input_ids": torch.tensor(input_tensors, dtype=torch.long),
        "attention_mask": torch.tensor(attention_tensors, dtype=torch.long),
        "labels": torch.tensor(label_tensors, dtype=torch.long),
    }


def ast_dump_or_none(code):
    try:
        return ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        return None


def ast_tree_or_none(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not tree.body:
        return None
    return tree


def clean_code(text):
    text = (text or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    elif "<think>" in text:
        text = text.split("<think>", 1)[0].strip()
    if "```python" in text:
        text = text.split("```python", 1)[1]
    if "```" in text:
        text = text.split("```", 1)[0]
    for marker in ["<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|dlm_pad|>"]:
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def row_metrics(prediction, target_code):
    cleaned_prediction = clean_code(prediction)
    cleaned_target = clean_code(target_code)
    pred_tree = ast_tree_or_none(cleaned_prediction)
    pred_ast = ast.dump(pred_tree, include_attributes=False) if pred_tree is not None else None
    target_ast = ast_dump_or_none(cleaned_target)
    try:
        compile(cleaned_prediction, "<prediction>", "exec")
        compile_ok = pred_tree is not None
    except SyntaxError:
        compile_ok = False
    return {
        "cleaned_prediction": cleaned_prediction,
        "parseable": pred_ast is not None,
        "compile_ok": compile_ok,
        "exact_match": cleaned_prediction == cleaned_target,
        "ast_match": pred_ast is not None and pred_ast == target_ast,
    }


class CausalDataset:
    def __init__(self, rows, tokenizer, prompt_builder):
        self.rows = rows
        self.tokenizer = tokenizer
        self.prompt_builder = prompt_builder

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        answer = row["target_code"].strip() + (self.tokenizer.eos_token or "")
        return completion_tensors(self.tokenizer, self.prompt_builder(self.tokenizer, row), answer)


class CausalCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        return pad_batch(batch, self.tokenizer)


def build_loader(rows, tokenizer, shuffle):
    dataset = CausalDataset(rows, tokenizer, chat_prompt)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=micro_batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        collate_fn=CausalCollator(tokenizer),
    )


def chat_prompt(tokenizer, row):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["natural_language"]},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if "Qwen3" in getattr(tokenizer, "name_or_path", ""):
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


def load_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config(),
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules="all-linear"))
    model.train()
    return model, tokenizer


def generate(model, tokenizer, row):
    prompt = chat_prompt(tokenizer, row)
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()


def evaluate_generation(model, tokenizer, rows, prediction_path):
    if prediction_path.exists():
        prediction_path.unlink()
    counts = {"parseable": 0, "compile_ok": 0, "exact_match": 0, "ast_match": 0}
    for row in rows:
        prediction = generate(model, tokenizer, row)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        metrics = row_metrics(prediction, row["target_code"])
        for key in counts:
            counts[key] += int(metrics[key])
        append_jsonl(prediction_path, {
            "id": row["id"],
            "natural_language": row["natural_language"],
            "target_code": row["target_code"],
            "prediction": prediction,
            **metrics,
        })
    return {
        "rows": len(rows),
        "prediction_parseable": counts["parseable"],
        "compile_ok": counts["compile_ok"],
        "exact_match": counts["exact_match"],
        "ast_match": counts["ast_match"],
        "prediction_path": str(prediction_path),
    }


def train_model(model_name, model_path, output_dir):
    set_seed()
    train_rows = read_jsonl(project_dir / "dataset/train.jsonl")
    val_rows = read_jsonl(project_dir / "dataset/val.jsonl")
    eval_generation_rows = val_rows[:eval_generation_limit]
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    load_start = time.perf_counter()
    model, tokenizer = load_model(model_path)
    train_loader = build_loader(train_rows, tokenizer, True)
    val_loader = build_loader(val_rows, tokenizer, False)
    recipe = "Qwen3-8B completion-only causal LoRA SFT"
    learning_rate = 2e-4
    load_seconds = time.perf_counter() - load_start

    from bitsandbytes.optim import PagedAdamW8bit

    optimizer = PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    optimizer.zero_grad(set_to_none=True)
    best_score = (-1, -1, float("-inf"))
    best_step = 0
    best_eval_loss = None
    optimizer_steps = 0
    estimated_total_optimizer_steps = math.ceil(len(train_loader) / gradient_accumulation_steps)
    train_losses = []
    start = time.perf_counter()

    for batch in train_loader:
        loss = causal_loss(model, batch) / gradient_accumulation_steps
        loss.backward()
        train_losses.append(float(loss.detach().cpu()) * gradient_accumulation_steps)
        if len(train_losses) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if optimizer_steps % eval_every_steps == 0:
                eval_losses = []
                model.eval()
                with torch.no_grad():
                    for batch_index, val_batch in enumerate(val_loader, 1):
                        eval_losses.append(float(causal_loss(model, val_batch).detach().cpu()))
                        if batch_index >= 8:
                            break
                eval_loss = sum(eval_losses) / max(1, len(eval_losses))
                metrics = evaluate_generation(
                    model,
                    tokenizer,
                    eval_generation_rows,
                    output_dir / "checkpoint_eval" / f"step_{optimizer_steps:03d}_predictions.jsonl",
                )
                score = (
                    metrics["compile_ok"],
                    metrics["prediction_parseable"],
                    -eval_loss,
                )
                checkpoint_dir = output_dir / f"checkpoint_step_{optimizer_steps:03d}"
                model.save_pretrained(str(checkpoint_dir))
                tokenizer.save_pretrained(str(checkpoint_dir))
                torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
                if score > best_score:
                    best_score = score
                    best_step = optimizer_steps
                    best_eval_loss = eval_loss
                    model.save_pretrained(str(output_dir / "best_adapter"))
                    tokenizer.save_pretrained(str(output_dir / "best_adapter"))
                save_json(output_dir / "progress.json", {
                    "optimizer_steps": optimizer_steps,
                    "estimated_total_optimizer_steps": estimated_total_optimizer_steps,
                    "elapsed_seconds": time.perf_counter() - start,
                    "latest_eval_loss": eval_loss,
                    "latest_generation_metrics": metrics,
                    "optimizer_state_path": str(checkpoint_dir / "optimizer.pt"),
                    "best_score": best_score,
                    "best_step": best_step,
                    "best_eval_loss": best_eval_loss,
                })
                model.train()

    if best_step == 0:
        model.save_pretrained(str(output_dir / "best_adapter"))
        tokenizer.save_pretrained(str(output_dir / "best_adapter"))
        best_step = optimizer_steps
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    metrics = {
        "model_name": model_name,
        "model_path": model_path,
        "kind": "causal",
        "recipe": recipe,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "val_generation_rows": len(eval_generation_rows),
        "eval_generation_limit": eval_generation_limit,
        "load_seconds": load_seconds,
        "train_seconds": time.perf_counter() - start,
        "optimizer": "PagedAdamW8bit",
        "optimizer_steps": optimizer_steps,
        "estimated_total_optimizer_steps": estimated_total_optimizer_steps,
        "best_step": best_step,
        "best_eval_loss": best_eval_loss,
        "best_score": best_score,
        "mean_train_loss": sum(train_losses) / max(1, len(train_losses)),
        "best_adapter_dir": str(output_dir / "best_adapter"),
    }
    save_json(output_dir / "metrics.json", metrics)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def inference_device_map():
    return {"": 0}


def load_lora_for_inference(model_path, adapter_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=model_dtype(),
        device_map=inference_device_map(),
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def infer_model(model_name, model_path, adapter_dir, output_dir):
    set_seed()
    test_rows = read_jsonl(project_dir / "dataset/test.jsonl")
    output_dir.mkdir(parents=True, exist_ok=True)
    load_start = time.perf_counter()
    model, tokenizer = load_lora_for_inference(model_path, adapter_dir)
    load_seconds = time.perf_counter() - load_start
    start = time.perf_counter()
    metrics = evaluate_generation(
        model,
        tokenizer,
        test_rows,
        output_dir / (f"{model_name}_test_predictions.jsonl"),
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    metrics.update({
        "model_name": model_name,
        "model_path": model_path,
        "kind": "causal",
        "adapter_dir": str(adapter_dir),
        "load_seconds": load_seconds,
        "inference_seconds": time.perf_counter() - start,
        "decode": "temp=0,greedy",
    })
    save_json(output_dir / (f"{model_name}_test_predictions.metrics.json"), metrics)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics
