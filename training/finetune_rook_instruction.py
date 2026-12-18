#!/usr/bin/env python3
"""Isolated response-span experiment using only a verified Rook Brain checkpoint."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

from rook_brain import lr_at
from rook_tokenizer import ByteBPE
from train_rook_next import Rook

DATASET_ID = "OpenAssistant/oasst1"
DATASET_URL = "https://huggingface.co/datasets/OpenAssistant/oasst1"
DATASET_LICENSE = "Apache-2.0"
OBJECTIVE = "full-sequence next-token prediction"
ROOT = Path(__file__).resolve().parent


def build_examples(rows, max_history_messages=4):
    """Create Person A/Person B response pairs, grouped by whole conversation tree."""
    nodes = {}
    for row in rows:
        if row.get("deleted") is True or row.get("review_result") is False:
            continue
        if row.get("synthetic") is True:
            continue
        if str(row.get("lang", "")).lower() != "en":
            continue
        role = row.get("role")
        text = str(row.get("text") or "").strip()
        node_id = str(row.get("message_id") or "").strip()
        if not node_id or not text or role not in ("prompter", "assistant"):
            continue
        if len(text.encode("utf-8")) > 16000:
            continue
        nodes[node_id] = {
            "id": node_id,
            "parent": str(row.get("parent_id") or "").strip() or None,
            "role": role,
            "text": text,
            "tree_id": str(row.get("message_tree_id") or "").strip(),
        }

    examples, seen = [], set()
    for node_id in sorted(nodes):
        answer_node = nodes[node_id]
        parent_id = answer_node["parent"]
        if answer_node["role"] != "assistant" or parent_id not in nodes:
            continue
        if nodes[parent_id]["role"] != "prompter":
            continue

        history, cursor, visited = [], parent_id, set()
        while cursor in nodes and cursor not in visited:
            visited.add(cursor)
            current = nodes[cursor]
            history.append(current)
            cursor = current["parent"]
        history.reverse()
        if not history or history[-1]["role"] != "prompter":
            continue

        lines = []
        for message in history[-max_history_messages:]:
            speaker = "Person A" if message["role"] == "prompter" else "Person B"
            lines.append(f"{speaker}: {message['text']}")
        prompt = "\n".join(lines) + "\nPerson B:"
        answer = answer_node["text"]
        tree_id = answer_node["tree_id"] or history[0]["id"]
        key = (tree_id, prompt, answer)
        if key in seen:
            continue
        seen.add(key)
        examples.append({"root_id": tree_id, "prompt": prompt, "answer": answer})
    return examples


def split_examples(examples, seed=1701):
    """Split by complete conversation tree to prevent sibling-branch leakage."""
    roots = sorted({item["root_id"] for item in examples})
    rng = random.Random(seed)
    rng.shuffle(roots)
    if len(roots) < 20:
        raise ValueError(f"Need at least 20 distinct conversation trees; found {len(roots)}.")
    n_test = max(1, round(len(roots) * 0.05))
    n_valid = max(1, round(len(roots) * 0.05))
    if n_test + n_valid >= len(roots):
        raise ValueError("Not enough trees for train/validation/test splits.")
    test_roots = set(roots[:n_test])
    valid_roots = set(roots[n_test:n_test + n_valid])
    train_roots = set(roots[n_test + n_valid:])
    select = lambda group: [item for item in examples if item["root_id"] in group]
    return select(train_roots), select(valid_roots), select(test_roots)


def load_oasst_splits(seed=1701):
    print(f"Loading {DATASET_ID} train split ({DATASET_LICENSE})...", flush=True)
    dataset = load_dataset(DATASET_ID, split="train")
    examples = build_examples(dataset)
    train, valid, test = split_examples(examples, seed)
    if len(train) < 1000 or len(valid) < 50 or len(test) < 50:
        raise RuntimeError(
            f"Insufficient filtered data: train={len(train)}, validation={len(valid)}, test={len(test)}."
        )
    metadata = {
        "dataset": DATASET_ID,
        "url": DATASET_URL,
        "license": DATASET_LICENSE,
        "language": "en",
        "filters": ["deleted excluded", "negative review_result excluded",
                    "synthetic excluded", "split by conversation tree"],
        "examples": {"train": len(train), "validation": len(valid), "test": len(test)},
        "split_unit": "message_tree_id (fallback: root message)",
    }
    return train, valid, test, metadata


def pack_example(example, tokenizer, ctx, max_answer_tokens=96):
    """Mask prompt labels; train the response tokens and EOS only."""
    answer_ids = tokenizer.encode(example["answer"])
    if not answer_ids:
        return None
    answer_ids = answer_ids[:max(1, min(max_answer_tokens - 1, ctx // 2 - 1))]
    answer_ids.append(tokenizer.eos)
    prompt_ids = tokenizer.encode(example["prompt"])
    max_prompt_tokens = ctx - len(answer_ids)
    if max_prompt_tokens < 1:
        return None
    if len(prompt_ids) > max_prompt_tokens:
        prompt_ids = prompt_ids[-max_prompt_tokens:]
    prefix = [tokenizer.bos] + prompt_ids
    full = prefix + answer_ids
    if len(full) > ctx + 1:
        raise AssertionError("Packed example exceeds model context.")
    x = torch.tensor(full[:-1], dtype=torch.long)
    y = torch.tensor(full[1:], dtype=torch.long)
    y[:len(prompt_ids)] = -100
    return x, y


def make_batch(examples, tokenizer, ctx, batch_size, device):
    chosen = random.choices(examples, k=batch_size)
    packed = [pack_example(item, tokenizer, ctx) for item in chosen]
    packed = [item for item in packed if item is not None]
    if not packed:
        raise RuntimeError("Sampled batch contains no packable examples.")
    xs, ys = [], []
    for x, y in packed:
        xs.append(F.pad(x, (0, ctx - len(x)), value=tokenizer.pad))
        ys.append(F.pad(y, (0, ctx - len(y)), value=-100))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


@torch.no_grad()
def evaluate(model, examples, tokenizer, ctx, device, limit=512, batch_size=8):
    model.eval()
    chosen = examples[:limit]
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(chosen), batch_size):
        packed = [pack_example(item, tokenizer, ctx) for item in chosen[start:start + batch_size]]
        packed = [item for item in packed if item is not None]
        if not packed:
            continue
        xs, ys = [], []
        for x, y in packed:
            xs.append(F.pad(x, (0, ctx - len(x)), value=tokenizer.pad))
            ys.append(F.pad(y, (0, ctx - len(y)), value=-100))
        x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               ignore_index=-100, reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(y.ne(-100).sum().item())
    return total_loss / max(1, total_tokens)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "rook-instruction-experiment"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.steps < 1 or args.batch < 1 or args.accum < 1 or args.lr <= 0:
        raise SystemExit("steps, batch, accum and learning rate must be positive.")
    base_path = Path(args.base_checkpoint).resolve()
    if not base_path.is_file():
        raise SystemExit(f"Base checkpoint not found: {base_path}")
    out = Path(args.out_dir).resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty: {out}. Choose a new path or use --overwrite.")

    checkpoint = torch.load(base_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    if checkpoint.get("objective") != OBJECTIVE or checkpoint.get("pretrained_weights", False):
        raise SystemExit("Refusing checkpoint without verified from-scratch full-sequence provenance.")
    if config.get("position_scheme") != "prefix-right-pad-v2":
        raise SystemExit("Refusing checkpoint with an incompatible position scheme.")
    if not checkpoint.get("tokenizer"):
        raise SystemExit("Current BPE tokenizer is missing from the checkpoint.")
    tokenizer = ByteBPE.from_json(checkpoint["tokenizer"])
    if config.get("vocab") != tokenizer.vocab_size:
        raise SystemExit("Checkpoint vocabulary does not match its embedded tokenizer.")
    if config.get("tokenizer_sha256") != tokenizer.digest():
        raise SystemExit("Checkpoint tokenizer checksum does not match model configuration.")

    train, valid, test, data_meta = load_oasst_splits(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    model = Rook(config["d"], config["layers"], config["heads"], config["ctx"],
                 vocab=tokenizer.vocab_size).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    ctx = int(config["ctx"])
    base_validation = evaluate(model, valid, tokenizer, ctx, device)
    base_test = evaluate(model, test, tokenizer, ctx, device)
    print(json.dumps({"event": "base_response_loss", "validation_loss": base_validation,
                      "heldout_test_loss": base_test, "base_training_step": int(checkpoint.get("step", 0))}),
          flush=True)

    out.mkdir(parents=True, exist_ok=True)
    steps = 2 if args.smoke else args.steps
    batch_size = 2 if args.smoke else args.batch
    accum = 1 if args.smoke else args.accum
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    best_validation = float("inf")
    candidate_path = out / "instruction-candidate.pt"
    start = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(accum):
            x, y = make_batch(train, tokenizer, ctx, batch_size, device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite instruction-training loss.")
            (loss / accum).backward()
            running_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = lr_at(step, args.lr, args.warmup, steps, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == steps:
            validation_loss = evaluate(model, valid, tokenizer, ctx, device)
            print(json.dumps({"event": "instruction_training_step", "step": step,
                              "train_loss": running_loss / accum,
                              "validation_response_loss": validation_loss,
                              "learning_rate": lr,
                              "elapsed_seconds": round(time.time() - start, 1)}), flush=True)
            if validation_loss < best_validation:
                best_validation = validation_loss
                torch.save({
                    "model": model.state_dict(), "config": config,
                    "tokenizer": checkpoint["tokenizer"],
                    "step": int(checkpoint.get("step", 0)) + step,
                    "base_step": int(checkpoint.get("step", 0)),
                    "finetune_steps": step, "val_loss": best_validation,
                    "objective": OBJECTIVE,
                    "stage": "experimental_instruction_response_tuning",
                    "pretrained_weights": False, "external_inference_api": False,
                    "dataset": DATASET_ID, "dataset_license": DATASET_LICENSE,
                }, candidate_path)

    if not candidate_path.is_file():
        raise RuntimeError("No candidate checkpoint was produced.")
    best = torch.load(candidate_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"], strict=True)
    candidate_test = evaluate(model, test, tokenizer, ctx, device)
    passed = candidate_test < base_test
    report = {
        "status": "candidate_only_test_loss_improved" if passed else "candidate_only_test_loss_not_improved",
        "deployment": "never automatic; candidate requires separate capability benchmark and human review",
        "quality_gate": {
            "metric": "held-out OASST1 response-token loss",
            "base_test_loss": base_test,
            "candidate_test_loss": candidate_test,
            "improved": passed,
            "warning": "This metric is necessary evidence, not proof of better reasoning or general conversation.",
        },
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": sha256_file(base_path),
        "base_step": int(checkpoint.get("step", 0)),
        "candidate_step": int(best["step"]),
        "finetune_steps": int(best["finetune_steps"]),
        "validation_response_loss": float(best["val_loss"]),
        "heldout_test_response_loss": float(candidate_test),
        "architecture": "same random-init Rook Brain Transformer",
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "pretrained_weights": False, "external_inference_api": False,
        "objective": "answer-span next-token loss on Person B response examples",
        "tokenizer_sha256": tokenizer.digest(),
        "data": data_meta,
        "hyperparameters": {
            "steps": steps, "batch": batch_size, "gradient_accumulation": accum,
            "learning_rate": args.lr, "warmup": args.warmup,
            "minimum_learning_rate_ratio": args.min_lr_ratio,
        },
        "elapsed_seconds": round(time.time() - start, 1),
        "note": "The original base checkpoint is untouched. Do not publish this candidate based on loss alone.",
    }
    (out / "instruction-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("FINAL_INSTRUCTION_REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
