import argparse
import json
import random
import time
import math

import numpy as np
import torch
import torch.nn.functional as F

from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from vlm_common import (
    RESULTS,
    CHECKPOINTS,
    SEED,
    set_seed,
    load_model,
    read_manifest,
    manifest_hash,
    encode_example,
    resolve_answer_ids,
    forward_logits,
    predict,
    calculate_metrics,
    save_json,
    save_jsonl
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["qwen", "gemma"],
    required=True
)

parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--alpha", type=int, default=32)
parser.add_argument("--grad_accum", type=int, default=8)
parser.add_argument("--smoke", action="store_true")

args = parser.parse_args()

assert args.epochs >= 1
assert args.grad_accum >= 1

set_seed(SEED)

run_name = "smoke" if args.smoke else "full"

output = (
    RESULTS / "training" / args.model / run_name
)

adapter_root = (
    CHECKPOINTS / "adapters" / args.model / run_name
)

output.mkdir(parents=True, exist_ok=True)
adapter_root.mkdir(parents=True, exist_ok=True)

train_rows = read_manifest("train")
val_rows = read_manifest("validation")

if args.smoke:

    train_rows = train_rows[:16]
    val_rows = val_rows[:16]
    args.epochs = 1

base, processor = load_model(args.model)

answer_ids = resolve_answer_ids(
    processor,
    train_rows[0]
)

# Adapt language-model linear projections only.
# Explicit full module names prevent LoRA from
# accidentally targeting vision-encoder layers.

projection_names = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
}

target_modules = [
    name
    for name, module in base.named_modules()
    if isinstance(module, torch.nn.Linear)
    and "language_model" in name.split(".")
    and name.split(".")[-1] in projection_names
]

assert target_modules, "No valid language-model targets"

print("Number of LoRA target modules:",
      len(target_modules))

print("Example target modules:",
      target_modules[:7])

config = LoraConfig(
    r=args.rank,
    lora_alpha=args.alpha,
    lora_dropout=0.05,
    target_modules=target_modules,
    bias="none"
)

model = get_peft_model(base, config)

model.print_trainable_parameters()

base.config.use_cache = False

# Use non-reentrant checkpointing on the
# language model to reduce activation memory.

base.model.language_model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

trainable = [
    p for p in model.parameters()
    if p.requires_grad
]

trainable_count = sum(
    p.numel() for p in trainable
)

total_count = sum(
    p.numel() for p in model.parameters()
)

assert trainable_count > 0

for name, parameter in model.named_parameters():

    if parameter.requires_grad:

        assert "lora_" in name, name
        assert "language_model" in name, name

print("[OK] Only language-model LoRA weights are trainable")

optimizer = torch.optim.AdamW(
    trainable,
    lr=args.lr,
    weight_decay=0.01
)

steps_per_epoch = math.ceil(
    len(train_rows) / args.grad_accum
)

total_steps = steps_per_epoch * args.epochs

warmup_steps = max(
    1,
    int(0.05 * total_steps)
)

def lr_scale(step):

    if args.smoke:
        return 1.0

    if step < warmup_steps:

        return (
            (step + 1) / warmup_steps
        )

    progress = (
        (step - warmup_steps)
        / max(1, total_steps - warmup_steps)
    )

    return max(
        0.1,
        0.5 * (
            1 + math.cos(
                math.pi * min(progress, 1.0)
            )
        )
    )

scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lr_scale
)

run_config = {
    **vars(args),
    "seed": SEED,
    "train_examples": len(train_rows),
    "validation_examples": len(val_rows),
    "base_precision": "bfloat16",
    "trainable_parameters": trainable_count,
    "total_parameters_with_adapters": total_count,
    "trainable_percentage": (
        100 * trainable_count / total_count
    ),
    "target_modules": target_modules,
    "answer_token_ids": answer_ids,
    "train_manifest_sha256": manifest_hash("train"),
    "validation_manifest_sha256": (
        manifest_hash("validation")
    ),
    "objective": "full-vocabulary answer-token CE",
    "optimizer": "AdamW",
    "weight_decay": 0.01,
    "gradient_clip_norm": 1.0,
    "warmup_steps": warmup_steps
}

save_json(
    output / "training_config.json",
    run_config
)

global_step = 0
best_score = None
history = []

step_log = output / "training_steps.jsonl"

step_log.write_text("")

torch.cuda.reset_peak_memory_stats()

run_start = time.perf_counter()


for epoch in range(1, args.epochs + 1):

    model.train()

    # Keep the frozen vision modules in eval mode.

    if args.model == "qwen":

        base.model.visual.eval()

    else:

        base.model.vision_tower.eval()
        base.model.multi_modal_projector.eval()

    shuffled = train_rows.copy()

    random.Random(SEED + epoch).shuffle(shuffled)

    optimizer.zero_grad(set_to_none=True)

    epoch_losses = []

    torch.cuda.synchronize()

    epoch_start = time.perf_counter()

    progress = tqdm(
        range(0, len(shuffled), args.grad_accum),
        desc=f"{args.model} | epoch {epoch}"
    )

    for offset in progress:

        group = shuffled[
            offset:offset + args.grad_accum
        ]

        group_losses = []

        current_lr = optimizer.param_groups[0]["lr"]

        for row in group:

            inputs = encode_example(
                processor,
                row
            )

            logits = forward_logits(
                model,
                inputs
            )

            target = torch.tensor(
                [answer_ids[row["label"]]],
                dtype=torch.long,
                device="cuda"
            )

            # Only the correct assistant answer
            # token contributes to the loss.

            loss = F.cross_entropy(
                logits,
                target
            )

            assert torch.isfinite(loss), (
                "Non-finite training loss"
            )

            raw_loss = float(loss.detach().item())

            (
                loss / len(group)
            ).backward()

            group_losses.append(raw_loss)
            epoch_losses.append(raw_loss)

            del inputs, logits, loss, target

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                trainable,
                max_norm=1.0
            )
        )

        assert torch.isfinite(grad_norm), (
            "Non-finite gradient norm"
        )

        if global_step == 0:

            assert grad_norm.item() > 0, (
                "No learning signal reached the adapters"
            )

            print("\n[OK] Nonzero LoRA gradients")

        optimizer.step()
        scheduler.step()

        optimizer.zero_grad(set_to_none=True)

        global_step += 1

        record = {
            "epoch": epoch,
            "optimizer_step": global_step,
            "loss": float(np.mean(group_losses)),
            "gradient_norm": float(grad_norm.item()),
            "learning_rate": current_lr,
            "examples_in_step": len(group)
        }

        with open(step_log, "a") as f:

            f.write(json.dumps(record) + "\n")

        progress.set_postfix(
            loss=f"{record['loss']:.4f}",
            grad=f"{record['gradient_norm']:.3f}"
        )

        # Save an intermediate adapter every 50 steps.

        if global_step % 50 == 0:

            model.save_pretrained(
                str(adapter_root / "latest"),
                safe_serialization=True
            )

    torch.cuda.synchronize()

    training_seconds = (
        time.perf_counter() - epoch_start
    )

    train_loss = float(np.mean(epoch_losses))

    print("\nTraining loss:", train_loss)

    print(
        "Training throughput:",
        len(shuffled) / training_seconds,
        "examples/sec"
    )

    # Validation uses no optimizer updates.

    model.eval()

    val_predictions = []

    val_start = time.perf_counter()

    for row in tqdm(
        val_rows,
        desc="Validation"
    ):

        val_predictions.append(
            predict(
                model,
                processor,
                row,
                answer_ids
            )
        )

    val_metrics = calculate_metrics(
        val_predictions
    )

    val_seconds = (
        time.perf_counter() - val_start
    )

    epoch_record = {
        "epoch": epoch,
        "training_loss": train_loss,
        "training_seconds": training_seconds,
        "training_examples_per_second": (
            len(shuffled) / training_seconds
        ),
        "validation_seconds": val_seconds,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
        "validation": val_metrics
    }

    history.append(epoch_record)

    save_json(
        output / "training_history.json",
        history
    )

    save_jsonl(
        output / f"epoch_{epoch}_validation.jsonl",
        val_predictions
    )

    model.save_pretrained(
        str(adapter_root / f"epoch_{epoch}"),
        safe_serialization=True
    )

    # Select the checkpoint with highest validation
    # accuracy, breaking ties with lower binary NLL.

    score = (
        val_metrics["accuracy"],
        -val_metrics["binary_nll"]
    )

    if best_score is None or score > best_score:

        best_score = score

        model.save_pretrained(
            str(adapter_root / "best"),
            safe_serialization=True
        )

        save_json(
            output / "best_checkpoint.json",
            {
                "epoch": epoch,
                "path": str(adapter_root / "best"),
                "validation": val_metrics
            }
        )

    print(json.dumps(epoch_record, indent=2))


summary = {
    "model": args.model,
    "smoke_test": args.smoke,
    "optimizer_steps": global_step,
    "trainable_parameters": trainable_count,
    "trainable_percentage": (
        100 * trainable_count / total_count
    ),
    "total_seconds": (
        time.perf_counter() - run_start
    ),
    "peak_gpu_memory_gib": (
        torch.cuda.max_memory_allocated()
        / 1024**3
    ),
    "best_adapter": str(adapter_root / "best"),
    "history": history
}

save_json(
    output / "training_summary.json",
    summary
)

print("\n=== TRAINING SUMMARY ===")
print(json.dumps(summary, indent=2))

print("\n[OK] Training completed")
print("[OK] Adapter checkpoints:", adapter_root)

