import argparse
import json
import time

import torch
from tqdm import tqdm
from peft import PeftModel

from vlm_common import (
    RESULTS,
    load_model,
    read_manifest,
    manifest_hash,
    resolve_answer_ids,
    predict,
    calculate_metrics,
    save_json,
    save_jsonl,
    set_seed
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["qwen", "gemma"],
    required=True
)

parser.add_argument(
    "--splits",
    nargs="+",
    default=["validation"]
)

parser.add_argument(
    "--limit",
    type=int,
    default=None
)

parser.add_argument(
    "--adapter",
    type=str,
    default=None
)

args = parser.parse_args()

set_seed()

model, processor = load_model(args.model)

stage = "pretrained"

if args.adapter:

    print("Loading LoRA adapter:", args.adapter)

    model = PeftModel.from_pretrained(
        model,
        args.adapter,
        is_trainable=False
    )

    stage = "finetuned"

model.eval()

output_root = (
    RESULTS
    / ("baselines" if stage == "pretrained" else "finetuned")
    / args.model
)

if args.limit:
    output_root = output_root / f"pilot_{args.limit}"

output_root.mkdir(parents=True, exist_ok=True)

reference = read_manifest("validation")[0]

answer_ids = resolve_answer_ids(
    processor,
    reference
)

# Separate warm-up from timed evaluation.

print("Running warm-up inference...")

predict(
    model,
    processor,
    reference,
    answer_ids
)

all_metrics = {}

for split in args.splits:

    rows = read_manifest(split)

    if args.limit:
        rows = rows[:args.limit]

    print(f"\nEvaluating {split}: {len(rows)} examples")

    predictions = []

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for row in tqdm(
        rows,
        desc=f"{args.model} | {split}"
    ):

        result = predict(
            model,
            processor,
            row,
            answer_ids
        )

        predictions.append(result)

    elapsed = time.perf_counter() - start

    metrics = calculate_metrics(predictions)

    metrics.update({
        "model": args.model,
        "stage": stage,
        "split": split,
        "adapter": args.adapter,
        "manifest_sha256": manifest_hash(split),
        "total_seconds": elapsed,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )
    })

    save_jsonl(
        output_root / f"{split}_predictions.jsonl",
        predictions
    )

    save_jsonl(
        output_root / f"{split}_failures.jsonl",
        [r for r in predictions if not r["correct"]]
    )

    save_json(
        output_root / f"{split}_metrics.json",
        metrics
    )

    all_metrics[split] = metrics

    print(json.dumps(metrics, indent=2))

save_json(
    output_root / "evaluation_summary.json",
    all_metrics
)

print("\n[OK] Results saved to:", output_root)

