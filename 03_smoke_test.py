import argparse
import json
import time
from pathlib import Path

import torch

from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Gemma3ForConditionalGeneration
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["qwen", "gemma"],
    required=True
)
args = parser.parse_args()

ROOT = Path("/gscratch/fsarwar/CVGL")

MODELS = {
    "qwen": (
        "Qwen3-VL-4B-Instruct",
        Qwen3VLForConditionalGeneration
    ),
    "gemma": (
        "Gemma-3-4B-Instruct",
        Gemma3ForConditionalGeneration
    )
}

name, model_class = MODELS[args.model]

path = ROOT / "checkpoints/vlm" / name

assert torch.cuda.is_available()
assert torch.cuda.is_bf16_supported()

print("GPU:", torch.cuda.get_device_name(0))
print("Loading:", name)

processor = AutoProcessor.from_pretrained(
    str(path),
    local_files_only=True
)

model = model_class.from_pretrained(
    str(path),
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map={"": 0},
    local_files_only=True
)

model.eval()

print(
    "Parameters:",
    f"{sum(p.numel() for p in model.parameters()):,}"
)

manifest = ROOT / "results/vlm/manifests/validation.jsonl"

with open(manifest) as f:

    examples = [
        json.loads(line)
        for line in f
    ][:3]

for row in examples:

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Ground-level panorama:"
            },
            {
                "type": "image",
                "url": row["ground"]
            },
            {
                "type": "text",
                "text": "Aerial candidate A:"
            },
            {
                "type": "image",
                "url": row["candidate_a"]
            },
            {
                "type": "text",
                "text": "Aerial candidate B:"
            },
            {
                "type": "image",
                "url": row["candidate_b"]
            },
            {
                "type": "text",
                "text": (
                    "Which aerial candidate corresponds "
                    "to the ground-level panorama? "
                    "Respond only with A or B."
                )
            }
        ]
    }]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    inputs = {
        key: (
            value.to(
                device="cuda",
                dtype=torch.bfloat16
            )
            if torch.is_floating_point(value)
            else value.to("cuda")
        )
        for key, value in inputs.items()
    }

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    new_tokens = output[
        :, inputs["input_ids"].shape[1]:
    ]

    response = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True
    )[0].strip()

    print("\nExample:", row["example_id"])
    print("Ground truth:", row["label"])
    print("Model response:", repr(response))
    print("Inference time:", round(elapsed, 3), "s")

    print(
        "Peak GPU allocated memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            2
        ),
        "GiB"
    )

print("\n[OK] Three-image inference completed")

