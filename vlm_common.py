import json
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score
)

from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Gemma3ForConditionalGeneration
)

ROOT = Path("/gscratch/fsarwar/CVGL")
MANIFESTS = ROOT / "results/vlm/manifests"
CHECKPOINTS = ROOT / "checkpoints/vlm"
RESULTS = ROOT / "results/vlm"

SEED = 42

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

PROMPT = (
    "Which aerial candidate corresponds "
    "to the ground-level panorama? "
    "Respond only with A or B."
)


def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_manifest(split):

    path = MANIFESTS / f"{split}.jsonl"

    with open(path) as f:
        return [json.loads(line) for line in f]


def manifest_hash(split):

    path = MANIFESTS / f"{split}.jsonl"

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_json(path, data):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def save_jsonl(path, rows):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_model(model_key):

    name, model_class = MODELS[model_key]

    path = CHECKPOINTS / name

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Loading:", path)

    processor = AutoProcessor.from_pretrained(
        str(path),
        local_files_only=True
    )

    model = model_class.from_pretrained(
        str(path),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True
    )

    model.eval()

    print(
        "Total parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    return model, processor


def make_messages(row):

    return [{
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
                "text": PROMPT
            }
        ]
    }]


def encode_messages(processor, messages, generation):

    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=generation,
        return_dict=True,
        return_tensors="pt"
    )


def encode_example(processor, row):

    inputs = encode_messages(
        processor,
        make_messages(row),
        generation=True
    )

    return {
        key: (
            value.to(
                device="cuda",
                dtype=torch.bfloat16
            )
            if torch.is_floating_point(value)
            else value.to("cuda")
        )
        for key, value in inputs.items()
        if torch.is_tensor(value)
    }


def resolve_answer_ids(processor, row):

    # Verify label tokens in the actual multimodal
    # assistant-response context.

    messages = make_messages(row)

    prefix = encode_messages(
        processor,
        messages,
        generation=True
    )["input_ids"][0]

    answer_ids = {}

    for answer in ["A", "B"]:

        full_messages = messages + [{
            "role": "assistant",
            "content": [{
                "type": "text",
                "text": answer
            }]
        }]

        full_ids = encode_messages(
            processor,
            full_messages,
            generation=False
        )["input_ids"][0]

        assert len(full_ids) > len(prefix)

        assert torch.equal(
            full_ids[:len(prefix)],
            prefix
        ), "Chat-template prefix mismatch"

        suffix = full_ids[len(prefix):]

        first_id = int(suffix[0].item())

        decoded_first = processor.tokenizer.decode(
            [first_id],
            skip_special_tokens=True
        ).strip()

        decoded_suffix = processor.tokenizer.decode(
            suffix,
            skip_special_tokens=True
        ).strip()

        assert decoded_first == answer, (
            "Answer is not a single expected token",
            answer,
            decoded_first
        )

        assert decoded_suffix == answer, (
            "Unexpected assistant response suffix",
            decoded_suffix
        )

        answer_ids[answer] = first_id

    assert answer_ids["A"] != answer_ids["B"]

    print("Verified answer token IDs:", answer_ids)

    return answer_ids


def forward_logits(model, inputs):

    # Only calculate vocabulary logits at the last
    # prompt position, where the answer is predicted.

    outputs = model(
        **inputs,
        use_cache=False,
        logits_to_keep=1,
        return_dict=True
    )

    logits = outputs.logits[:, -1, :].float()

    return logits


@torch.inference_mode()
def predict(model, processor, row, answer_ids):

    torch.cuda.synchronize()
    start = time.perf_counter()

    inputs = encode_example(processor, row)

    logits = forward_logits(model, inputs)[0]

    log_probs = torch.log_softmax(logits, dim=-1)

    selected = log_probs[[
        answer_ids["A"],
        answer_ids["B"]
    ]]

    probabilities = torch.softmax(selected, dim=0)

    p_a, p_b = probabilities.cpu().tolist()

    answer_mass = float(
        selected.logsumexp(dim=0).exp().item()
    )

    greedy_token = int(logits.argmax().item())

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    prediction = "A" if p_a >= p_b else "B"

    confidence = max(p_a, p_b)

    entropy = -sum(
        p * np.log(max(p, 1e-12))
        for p in [p_a, p_b]
    )

    return {
        **row,
        "prediction": prediction,
        "correct": int(prediction == row["label"]),
        "p_A": p_a,
        "p_B": p_b,
        "confidence": confidence,
        "entropy": float(entropy),
        "answer_token_mass": answer_mass,
        "greedy_first_token_is_ab": int(
            greedy_token in answer_ids.values()
        ),
        "latency_seconds": elapsed
    }


def calculate_metrics(predictions):

    labels = np.array([
        int(r["label"] == "A")
        for r in predictions
    ])

    predicted = np.array([
        int(r["prediction"] == "A")
        for r in predictions
    ])

    probabilities = np.array([
        r["p_A"] for r in predictions
    ])

    correct = np.array([
        r["correct"] for r in predictions
    ])

    confidence = np.array([
        r["confidence"] for r in predictions
    ])

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predicted,
            average="macro",
            zero_division=0
        )
    )

    brier = np.mean(
        (probabilities - labels) ** 2
    )

    target_probs = np.where(
        labels == 1,
        probabilities,
        1 - probabilities
    )

    nll = -np.log(
        np.clip(target_probs, 1e-12, 1.0)
    ).mean()

    # Expected calibration error with 10 equal-width bins.

    ece = 0.0

    for i in range(10):

        lo = i / 10
        hi = (i + 1) / 10

        mask = (
            (confidence >= lo)
            & (
                (confidence <= hi)
                if i == 9
                else (confidence < hi)
            )
        )

        if mask.any():

            ece += (
                mask.mean()
                * abs(
                    confidence[mask].mean()
                    - correct[mask].mean()
                )
            )

    errors = 1 - correct
    uncertainty = 1 - confidence

    metrics = {
        "examples": len(predictions),
        "correct": int(correct.sum()),
        "accuracy": float(
            accuracy_score(labels, predicted)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "brier_score": float(brier),
        "binary_nll": float(nll),
        "ece_10_bins": float(ece),
        "mean_confidence": float(confidence.mean()),
        "mean_answer_token_mass": float(np.mean([
            r["answer_token_mass"]
            for r in predictions
        ])),
        "greedy_first_token_ab_rate": float(np.mean([
            r["greedy_first_token_is_ab"]
            for r in predictions
        ])),
        "mean_latency_seconds": float(np.mean([
            r["latency_seconds"]
            for r in predictions
        ])),
        "median_latency_seconds": float(np.median([
            r["latency_seconds"]
            for r in predictions
        ])),
        "error_detection_auroc": None,
        "error_detection_auprc": None,
        "accuracy_by_negative_type": {}
    }

    if len(np.unique(errors)) == 2:

        metrics["error_detection_auroc"] = float(
            roc_auc_score(errors, uncertainty)
        )

        metrics["error_detection_auprc"] = float(
            average_precision_score(
                errors,
                uncertainty
            )
        )

    for category in ["nearby", "distant"]:

        subset = [
            r for r in predictions
            if r["negative_type"] == category
        ]

        if subset:

            metrics["accuracy_by_negative_type"][
                category
            ] = {
                "examples": len(subset),
                "accuracy": float(np.mean([
                    r["correct"] for r in subset
                ]))
            }

    return metrics

