"""Run local Desklib AI detectors on the ICE timed-exam extracts.

This script never trains or fine-tunes the detectors. It scores each essay by
averaging the detector probabilities from balanced, non-overlapping token
chunks, then applies the model-card threshold of 0.5 to the essay average.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MAX_MODEL_TOKENS = 768
CHUNK_TOKENS = 700
FLAG_THRESHOLD = 0.5

GROUP_FOLDERS = {
    "Kenya": "ICE East Africa (Kenya)",
    "Nigeria": "ice-nig",
    "India": "ICE India",
    "Canada": "ICE-CAN",
    "USA": "ICE-USA",
}

MODEL_REPOS = {
    "standard": "desklib/ai-text-detector-v1.01",
    "academic": "desklib/ai-text-detector-academic-v1.01",
}


class DesklibDetector(nn.Module):
    """The architecture published in the two Desklib model cards."""

    def __init__(self, config: Any):
        super().__init__()
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        last_hidden_state = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        expanded_mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        pooled = (last_hidden_state * expanded_mask).sum(dim=1)
        pooled = pooled / expanded_mask.sum(dim=1).clamp(min=1e-9)
        return self.classifier(pooled).squeeze(-1)


def device_for_inference() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_detector(snapshot: Path, device: torch.device):
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = DesklibDetector(config)
    state = load_file(str(snapshot / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    del state
    model.to(device)
    model.eval()
    return model, tokenizer


def balanced_chunks(token_ids: list[int]) -> list[list[int]]:
    if not token_ids:
        return []
    count = math.ceil(len(token_ids) / CHUNK_TOKENS)
    base, remainder = divmod(len(token_ids), count)
    chunks = []
    start = 0
    for i in range(count):
        size = base + (1 if i < remainder else 0)
        chunks.append(token_ids[start : start + size])
        start += size
    if max(map(len, chunks)) > CHUNK_TOKENS:
        raise RuntimeError("Chunk exceeds the configured content-token limit")
    return chunks


def score_chunks(model, tokenizer, chunks: list[list[int]], device: torch.device) -> list[float]:
    if not chunks:
        return []
    probabilities = []
    for chunk in chunks:
        ids = tokenizer.build_inputs_with_special_tokens(chunk)
        if len(ids) > MAX_MODEL_TOKENS:
            raise RuntimeError(f"Prepared chunk has {len(ids)} tokens; limit is {MAX_MODEL_TOKENS}")
        mask = [1] * len(ids)
        # Each chunk is scored alone to keep memory use low on Apple MPS.
        ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        mask_tensor = torch.tensor([mask], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(ids_tensor, mask_tensor)
            probability = torch.sigmoid(logits).item()
        probabilities.append(float(probability))
        del logits, ids_tensor, mask_tensor
        if device.type == "mps":
            torch.mps.empty_cache()
    return probabilities


def load_rows(split: str) -> list[dict[str, str]]:
    rows = []
    expected_splits = {"train": "train", "locked-test": "locked_test"}
    for group, folder in GROUP_FOLDERS.items():
        manifest = ROOT / folder / "selection_manifest.csv"
        with manifest.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] == expected_splits[split]:
                    essay_path = (manifest.parent / row["clean_file"]).resolve()
                    if not essay_path.is_relative_to(ROOT) or not essay_path.is_file():
                        raise RuntimeError(f"Missing or unsafe essay path: {essay_path}")
                    rows.append({
                        "group": group,
                        "source_id": row["source_id"],
                        "split": split,
                        "path": str(essay_path),
                    })
    return rows


def run_model(model_name: str, snapshot: Path, rows: list[dict[str, str]], device: torch.device):
    model, tokenizer = load_detector(snapshot, device)
    print(f"Scoring {len(rows)} essays with {MODEL_REPOS[model_name]} on {device}...", flush=True)
    output = []
    for index, row in enumerate(rows, start=1):
        text = Path(row["path"]).read_text(encoding="utf-8")
        token_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        chunks = balanced_chunks(token_ids)
        scores = score_chunks(model, tokenizer, chunks, device)
        essay_score = sum(scores) / len(scores) if scores else float("nan")
        output.append({
            "group": row["group"],
            "source_id": row["source_id"],
            "split": row["split"],
            "model": MODEL_REPOS[model_name],
            "content_tokens": len(token_ids),
            "chunk_count": len(chunks),
            "chunk_scores": ";".join(f"{value:.8f}" for value in scores),
            "mean_ai_probability": f"{essay_score:.8f}",
            "flagged_ai": int(essay_score >= FLAG_THRESHOLD),
            "threshold": FLAG_THRESHOLD,
        })
        if index % 10 == 0 or index == len(rows):
            print(f"  {index}/{len(rows)} essays", flush=True)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return output


def prediction_path(split: str, model_name: str) -> Path:
    tag = "training" if split == "train" else "locked_test"
    return RESULTS / f"{tag}_{model_name}_predictions.csv"


def write_predictions(rows: list[dict[str, Any]], split: str, model_name: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = prediction_path(split, model_name)
    fields = [
        "group", "source_id", "split", "model", "content_tokens", "chunk_count",
        "chunk_scores", "mean_ai_probability", "flagged_ai", "threshold",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "locked-test"], required=True)
    parser.add_argument("--standard-model", type=Path, required=True)
    parser.add_argument("--academic-model", type=Path, required=True)
    args = parser.parse_args()

    rows = load_rows(args.split)
    if not rows:
        raise RuntimeError(f"No essays found for split {args.split}")
    if args.split == "locked-test":
        existing = [prediction_path(args.split, name) for name in MODEL_REPOS]
        if any(path.exists() for path in existing):
            raise RuntimeError("Locked test results already exist; refusing to open the holdout again")
    device = device_for_inference()
    snapshots = {"standard": args.standard_model, "academic": args.academic_model}
    for name, snapshot in snapshots.items():
        scored = run_model(name, snapshot, rows, device)
        result_path = write_predictions(scored, args.split, name)
        print(f"Saved {len(scored)} essay-model rows to {result_path}")


if __name__ == "__main__":
    main()
