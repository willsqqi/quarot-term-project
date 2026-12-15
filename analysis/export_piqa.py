"""Export the two pinned lm-eval PIQA score caches without copying question text."""
import argparse
import csv
import hashlib
import json
import math
import pickletools
import sqlite3
from pathlib import Path

MODELS = ("fp16", "quarot_gptq_kv4")


def read_scores(path):
    # Parse the float in the harness's (loglikelihood, is_greedy) record.
    # Never unpickle executable objects from a cache.
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    scores = {}
    try:
        for key, blob in db.execute("SELECT key, value FROM unnamed"):
            ops = [(op.name, value) for op, value, _ in pickletools.genops(blob)]
            numbers = [x for op, x in ops if op == "BINFLOAT"]
            if len(numbers) != 1 or not math.isfinite(numbers[0]):
                raise ValueError(f"Invalid score for {key} in {path.name}")
            scores[key] = numbers[0]
    finally:
        db.close()
    return scores


def export(study, cache, destination):
    data = (study / "piqa-validation.jsonl").read_bytes()
    expected = json.loads((study / "fp16.json").read_text())["piqa_validation_sha256"]
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected PIQA data or question order")
    scores = {m: read_scores(cache / f"{m}_rank0.db") for m in MODELS}
    rows = []
    for index, line in enumerate(data.splitlines()):
        q = json.loads(line)
        row = {"index": index, "label": q["label"]}
        for j in (0, 1):
            answer = q[f"sol{j + 1}"]
            row[f"chars{j}"] = len(answer)
            request = ["loglikelihood", f"Question: {q['goal']}\nAnswer:", " " + answer]
            key = hashlib.sha256(json.dumps(request).encode()).hexdigest()
            for m in MODELS:
                row[f"{m}_ll{j}"] = scores[m][key]
        rows.append(row)
    if len(rows) != 1838:
        raise ValueError("Expected 1,838 PIQA validation questions")
    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_run(study, destination):
    meta = [json.loads((study / f"{name}.json").read_text()) for name in MODELS]
    if any(row["piqa_examples"] != 1838 for row in meta):
        raise ValueError("Run the two complete accuracy evaluations first")
    if any((row["run_id"], row["evaluation_mode"]) != (meta[0]["run_id"], meta[0]["evaluation_mode"])
           for row in meta):
        raise ValueError("Both evaluations must use the same run ID and evaluation mode")
    cache = study / "partial" / meta[0]["run_id"] / meta[0]["evaluation_mode"]
    export(study, cache, destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path, help="quality/.checkpoints/7b/study in the run folder")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    export_run(args.study, args.output)
