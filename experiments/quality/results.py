"""Study definitions, per-variant evidence and the user-facing comparison table."""
import csv
import fcntl
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

PROTOCOL = "quarot-quality-v1"
QUAROT_REV = "5008669b08c1f11f9b64d52d16fddd47ca754c5a"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
PIQA_SHA256 = "72d796eb6ed456cc9335dd16e2249051c975e3b10d6bdb26e4c0af9dacbd014a"
MODEL_ID = "meta-llama/Llama-2-7b-hf"
MODEL_REV = "01c7f73d771dfac7d292323805ebc428287df4f9"
# Method, weight rotation, post-RoPE Q/K rotation, KV precision.
VARIANTS = {
    "fp16": ("fp16", False, False, 16),
    "quarot_gptq_kv4": ("gptq", True, True, 4),
    "rtn_kv4": ("rtn", True, True, 4),
    "unrotated_kv16": ("gptq", False, False, 16),
    "rotated_kv16": ("gptq", True, False, 16),
    "rotated_qk_kv16": ("gptq", True, True, 16),
}
COLUMNS = ("model", "preset", "variant", "wikitext2_ppl", "piqa_acc", "piqa_acc_norm",
           "ppl_targets", "piqa_examples", "calibration_sequences", "rotation_seconds", "weight_quant_seconds")


def signature(preset, name):
    method, rotated, qk, bits = VARIANTS[name]
    return dict(protocol=PROTOCOL, model=MODEL_ID, revision=MODEL_REV,
                preset=preset, variant=name, method=method, rotation=rotated, qk_rotation=qk, cache_bits=bits,
                seed=0, quarot_commit=QUAROT_REV, wiki_revision=WIKI_REV, piqa_validation_sha256=PIQA_SHA256,
                sequence_length=2048, piqa_examples=8 if preset=="smoke" else 1838,
                ppl_targets=4094 if preset=="smoke" else 339802,
                calibration_sequences=(4 if preset=="smoke" else 128) if method=="gptq" else 0,
                quantization="FP16" if method=="fp16" else "simulated", weight_clip=method!="fp16",
                activation_clip=None if method=="fp16" else 0.9,
                cache_group=128 if bits==4 else None, cache_clip=0.95 if bits==4 else None)


def read_json(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def completed(row, expected):
    try:
        return (all(k in row and row[k] == v for k, v in expected.items())
                and math.isfinite(row["wikitext2_ppl"]) and row["wikitext2_ppl"] > 0
                and 0 <= row["piqa_acc"] <= 1 and 0 <= row["piqa_acc_norm"] <= 1
                and all(isinstance(row[k], str) and row[k] for k in ("run_id", "gpu", "torch_version"))
                and all(math.isfinite(row[k]) and row[k] >= 0 for k in ("rotation_seconds", "weight_quant_seconds")))
    except (KeyError, TypeError):
        return False


@contextmanager
def locked(path):
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic_text(path):
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as f:
        try:
            yield f
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write_json(path, row):
    with atomic_text(path) as f:
        json.dump(row, f, indent=2, allow_nan=False)


def update_csv(output):
    cache = output / ".checkpoints"
    with locked(cache / ".csv.lock"), atomic_text(output / "quality.csv") as f:
        table = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        table.writeheader()
        for preset in ("smoke", "study"):
            for name in VARIANTS:
                row = read_json(cache / "7b" / preset / f"{name}.json")
                if completed(row, signature(preset, name)):
                    table.writerow(row)
