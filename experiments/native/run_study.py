"""Run or resume an isolated native timing grid on one supported GPU."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys


HERE = Path(__file__).resolve().parent
UPSTREAM = "5008669b08c1f11f9b64d52d16fddd47ca754c5a"
MODELS = {"7b": "meta-llama/Llama-2-7b-hf", "13b": "meta-llama/Llama-2-13b-hf"}
METRICS = ("prefill_ms", "decode_ms_per_token", "decode_tokens_s", "prefill_peak_bytes",
           "decode_peak_bytes", "peak_allocated_bytes", "weight_bytes", "kv_payload_bytes", "kv_metadata_bytes")


def plan(preset):
    if preset == "study":
        return dict(grid=list(itertools.product([1, 4], [128, 512, 2048])),
                    tokens=128, warmup=5, repeats=20, calibration=128, profile_cases=[(1, 128), (4, 2048)])
    return dict(grid=[(1, 128)], tokens=8, warmup=1, repeats=2, calibration=4, profile_cases=[(1, 128)])


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def write_csv(path, rows):
    if rows:
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def patch_checkout(checkout):
    edits = {
        "e2e/checkpoint_utils/gptq_utils.py": [
            ("'self_attn.v_proj='", "'self_attn.v_proj'", 1),
            ("attention_mask=attention_mask, position_ids=position_ids)[0]",
             "attention_mask=attention_mask, position_ids=position_ids, cache_position=position_ids[0])[0]", 2)],
        "e2e/quantized_llama/modeling_llama.py": [
            ("self.rotary_emb(value_states, seq_len=kv_seq_len)", "self.rotary_emb(value_states, position_ids)", 1)]}
    for filename, replacements in edits.items():
        path = checkout / filename
        source = path.read_text()
        updated = source
        for before, after, expected in replacements:
            if updated.count(before) == expected:
                updated = updated.replace(before, after)
            elif updated.count(after) != expected:
                raise RuntimeError(f"Pinned source did not match the expected edit in {filename}.")
        if updated != source:
            temp = path.with_suffix(".py.tmp")
            temp.write_text(updated)
            temp.replace(path)


def completed_rows(path, mode, batch, length, repeats):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != repeats or any(
        (r["mode"], int(r["batch"]), int(r["prompt_tokens"]), int(r["rep"])) != (mode, batch, length, i)
        for i, r in enumerate(rows, 1)
    ):
        raise ValueError(f"Incomplete or mismatched repetition file {path}")
    return rows


def summarize(directory, setup):
    groups = {}
    rows = []
    for mode, (batch, length) in itertools.product(("fp16", "int4"), setup["grid"]):
        path = directory / f"{mode}-b{batch}-p{length}.csv"
        measured = completed_rows(path, mode, batch, length, setup["repeats"])
        if measured:
            rows.extend(measured)
            groups[(mode, batch, length)] = measured
    write_csv(directory / "repetitions.csv", rows)
    summaries, pairs, medians = [], [], {}
    for (mode, batch, length), group in groups.items():
        summary = dict(mode=mode, batch=batch, prompt_tokens=length, repetitions=len(group))
        median = {}
        for metric in METRICS:
            values = [float(row[metric]) for row in group]
            q1, _, q3 = statistics.quantiles(values, method="inclusive")
            median[metric] = statistics.median(values)
            summary.update({metric + "_median": median[metric], metric + "_q1": q1, metric + "_q3": q3})
        summaries.append(summary)
        medians[(mode, batch, length)] = median
    for batch, length in setup["grid"]:
        fp = medians.get(("fp16", batch, length))
        quant = medians.get(("int4", batch, length))
        if fp and quant:
            pairs.append(dict(batch=batch, prompt_tokens=length, prefill_speedup=fp["prefill_ms"]/quant["prefill_ms"],
                              decode_speedup=fp["decode_ms_per_token"]/quant["decode_ms_per_token"],
                              peak_memory_reduction_pct=100*(1-quant["peak_allocated_bytes"]/fp["peak_allocated_bytes"])))
    write_csv(directory / "summary.csv", summaries)
    write_csv(directory / "paired.csv", pairs)


def run(args):
    import fcntl
    import torch
    from huggingface_hub import HfApi, snapshot_download

    if platform.system() != "Linux" or platform.machine() != "x86_64" or not torch.cuda.is_available():
        raise RuntimeError("Native performance requires a Linux x86-64 NVIDIA GPU node.")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.major != 8:
        raise RuntimeError(f"{gpu.name} is sm{gpu.major}{gpu.minor}. Pinned packed kernels require sm8.x.")
    checkout = args.checkout.resolve()
    git = ["git", "-C", str(checkout)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError(f"Unexpected QuaRot revision {revision}")
    with (checkout / ".quarot-native-patch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        patch_checkout(checkout)

    model_id = MODELS[args.model]
    root = args.output.resolve() / args.model / args.preset / f"seed-{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "settings.json"
        previous = json.loads(manifest.read_text()) if manifest.exists() else {}
        model_rev = args.revision or previous.get("snapshot") or HfApi().model_info(model_id).sha
        if len(model_rev) != 40 or any(c not in "0123456789abcdef" for c in model_rev):
            raise ValueError("The model revision must be an immutable 40-character Git SHA.")
        base = snapshot_download(model_id, revision=model_rev, allow_patterns=[
            "model*.safetensors", "model.safetensors.index.json", "*.json", "tokenizer.model"])
        if not list(Path(base).glob("model*.safetensors")):
            raise FileNotFoundError("Snapshot does not contain safetensors model weights.")
        setup = plan(args.preset)
        worker = HERE / "native_benchmark.py"
        driver_version = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                  "--format=csv,noheader"], text=True).splitlines()[0]
        settings = dict(model=model_id, snapshot=model_rev, seed=args.seed, upstream=revision, gpu=gpu.name,
                        gpu_bytes=gpu.total_memory, driver=driver_version, sm=[gpu.major, gpu.minor],
                        torch=torch.__version__, cuda=torch.version.cuda,
                        worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(), **setup)
        if previous and previous != json.loads(json.dumps(settings)):
            raise RuntimeError("Run settings changed. Use a different --output directory.")
        save_json(manifest, settings)
        (root / "packages.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
        packed = root / "packed"
        common = [sys.executable, str(worker), "--base", base, "--model-id", model_id, "--packed", str(packed),
                  "--calibration", str(setup["calibration"]), "--seed", str(args.seed)]
        env = dict(os.environ, PYTHONPATH=str(checkout), TOKENIZERS_PARALLELISM="false")
        unsupported, missing_profiles = [], []
        for mode in ("fp16", "int4"):
            if mode == "int4":
                subprocess.run([*common, "--convert"], cwd=checkout, env=env, check=True)
            for batch, length in setup["grid"]:
                stem = f"{mode}-b{batch}-p{length}"
                final = root / (stem + ".csv")
                partial = root / (stem + ".pending.csv")
                oom = root / (stem + ".oom.json")
                cmd = [*common, "--dtype", mode, "--batch", str(batch), "--length", str(length),
                       "--tokens", str(setup["tokens"])]
                if not completed_rows(final, mode, batch, length, setup["repeats"]):
                    partial.unlink(missing_ok=True)
                    result = subprocess.run([*cmd, "--warmup", str(setup["warmup"]), "--repeats",
                                             str(setup["repeats"]), "--csv", str(partial)], cwd=checkout, env=env)
                    if result.returncode == 42:
                        save_json(oom, dict(model=model_id, gpu=gpu.name, mode=mode, batch=batch, prompt=length))
                        unsupported.append(stem)
                        continue
                    result.check_returncode()
                    if not completed_rows(partial, mode, batch, length, setup["repeats"]):
                        raise RuntimeError(f"No completed repetitions for {stem}")
                    partial.replace(final)
                    oom.unlink(missing_ok=True)
                    summarize(root, setup)
        if args.profiles != "none":
            for mode, (batch, length) in itertools.product(("fp16", "int4"), setup["profile_cases"]):
                stem = f"{mode}-b{batch}-p{length}"
                if stem in unsupported:
                    continue
                profile_dir = root / "profiles" / stem
                profile_dir.mkdir(parents=True, exist_ok=True)
                marker = profile_dir / (args.profiles + ".complete")
                if marker.is_file():
                    continue
                profiler = [sys.executable, str(HERE / "profile_native.py"), "--output", str(profile_dir)]
                if args.profiles == "nsys":
                    profiler.append("--skip-ncu")
                profiled = subprocess.run([*profiler, "--", *common, "--dtype", mode, "--batch", str(batch),
                    "--length", str(length), "--tokens", str(setup["tokens"]), "--warmup", "1", "--repeats", "1",
                    "--profile"], cwd=checkout, env=env)
                if profiled.returncode:
                    missing_profiles.append(stem)
                else:
                    marker.touch()
        summarize(root, setup)
        save_json(root / "status.json", dict(timing_grid_attempted=True, out_of_memory=unsupported,
                  profiling=args.profiles, pending_profiles=missing_profiles))
        if unsupported:
            raise SystemExit(f"Out of memory for {unsupported}. The timing grid is incomplete.")
        if missing_profiles:
            raise SystemExit(f"Missing profiles for {missing_profiles}. Check the Nsight logs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="7b")
    parser.add_argument("--preset", choices=["smoke", "study"], default="study")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("native-results"))
    parser.add_argument("--checkout", type=Path, default=Path("QuaRot"))
    parser.add_argument("--revision", help="Immutable Hugging Face model revision (default: resolve and record).")
    parser.add_argument("--profiles", choices=["all", "nsys", "none"], default="all")
    parser.add_argument("--plan", action="store_true", help="Print configuration; requires no GPU or account.")
    cli = parser.parse_args()
    if cli.plan:
        print(json.dumps({"model": MODELS[cli.model], "preset": cli.preset, **plan(cli.preset)}, indent=2))
    else:
        run(cli)
