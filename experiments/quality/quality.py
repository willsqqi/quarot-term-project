"""Compare FP16 and QuaRot on WikiText-2 and PIQA. See README.md for study and ablation commands."""
import argparse
import csv
import math
import gc
import os
import sys
import tempfile
from pathlib import Path

from results import COLUMNS, MODEL_ID, MODEL_REV, PROTOCOL, VARIANTS, atomic_text, completed, locked, read_json, signature, write_json
from staging import install


def ppl_only_completed(row, expected):
    expected = {**expected, "metrics": ["wikitext2_ppl"], "piqa_examples": 0}
    try:
        return (all(row.get(k) == value and k in row for k, value in expected.items())
                and row.get("piqa_acc") is None and row.get("piqa_acc_norm") is None
                and math.isfinite(row["wikitext2_ppl"]) and row["wikitext2_ppl"] > 0
                and all(isinstance(row[k], str) and row[k] for k in ("run_id", "gpu", "torch_version"))
                and all(math.isfinite(row[k]) and row[k] >= 0 for k in ("rotation_seconds", "weight_quant_seconds")))
    except (KeyError, TypeError):
        return False


def update_quality_csv(output):
    cache = output / ".checkpoints"
    with locked(cache / ".csv.lock"), atomic_text(output / "quality.csv") as stream:
        table = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        table.writeheader()
        for preset in ("smoke", "study"):
            for name in VARIANTS:
                row = read_json(cache / "7b" / preset / f"{name}.json")
                expected = signature(preset, name)
                if completed(row, expected) or ppl_only_completed(row, expected):
                    table.writerow(row)


def configure_memory(preset, scratch):
    import torch
    host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            host = min(host, int(Path(path).read_text()))
        except (OSError, ValueError):
            pass
    if host < 21_000_000_000:
        os.environ["QUAROT_CPU_SPILL_DIR"] = str(scratch)
    if preset == "study" and torch.cuda.get_device_properties(0).total_memory < 18 * 2**30:
        os.environ["QUAROT_DISK_CALIBRATION"] = "1"
        os.environ["QUAROT_CPU_SPILL_DIR"] = str(scratch)


def evaluate_group(args, names, tokenizer, test_tokens, piqa_file, folder, scratch, device_info):
    import torch
    import transformers
    from metrics import perplexity, piqa_scores
    from quantization import prepare_weights, set_cache_precision

    first = signature(args.preset, names[0])
    transformers.set_seed(first["seed"])
    model = transformers.LlamaForCausalLM.from_pretrained(
        first["model"], revision=first["revision"], torch_dtype=torch.float16,
        low_cpu_mem_usage=True, use_safetensors=True, attn_implementation="eager").eval()
    model.config.pretraining_tp = 1
    model.seqlen = first["sequence_length"]
    rotation_s, quant_s = prepare_weights(model, tokenizer, first["method"], first["rotation"],
                                          first["calibration_sequences"], first["seed"])
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    # A constrained GPU can replay the same unpadded sequences one decoder layer at a time.
    streamed = os.getenv("QUAROT_STREAM") == "1" or param_bytes + 1_600_000_000 > torch.cuda.mem_get_info()[0]
    if not streamed:
        model.to("cuda:0")
    model.config.use_cache = False
    scoring_mode = "layer-wise" if streamed else "whole-model"
    partial = folder / "partial" / device_info["run_id"] / scoring_mode
    partial.mkdir(parents=True, exist_ok=True)
    for name in names:
        row = {**signature(args.preset, name), **device_info}
        if row["method"] != "fp16":
            set_cache_precision(model, row["qk_rotation"], row["cache_bits"])
        tasks = "WikiText-2" if args.skip_piqa else "WikiText-2 and PIQA"
        print(f"Scoring {name} on {tasks}", flush=True)
        saved = read_json(partial / f"{name}.ppl.json")
        cached_ppl = saved.get("wikitext2_ppl")
        if (saved.get("ppl_targets") == row["ppl_targets"] and isinstance(cached_ppl, (int, float))
                and 0 < cached_ppl < float("inf")):
            ppl = cached_ppl
        else:
            limit = 2 if args.preset == "smoke" else None
            ppl, targets = perplexity(model, test_tokens, limit, streamed, scratch)
            if targets != row["ppl_targets"]:
                raise ValueError(f"WikiText-2 produced {targets} targets; expected {row['ppl_targets']}.")
            write_json(partial / f"{name}.ppl.json", dict(wikitext2_ppl=ppl, ppl_targets=targets))
        limit = 8 if args.preset == "smoke" else None
        if args.skip_piqa:
            row.update(metrics=["wikitext2_ppl"], piqa_examples=0, piqa_acc=None, piqa_acc_norm=None)
        else:
            raw, normalized = piqa_scores(model, tokenizer, piqa_file, limit, streamed, scratch, partial / name)
            row.update(piqa_acc=raw, piqa_acc_norm=normalized)
        row.update(wikitext2_ppl=ppl, rotation_seconds=rotation_s,
                   weight_quant_seconds=quant_s, evaluation_mode=scoring_mode,
                   disk_calibration=bool(os.getenv("QUAROT_DISK_CALIBRATION")),
                   disk_weights=bool(os.getenv("QUAROT_CPU_SPILL_DIR")))
        if getattr(model, "_quarot_wide_residuals", False):
            row["overflow_policy"] = "fp32_swiglu_and_residual_outliers_v1"
        valid = ppl_only_completed if args.skip_piqa else completed
        if not valid(row, signature(args.preset, name)):
            raise ValueError(f"Invalid quality measurements for {name}")
        write_json(folder / f"{name}.json", row)
        update_quality_csv(args.output)
        detail = "" if args.skip_piqa else f", PIQA {raw:.4f}, normalized {normalized:.4f}"
        print(f"{name}: PPL {ppl:.4f}{detail}", flush=True)


def run(args):
    import torch
    import transformers
    from metrics import piqa_validation, wiki_ids

    selection = args.variants or (["fp16", "quarot_gptq_kv4"] if args.preset == "smoke" else list(VARIANTS))
    folder = args.output / ".checkpoints" / args.model / args.preset
    folder.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    version = str(torch.__version__)
    run_id = f"{PROTOCOL}-{args.model}-{args.preset}-{gpu.replace(' ', '_')}-{version}"
    if os.getenv("QUAROT_STREAM") == "1":
        run_id += "-layerwise"
    device_info = dict(gpu=gpu, torch_version=version, run_id=run_id)
    with locked(folder / ".run.lock"):
        groups = {}
        for name in dict.fromkeys(selection):
            expected = {**signature(args.preset, name), **device_info}
            saved = read_json(folder / f"{name}.json")
            if completed(saved, expected) or (args.skip_piqa and ppl_only_completed(saved, expected)):
                print(f"Reusing {name}", flush=True)
            else:
                method, rotation, _, _ = VARIANTS[name]
                groups.setdefault((method, rotation), []).append(name)
        if groups:
            repo = Path(os.getenv("QUAROT_REPO", "/content/QuaRot")).resolve()
            with tempfile.TemporaryDirectory(prefix="quarot-", dir=os.getenv("QUAROT_SCRATCH")) as temp:
                scratch = Path(temp)
                install(repo, scratch)
                sys.path[:0] = [str(scratch), str(Path(__file__).parent.resolve()), str(repo / "fake_quant"), str(repo)]
                configure_memory(args.preset, scratch)
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    MODEL_ID, revision=MODEL_REV, use_fast=False)
                test_tokens = wiki_ids("test", tokenizer)
                piqa_file = None if args.skip_piqa else piqa_validation(folder)
                for names in groups.values():
                    print("Preparing " + ", ".join(names), flush=True)
                    evaluate_group(args, names, tokenizer, test_tokens, piqa_file, folder, scratch, device_info)
                    gc.collect()
                    torch.cuda.empty_cache()
        update_quality_csv(args.output)
    print(f"Results: {(args.output / 'quality.csv').resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("7b",), default="7b")
    parser.add_argument("--preset", choices=("smoke", "study"), default="smoke")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", help="Score only the named variants.")
    parser.add_argument("--skip-piqa", action="store_true", help="Score only WikiText-2 perplexity.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
