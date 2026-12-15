"""Read experiment records. No CUDA, model downloads or third-party imports."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
MODES = ("fp16", "int4")
MAIN = ("fp16", "quarot_gptq_kv4")
# Weight quantizer, model rotation, Q/K rotation, KV bit width
VARIANTS = {
    "fp16": ("fp16", False, False, 16),
    "unrotated_kv16": ("gptq", False, False, 16),
    "rotated_kv16": ("gptq", True, False, 16),
    "rotated_qk_kv16": ("gptq", True, True, 16),
    "quarot_gptq_kv4": ("gptq", True, True, 4),
    "rtn_kv4": ("rtn", True, True, 4),
}
GRID = [(b, p) for b in (1, 4) for p in (128, 512, 2048)]
PROFILE_GRID = [(1, 128), (4, 2048)]
MODEL = "meta-llama/Llama-2-7b-hf"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
PIQA_SHA = "72d796eb6ed456cc9335dd16e2249051c975e3b10d6bdb26e4c0af9dacbd014a"
MODEL_REV = "01c7f73d771dfac7d292323805ebc428287df4f9"
UPSTREAM = "5008669b08c1f11f9b64d52d16fddd47ca754c5a"


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quality(folder, names):
    result = {}
    for name in names:
        r = load(folder / (name + ".json"))
        check((r["method"], r["rotation"], r["qk_rotation"], r["cache_bits"]) == VARIANTS[name],
              f"Incorrect settings for {name}")
        check(r["variant"] == name and r["quarot_commit"] == UPSTREAM and r["revision"] == MODEL_REV
              and r["model"] == MODEL and r["wiki_revision"] == WIKI_REV
              and r["piqa_validation_sha256"] == PIQA_SHA and r["sequence_length"] == 2048
              and r["seed"] == 0 and r["preset"] == "study" and r["ppl_targets"] == 339802
              and r["calibration_sequences"] == (128 if r["method"] == "gptq" else 0)
              and r["piqa_examples"] == (1838 if name in MAIN else 0)
              and 0 < r["wikitext2_ppl"] < math.inf, f"Incomplete or incompatible record for {name}")
        if name == "unrotated_kv16":
            check(r.get("overflow_policy") == "fp32_swiglu_and_residual_outliers_v1",
                  "Unexpected unrotated overflow handling")
        result[name] = r
    check(len({(r["gpu"], r["torch_version"]) for r in result.values()}) == 1,
          "Quality runs use different hardware or PyTorch versions")
    return result


def score_pairs(path, records):
    """Recompute each prediction. Ties go to the first choice, as in lm-eval."""
    rows = read(path)
    check([int(r["index"]) for r in rows] == list(range(1838)), "Missing or duplicate PIQA indices")
    raw = Counter()
    normalized = Counter()
    paired = Counter()
    for r in rows:
        label = int(r["label"])
        chars = [int(r[f"chars{i}"]) for i in range(2)]
        check(label in (0, 1) and min(chars) > 0, "Invalid PIQA label or answer length")
        flags = []
        for m in MAIN:
            u, v = (float(r[f"{m}_ll{i}"]) for i in range(2))
            check(math.isfinite(u) and math.isfinite(v), "Nonfinite PIQA score")
            raw[m] += int(v > u) == label
            good = int(v / chars[1] > u / chars[0]) == label
            normalized[m] += good
            flags.append(good)
        paired[tuple(flags)] += 1
    n = len(rows)
    for m in MAIN:
        for key, successes in (("piqa_acc", raw[m]), ("piqa_acc_norm", normalized[m])):
            check(math.isclose(successes / n, records[m][key]), f"{m} scores disagree with {key}")
    a, b = paired[True, False], paired[False, True]
    discordant = a + b
    p = min(1, 2 * sum(math.comb(discordant, i) for i in range(min(a, b) + 1)) / 2**discordant)
    stats = dict(questions=n, both=paired[True, True], fp16_only=a, quarot_only=b,
                 neither=paired[False, False], gap_percentage_points=100*(a-b)/n,
                 exact_mcnemar_two_sided_p=p)
    return raw, normalized, stats


def settings(timing):
    cfg = load(timing / "settings.json")
    expected = dict(model=MODEL, snapshot=MODEL_REV, upstream=UPSTREAM, tokens=128, seed=0,
                    repeats=20, warmup=5, calibration=128, grid=list(map(list, GRID)),
                    profile_cases=list(map(list, PROFILE_GRID)))
    for k, v in expected.items():
        check(cfg[k] == v, f"Study setting {k} is {cfg[k]}, expected {v}")
    worker = ROOT / "experiments/native/native_benchmark.py"
    digest = hashlib.sha256(worker.read_bytes()).hexdigest()
    check(digest == cfg["worker_sha256"], "Native benchmark differs from the run. Check LF line endings.")
    return cfg


def benchmarks(timing, cfg, statistic):
    metrics = ("prefill_ms", "decode_ms_per_token", "decode_tokens_s", "prefill_peak_bytes",
               "decode_peak_bytes", "peak_allocated_bytes", "weight_bytes", "kv_payload_bytes",
               "kv_metadata_bytes")
    runs = {}
    for b, length in GRID:
        for mode in MODES:
            file = timing / f"{mode}-b{b}-p{length}.csv"
            group = read(file)
            check(len(group) == cfg["repeats"], f"Missing measurements in {file.name}")
            for index, row in enumerate(group, 1):
                metadata = dict(mode=mode, batch=b, prompt_tokens=length, rep=index, repeats=cfg["repeats"],
                                generated=cfg["tokens"], decode_steps=cfg["tokens"]-1, warmups=cfg["warmup"],
                                snapshot=cfg["snapshot"], seed=cfg["seed"], gpu=cfg["gpu"], model=cfg["model"],
                                calibration=cfg["calibration"])
                check(all(row[k] == str(v) for k, v in metadata.items()), f"{file.name}, repetition {index}")
                check(all(0 <= float(row[k]) < math.inf for k in metrics)
                      and float(row["prefill_ms"]) > 0 and float(row["decode_ms_per_token"]) > 0,
                      f"Invalid metric in {file.name}")
                check(int(row["peak_allocated_bytes"]) == max(int(row["prefill_peak_bytes"]),
                      int(row["decode_peak_bytes"])), "Inconsistent peak memory")
                row["request_s"] = (float(row["prefill_ms"]) + int(row["decode_steps"])
                                    * float(row["decode_ms_per_token"])) / 1000
            for stat, fn in (("median", median), ("mean", mean)):
                data = {k: fn(float(r[k]) for r in group) for k in (*metrics, "request_s")}
                runs[stat, mode, b, length] = dict(statistic=stat, mode=mode, batch=b,
                                                  prompt=length, repetitions=len(group), **data)
    selected = [r for r in runs.values() if r["statistic"] == statistic]
    pairs = []
    for b, p in GRID:
        f, q = (runs[statistic, m, b, p] for m in MODES)
        pairs.append(dict(batch=b, prompt=p, prefill_ratio=f["prefill_ms"]/q["prefill_ms"],
                          decode_ratio=f["decode_ms_per_token"]/q["decode_ms_per_token"],
                          fp16_decode_gb=f["decode_peak_bytes"]/1e9, int4_decode_gb=q["decode_peak_bytes"]/1e9,
                          decode_memory_ratio=f["decode_peak_bytes"]/q["decode_peak_bytes"],
                          fp16_peak_gb=f["peak_allocated_bytes"]/1e9, int4_peak_gb=q["peak_allocated_bytes"]/1e9,
                          peak_saved_pct=100*(1-q["peak_allocated_bytes"]/f["peak_allocated_bytes"]),
                          fp16_request_s=f["request_s"], int4_request_s=q["request_s"]))
    return list(runs.values()), selected, pairs


def roofline(rows):
    """Replay the useful-work model. Traffic is estimated, with KV metadata excluded."""
    hidden, mlp, layers, vocab = 4096, 11008, 32, 32000
    weights = layers * (4 * hidden**2 + 3 * hidden * mlp) + hidden * vocab
    points = []
    for r in rows:
        b, p, m = r["batch"], r["prompt"], r["mode"]
        payload = r["kv_payload_bytes"] / (b * (p + 128))
        for phase in ("decode", "prefill"):
            if phase == "prefill":
                tokens, context, cache, ms = b*p, (p+1)/2, b*p, r["prefill_ms"]
            else:
                # Last 127 tokens are decoded. Mean context averages p+1 through p+127.
                tokens, context, cache, ms = b, p+64, b*(p+65), r["decode_ms_per_token"]
            ops = 2*weights*tokens + 4*layers*hidden*tokens*context
            traffic = r["weight_bytes"] + payload*cache
            intensity = ops / traffic
            rate = ops / (ms * 1e9)
            roof = min(312 if m == "fp16" else 1248, 1.555 * intensity)
            points.append(dict(phase=phase, mode=m, batch=b, prompt=p, time_ms=ms, useful_ops=ops,
                               estimated_bytes=traffic, ops_per_byte=intensity, useful_tops=rate,
                               reference_tops=roof, percent_of_roof=100*rate/roof))
    return points


def profiles(folder):
    """Start with per-kernel aggregates, without counting nested NVTX durations twice."""
    report = []
    for b, p in PROFILE_GRID:
        for m in MODES:
            case = folder / f"{m}-b{b}-p{p}"
            kernels = read(case / "phase_kernels.csv")
            status = read(case / "profiling_status.csv")
            check(not any(s["tool"] == "nsys" and s["status"] == "failed" for s in status),
                  f"Incomplete Nsight Systems profile in {case}")
            for phase in ("prefill", "decode"):
                check(any(s["tool"]=="nsys" and s["phase"]==phase and s["status"]=="ok"
                          for s in status), f"Missing {phase} status in {case}")
                selected = [r for r in kernels if r["phase"]==phase]
                durations = Counter()
                launches = 0
                for row in selected:
                    ms = float(row["kernel_ms"])
                    check(0 <= ms < math.inf and int(row["launches"]) > 0, "Malformed kernel record")
                    durations[row["kernel_family"]] += ms
                    launches += int(row["launches"])
                total = math.fsum(durations.values())
                check(total > 0 and launches > 0, f"Missing {phase} kernels in {case.name}")
                detail = next(s["detail"] for s in status if s["tool"]=="nsys" and s["phase"]==phase)
                check(launches == int(detail.split()[0]), f"Missing launches for {case.name} {phase}")
                groups = ("gemm", "quantization", "hadamard")
                remainder = math.fsum(v for key, v in durations.items() if key not in groups)
                report.append(dict(mode=m, batch=b, prompt=p, phase=phase, gemm=durations["gemm"],
                                   quantization=durations["quantization"], hadamard=durations["hadamard"],
                                   other=remainder, total_ms=total, launches=launches,
                                   launches_per_step=launches/(127 if phase=="decode" else 1)))
    return report
