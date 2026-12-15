"""Generate Tables 3–5 and Figures 3–5 from saved measurements or a new run."""
import argparse
import csv
import math
import re
from pathlib import Path

import measurements as metrics

ROOT = metrics.ROOT
TEMPLATES = ROOT / "analysis/tex"


def csv_file(out, name, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tex(out, name, **values):
    src = (TEMPLATES / (name + ".tex.in")).read_text(encoding="utf-8")
    if "rows" in values:
        values["rows"] = "\n".join("    " + " & ".join(map(str, row)) + r" \\" for row in values["rows"])
    result = re.sub(r"@@(\w+)@@", lambda m: str(values[m[1]]), src)
    (out / (name + ".tex")).write_text(result, encoding="utf-8")


def coords(xs):
    return "".join(f"({j},{v:.8f})" for j, v in enumerate(xs))


def accuracy(out, quality, piqa):
    records = metrics.quality(quality, metrics.MAIN)
    raw, norm, stats = metrics.score_pairs(piqa, records)
    csv_file(out, "mcnemar", [stats])
    rows = [dict(variant=m, wikitext2_ppl=r["wikitext2_ppl"], targets=r["ppl_targets"],
                 raw_correct=raw[m], normalized_correct=norm[m], questions=stats["questions"],
                 normalized_pct=100*norm[m]/stats["questions"]) for m,r in records.items()]
    csv_file(out, "table3", rows)
    # The comparison column comes from QuaRot Table 9. It is external to the experiment.
    tex(out, "table3", rows=[
        (r"WikiText-2 perplexity $\downarrow$", *[f"{r['wikitext2_ppl']:.2f}" for r in rows], "6.10"),
        (r"PIQA accuracy (\%) $\uparrow$", *[f"{r['normalized_pct']:.2f}" for r in rows], "76.77")])
    print("Table 3     FP16 / QuaRot PPL", " / ".join(f"{r['wikitext2_ppl']:.3f}" for r in rows))
    print("            Normalized PIQA", " / ".join(f"{r['normalized_pct']:.2f}%" for r in rows),
          f"  McNemar p = {stats['exact_mcnemar_two_sided_p']:.8f}")
    return stats


def ablations(out, folder):
    records = metrics.quality(folder, metrics.VARIANTS)
    columns = ("variant", "method", "rotation", "qk_rotation", "cache_bits", "calibration_sequences",
               "wikitext2_ppl", "weight_quant_seconds")
    csv_file(out, "table4", [{k:r[k] for k in columns} for r in records.values()])
    yn = {True:"On", False:"Off"}
    tex(out, "table4", rows=[(r["method"].upper(), yn[r["rotation"]], yn[r["qk_rotation"]],
                             r["cache_bits"], f"{r['wikitext2_ppl']:,.3f}") for r in records.values()])
    print("Table 4     PPL in report order", " / ".join(f"{r['wikitext2_ppl']:.3f}" for r in records.values()))


def timing(out, folder, stat):
    cfg = metrics.settings(folder)
    all_rows, selected, pairs = metrics.benchmarks(folder, cfg, stat)
    csv_file(out, "timing_statistics", all_rows)
    csv_file(out, "figure3", pairs)
    def values(key):
        return [row[key] for row in pairs]
    max_speed = max(1.3, math.ceil(11 * max(values("prefill_ratio") + values("decode_ratio"))) / 10)
    tex(out, "figure3", max_speed=max_speed, prefill=coords(values("prefill_ratio")), decode=coords(values("decode_ratio")),
        fp16_mem=coords(values("fp16_decode_gb")), int4_mem=coords(values("int4_decode_gb")), stat=stat)
    points = metrics.roofline(selected)
    csv_file(out, "roofline_all", points)
    subset = [r for r in points if r["prompt"] == 2048]
    csv_file(out, "figure5", subset)
    tex(out, "figure5", **{f"{r['phase'][0]}{r['batch']}{r['mode'][0]}":
                          f"({r['ops_per_byte']:.8f},{r['useful_tops']:.8f})" for r in subset})

    def span(k):
        return f"{min(values(k)):.2f}--{max(values(k)):.2f}"
    prefill = " / ".join(f"{r['prefill_ratio']:.2f}" for r in pairs if r["prompt"] == 2048)
    # Published reference values stay separate from the A100 measurements.
    comparison = [("Scope", "One block, RTX 3090", "Whole model, A100" if "A100" in cfg["gpu"] else "Whole model"),
                  ("Prefill speedup", "1.97 / 2.06", prefill),
                  ("Decode memory ratio", "3.60--3.75", span("decode_memory_ratio")),
                  ("Decode speedup", "Slower up to batch 8", span("decode_ratio"))]
    csv_file(out, "table5", [dict(metric=m, quarot_paper=p, our_study=s) for m,p,s in comparison])
    tex(out, "table5", rows=comparison)
    print(f"Figure 3    {stat}, FP16 time / INT4 time. Last two columns are decode peaks in GB.")
    print("            Batch   Prompt    Prefill    Decode      FP16     INT4")
    for r in pairs:
        print(f"            {r['batch']:>5}   {r['prompt']:>6}   {r['prefill_ratio']:>8.4f}"
              f"  {r['decode_ratio']:>8.4f}    {r['fp16_decode_gb']:>6.2f}   {r['int4_decode_gb']:>6.2f}")
    print(f"Figure 5    {len(subset)} estimated roofline points for 2,048-token prompts.")
    print(f"Table 5     Decode peak ratio {span('decode_memory_ratio')}x. "
          f"Overall peak savings {min(values('peak_saved_pct')):.1f}--{max(values('peak_saved_pct')):.1f}%.")
    return cfg


def profiling(out, folder):
    phases = metrics.profiles(folder)
    csv_file(out, "profile_phases", phases)
    large = [r for r in phases if r["phase"] == "prefill" and r["batch"] == 4]
    csv_file(out, "figure4", large)
    bars = {k:"".join(f"({r[k]:.6f},{r['mode'].upper()})" for r in large)
            for k in ("gemm","quantization","hadamard","other")}
    for prefix, row in zip(("fp","int"), large):
        bars[prefix+"_total"] = round(row["total_ms"])
        bars[prefix+"_x"] = round(row["total_ms"])+4
    tex(out, "figure4", limit=max(900, bars["fp_x"]+125, bars["int_x"]+125), **bars)
    print("Figure 4    Total prefill kernel ms, FP16 / INT4",
          " / ".join(f"{r['total_ms']:.2f}" for r in large))
    for b, p in metrics.PROFILE_GRID:
        f, q = [r["launches_per_step"] for r in phases if r["phase"]=="decode" and r["batch"]==b]
        print(f"            {b} x {p}, launches per decode step {f:.1f} / {q:.1f}, difference {q-f:+.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="A fresh QUAROT_WORK directory. No fallback to saved inputs.")
    parser.add_argument("--out", type=Path, help="Output directory, default build or build-new")
    parser.add_argument("--stat", choices=("median", "mean"), default="median")
    parser.add_argument("--part", choices=("all","accuracy","ablations","timing","profile"), default="all")
    args = parser.parse_args()
    # A source checkout stores the same measurements in the original experiment layout.
    source = args.run
    if source is None and not (ROOT / "data").exists() and (ROOT / "quality/.checkpoints").is_dir():
        source = ROOT
    if source is not None:
        quality = source / "quality/.checkpoints/7b/study"
        piqa = source / "quality/piqa_scores.csv"
        timing_dir = source / "results/7b/study/seed-0"
        profiles = timing_dir / "profiles"
    else:
        data = ROOT / "data"
        quality, timing_dir, profiles = (data / name for name in ["quality","timing","profiles"])
        piqa = quality / "piqa_scores.csv"
    out = args.out or Path("build-new" if args.run else "build")
    if args.part != "all":
        out = out / args.part
    out.mkdir(parents=True, exist_ok=True)
    print("Inputs     ", (source or ROOT / "data").resolve())
    if args.part in ("all", "accuracy"):
        stats = accuracy(out, quality, piqa)
    if args.part in ("all", "ablations"):
        ablations(out, quality)
    if args.part in ("all", "timing"):
        cfg = timing(out, timing_dir, args.stat)
    if args.part in ("all", "profile"):
        profiling(out, profiles)
    if args.part == "all":
        record = metrics.load(quality / "fp16.json")
        metrics.check(record["gpu"] == cfg["gpu"], "Quality and timing used different GPU models")
        tex(out, "report", stat=args.stat, fp=stats["fp16_only"], qr=stats["quarot_only"],
            gap=f"{stats['gap_percentage_points']:.2f}", p=f"{stats['exact_mcnemar_two_sided_p']:.8f}")
    print("Outputs    ", out.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ZeroDivisionError) as e:
        raise SystemExit(f"Could not reproduce the requested part: {e}") from e
