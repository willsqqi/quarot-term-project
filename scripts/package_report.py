"""Build the stand-alone reproduction ZIP from the repository's saved study.

By default, use the reference rendering in docs/submission. Pass a freshly
compiled build/report.pdf as the positional argument to replace it.
"""
import argparse
import hashlib
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/7b/study/seed-0"
QUALITY = ROOT / "quality/.checkpoints/7b/study"
DOCS = ROOT / "docs/submission"
NAME = "quarot-reproduction"
# Preserve the original distribution timestamp so rebuilds ignore local file dates.
ZIP_TIMESTAMP = (2026, 12, 15, 15, 13, 18)

# Only ship the scripts used by the study, even if a checkout has local experiments.
SOURCES = {
    "experiments": ("run.sh", "setup.sh"),
    "experiments/native": ("native_benchmark.py", "profile_native.py", "run_study.py"),
    "experiments/quality": (
        "metrics.py", "quality.py", "quantization.py", "quarot_cpu_spill.py",
        "results.py", "staging.py", "streaming.py", "test_quality.py", "unrotated_mlp.py",
    ),
    "analysis": ("export_piqa.py", "measurements.py", "reproduce.py"),
    "analysis/tex": (
        *(f"figure{i}.tex.in" for i in range(3, 6)),
        "report.tex.in",
        *(f"table{i}.tex.in" for i in range(3, 6)),
    ),
}


def distribution(pdf):
    yield "README.md", DOCS / "README.md"
    yield "QuaRot-Report-Results.pdf", pdf
    for directory, files in SOURCES.items():
        for filename in files:
            relative = f"{directory}/{filename}"
            yield relative, ROOT / relative
    for variant in ("fp16", "quarot_gptq_kv4", "unrotated_kv16", "rotated_kv16",
                    "rotated_qk_kv16", "rtn_kv4"):
        yield f"data/quality/{variant}.json", QUALITY / f"{variant}.json"
    yield "data/quality/piqa_scores.csv", ROOT / "quality/piqa_scores.csv"
    for filename in ("settings.json", "packages.txt"):
        yield f"data/timing/{filename}", STUDY / filename
    for mode in ("fp16", "int4"):
        for batch in (1, 4):
            for prompt in (128, 512, 2048):
                case = f"{mode}-b{batch}-p{prompt}"
                yield f"data/timing/{case}.csv", STUDY / f"{case}.csv"
                if (batch, prompt) in {(1, 128), (4, 2048)}:
                    for filename in ("phase_kernels.csv", "profiling_status.csv"):
                        relative = f"profiles/{case}/{filename}"
                        yield f"data/{relative}", STUDY / relative


def export_bytes(path):
    content = path.read_bytes()
    if not content:
        raise ValueError(f"Empty file {path}")
    if path.name == "profiling_status.csv":
        # Nsight recorded local scratch paths in diagnostic text. Keep the source intact.
        content = re.sub(rb"/scratch/[^/]+/quarot-7b/", b"$QUAROT_WORK/", content)
        content = content.replace(b"\r\n", b"\n")
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?", default=DOCS / "QuaRot-Report-Results.pdf")
    parser.add_argument("--out", type=Path, default=ROOT / "build/QuaRot-Reproduction.zip")
    args = parser.parse_args()
    files = {name: export_bytes(path) for name, path in distribution(args.pdf)}
    checksums = [
        f"{hashlib.sha256(content).hexdigest()}  {name}\n"
        for name, content in files.items() if name.startswith("data/")
    ]
    files["data/SHA256SUMS"] = "".join(sorted(checksums)).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.out, "w") as bundle:
        for name, content in files.items():
            info = ZipInfo(f"{NAME}/{name}", date_time=ZIP_TIMESTAMP)
            bundle.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(f"Wrote {args.out} with {len(checksums)} data files.")


if __name__ == "__main__":
    main()
