"""Profile one native benchmark mode/workload. Requires default-domain NVTX phase ranges.

phase_kernel_families.csv uses the sum of GPU kernel durations in each phase as
its denominator. Overlapping kernels add to this sum. The separate online-Hadamard
column attributes every kernel launched inside an online_hadamard NVTX range.
Each NCU capture samples one launch of the highest-total-time kernel in its family.
The driver must call cudaProfilerStart/Stop around a single measured repetition.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys


PHASES = ("prefill", "decode")
PATTERNS = {
    "hadamard": r"hadamard|fwht",
    "kv_cache": r"(append|init|copy|write).*([kp]aged|kv)|kv.*(append|init)",
    "attention": r"flash[_:]|batchdecode|decodewith|attention|fmha",
    "gemm": r"gemm|gemv|matmul|cutlass::kernel",
    "quantization": r"quantiz|quantis|dequant|sym_?quant|asym_?quant|quant_kernel",
}
FAMILIES = (*PATTERNS, "other")
METRICS = (
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__time_duration.sum",
)


def family(name):
    for label, pattern in PATTERNS.items():
        if re.search(pattern, name, re.IGNORECASE):
            return label
    return "other"


def write_csv(path, header, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    temp.replace(path)


def range_index(db):
    entries = defaultdict(list)
    rows = db.execute("""
        SELECT n.globalTid, COALESCE(n.text, s.value), n.start, n.end
        FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON n.textId = s.id
        WHERE n.end > n.start AND COALESCE(n.text, s.value) IN ('prefill','decode','online_hadamard')
        ORDER BY n.start
    """)
    for tid, label, start, end in rows:
        spans = entries[(tid, label)]
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return {k: ([a for a, _ in spans], [b for _, b in spans]) for k, spans in entries.items()}


def inside(index, tid, label, start, end):
    spans = index.get((tid, label))
    if not spans:
        return False
    starts, ends = spans
    pos = bisect_right(starts, start) - 1
    return pos >= 0 and end <= ends[pos]


def read_trace(path):
    """Map CPU launch scope to GPU activity by process and CUPTI correlation ID."""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    counts, durations = Counter(), Counter()
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        index = range_index(db)
        launches = {}
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if table not in tables:
                continue
            for cid, tid, start, end in db.execute(
                f"SELECT correlationId, globalTid, start, end FROM {table} WHERE correlationId IS NOT NULL"
            ):
                for phase in PHASES:
                    if inside(index, tid, phase, start, end):
                        key = (tid >> 24, cid)
                        online = inside(index, tid, "online_hadamard", start, end)
                        previous = launches.get(key, (phase, False))
                        if phase != previous[0]:
                            raise ValueError("Ambiguous CUPTI correlation across phases")
                        launches[key] = (phase, online or previous[1])
                        break
        strings = dict(db.execute("SELECT id, value FROM StringIds"))
        fields = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        mangled = "mangledName" if "mangledName" in fields else "NULL"
        rows = db.execute(f"""
            SELECT globalPid, correlationId, end-start, shortName, demangledName, {mangled}
            FROM CUPTI_ACTIVITY_KIND_KERNEL
        """)
        for pid, cid, duration, short_id, full_id, mangled_id in rows:
            phase, online = launches.get((pid >> 24, cid), ("unattributed", False))
            short = strings.get(short_id, "")
            full = strings.get(full_id) or short
            symbol = strings.get(mangled_id)
            # Use the short name first; long template arguments can mention other kernel families.
            category = family(short)
            if category == "other":
                category = family(full)
            key = (phase, category, full, "mangled" if symbol else "demangled", symbol or full, online)
            counts[key] += 1
            durations[key] += duration
    finally:
        db.close()
    online_ranges = Counter()
    for (tid, label), (starts, ends) in index.items():
        if label == "online_hadamard":
            for start, end in zip(starts, ends):
                for phase in PHASES:
                    if inside(index, tid, phase, start, end):
                        online_ranges[phase] += 1
                        break
    return counts, durations, online_ranges


def summarize(output, counts, durations, online_ranges):
    times, launches, had_times = Counter(), Counter(), Counter()
    samples = defaultdict(Counter)
    detailed = []
    for key, span in durations.items():
        phase, group, name, basis, symbol, online = key
        times[phase, group] += span
        launches[phase, group] += counts[key]
        had_times[phase, group] += span if online else 0
        samples[phase, group][basis, symbol, name] += span
        detailed.append((phase, group, name, online, counts[key], span / 1e6))
    write_csv(output / "phase_kernels.csv",
              ["phase", "kernel_family", "kernel", "inside_online_hadamard",
               "launches", "kernel_ms"], sorted(detailed))
    result = []
    phases = []
    for phase in (*PHASES, "unattributed"):
        total = sum(times[phase, g] for g in FAMILIES)
        online_total = sum(had_times[phase, g] for g in FAMILIES)
        phases.append((phase, sum(launches[phase, g] for g in FAMILIES), total / 1e6,
                       online_ranges[phase], online_total / 1e6 if online_ranges[phase] else "",
                       100 * online_total / total if online_ranges[phase] and total else ""))
        for group in FAMILIES:
            duration = times[phase, group]
            result.append((phase, group, launches[phase, group], duration / 1e6,
                           100 * duration / total if total else "",
                           had_times[phase, group] / 1e6 if online_ranges[phase] else "",
                           100 * had_times[phase, group] / total if total and online_ranges[phase] else ""))
    write_csv(output / "phase_summary.csv",
              ["phase", "launches", "summed_kernel_ms", "online_hadamard_ranges",
               "online_hadamard_kernel_ms", "online_hadamard_pct_phase_kernel_ms"], phases)
    write_csv(output / "phase_kernel_families.csv",
              ["phase", "kernel_family", "launches", "summed_kernel_ms", "pct_phase_kernel_ms",
               "online_hadamard_kernel_ms", "online_hadamard_pct_phase_kernel_ms"], result)
    return samples


def run_logged(command, path):
    with path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited {result.returncode}. See {path.name}.")


def capture_systems(output, driver):
    nsys = shutil.which("nsys")
    if not nsys:
        raise RuntimeError("nsys is unavailable on PATH")
    prefix = output / "timeline"
    run_logged([nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                "--force-overwrite=true", "-o", str(prefix), *driver], output / "nsys.log")
    database = prefix.with_suffix(".sqlite")
    run_logged([nsys, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(database),
                str(prefix.with_suffix(".nsys-rep"))], output / "nsys_export.log")
    return database


def read_metrics(path):
    with path.open(encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next((row for row in reader if row and row[0] == "ID"), [])
        missing = set(METRICS) - set(header)
        if missing:
            raise ValueError("NCU raw CSV lacks " + ", ".join(sorted(missing)))
        units = next(reader, [])
        data = next((r for r in reader if r and r[0].isdigit()), None)
        if not data:
            raise ValueError("NCU recorded no matching kernel")
        values = []
        for metric in METRICS:
            idx = header.index(metric)
            try:
                value = float(data[idx].replace(",", ""))
            except (IndexError, ValueError) as err:
                raise ValueError(f"NCU returned no numeric value for {metric}") from err
            values.append((metric, units[idx], value))
        return values


def capture_compute(ncu, output, driver, phase, group, kernel):
    basis, symbol, name = kernel
    prefix = output / f"ncu-{phase}-{group}"
    run_logged([ncu, "--profile-from-start", "off", "--nvtx", "--nvtx-include", phase + "/",
                "--kernel-name-base", basis, "--kernel-name", symbol, "--launch-count", "1",
                "--metrics", ",".join(METRICS), "--force-overwrite", "--export", str(prefix), *driver],
               prefix.with_suffix(".log"))
    report = prefix.with_suffix(".ncu-rep")
    if not report.is_file() or "No kernels were profiled" in prefix.with_suffix(".log").read_text():
        raise ValueError("NCU recorded no matching kernel")
    raw = prefix.with_suffix(".csv")
    run_logged([ncu, "--import", str(report), "--page", "raw", "--csv", "--print-units", "base"], raw)
    return [(phase, group, name, *entry) for entry in read_metrics(raw)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--skip-ncu", action="store_true", help="Analyze kernel time only.")
    parser.add_argument("--from-sqlite", type=Path, help="Analyze an existing Nsight Systems export.")
    parser.add_argument("driver", nargs=argparse.REMAINDER, help="-- python native_benchmark.py ... --profile")
    args = parser.parse_args(argv)
    driver = args.driver[1:] if args.driver[:1] == ["--"] else args.driver
    if not driver and not (args.from_sqlite and args.skip_ncu):
        parser.error("Supply a benchmark command after --")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    metrics_header = ["phase", "kernel_family", "kernel", "metric", "unit", "value"]
    write_csv(output / "ncu_metrics.csv", metrics_header, metrics)
    status = []
    failed = False

    def record(tool, phase, group, state, detail):
        nonlocal failed
        failed |= state == "failed"
        status.append((tool, phase, group, state, detail))
        write_csv(output / "profiling_status.csv", ["tool", "phase", "kernel_family", "status", "detail"], status)
        print(tool, phase, group, state, detail, flush=True)

    try:
        database = args.from_sqlite or capture_systems(output, driver)
        counts, durations, online_ranges = read_trace(database)
        samples = summarize(output, counts, durations, online_ranges)
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as err:
        record("nsys", "all", "all", "failed", str(err))
        return 2
    for phase in PHASES:
        n = sum(count for key, count in counts.items() if key[0] == phase)
        record("nsys", phase, "all", "ok" if n else "failed", f"{n} attributed CUDA kernel launches")
    skipped = sum(count for key, count in counts.items() if key[0] == "unattributed")
    if skipped:
        record("nsys", "unattributed", "all", "failed", f"{skipped} launches outside correlated phase ranges")
    if args.skip_ncu:
        record("ncu", "all", "all", "skipped", "--skip-ncu")
        return 2 if failed else 0
    ncu = shutil.which("ncu")
    if not ncu:
        record("ncu", "all", "all", "failed", "ncu is unavailable on PATH")
        return 2
    for phase in PHASES:
        for group in PATTERNS:
            candidates = samples[phase, group]
            if not candidates:
                record("ncu", phase, group, "absent", "No kernel of this named family in the Nsight Systems phase")
                continue
            kernel = candidates.most_common(1)[0][0]
            try:
                metrics.extend(capture_compute(ncu, output, driver, phase, group, kernel))
                record("ncu", phase, group, "ok", kernel[2])
            except (OSError, ValueError, RuntimeError) as err:
                record("ncu", phase, group, "failed", str(err))
            write_csv(output / "ncu_metrics.csv", metrics_header, metrics)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
