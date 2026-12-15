#!/usr/bin/env bash
#SBATCH --job-name=quarot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=85000M
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
# Run one named stage from the package root, in an interactive allocation or via sbatch.
set -euo pipefail
case "${1:-}" in
    setup|smoke|accuracy|ablations|timing|profile) stage=$1 ;;
    *) echo 'Usage: bash experiments/run.sh {setup|smoke|accuracy|ablations|timing|profile}' >&2; exit 2 ;;
esac
if [[ $# != 1 ]]; then echo 'Run one stage at a time.' >&2; exit 2; fi
# Slurm copies the submitted file to a spool directory. Use the submission folder there.
if [[ -f "$(dirname "$0")/native/run_study.py" ]]; then
    here=$(cd "$(dirname "$0")" && pwd)
else
    here="${SLURM_SUBMIT_DIR:-$PWD}/experiments"
fi
[[ -f "$here/native/run_study.py" ]] || { echo 'Submit from the project root.' >&2; exit 1; }
: "${QUAROT_WORK:?Set QUAROT_WORK to a separate, persistent directory}"
mkdir -p "$QUAROT_WORK"
export QUAROT_WORK="$(cd "$QUAROT_WORK" && pwd -P)"
cd "$QUAROT_WORK"
command -v flock >/dev/null || { echo 'Linux flock is required.' >&2; exit 1; }
exec 9>"$QUAROT_WORK/.stage.lock"
flock -n 9 || { echo "Another stage is using $QUAROT_WORK" >&2; exit 1; }
export QUAROT_REPO="$QUAROT_WORK/QuaRot"
export HF_HUB_CACHE="$QUAROT_WORK/hf-cache"
export QUAROT_SCRATCH="$QUAROT_WORK/scratch"
mkdir -p "$QUAROT_SCRATCH"
unset PYTHONHOME PYTHONPATH
if [[ "$stage" == setup ]]; then
    bash "$here/setup.sh"
    exit
fi
export CUDA_HOME="$QUAROT_WORK/env" PATH="$QUAROT_WORK/env/bin:$PATH"
export LD_LIBRARY_PATH="$QUAROT_WORK/env/lib:${LD_LIBRARY_PATH:-}"
py="$QUAROT_WORK/env/bin/python"
[[ -x "$py" && -f "$QUAROT_WORK/.ready" ]] || { echo 'Complete setup first.' >&2; exit 1; }
snapshot=01c7f73d771dfac7d292323805ebc428287df4f9
quality=("$py" -u "$here/quality/quality.py" --model 7b --preset study --output "$QUAROT_WORK/quality")
native=("$py" -u "$here/native/run_study.py" --model 7b --seed 0 --revision "$snapshot"
        --checkout "$QUAROT_REPO" --output "$QUAROT_WORK/results")
case "$stage" in
    smoke)
        "${native[@]}" --preset smoke --profiles none ;;
    accuracy)
        "${quality[@]}" --variants fp16 quarot_gptq_kv4
        # Flatten both score databases into an anonymous paired CSV for the CPU analysis.
        "$py" "$here/../analysis/export_piqa.py" "$QUAROT_WORK/quality/.checkpoints/7b/study" \
            --output "$QUAROT_WORK/quality/piqa_scores.csv" ;;
    ablations)
        "${quality[@]}" --skip-piqa --variants unrotated_kv16 rotated_kv16 rotated_qk_kv16 rtn_kv4 ;;
    timing)
        "${native[@]}" --preset study --profiles none ;;
    profile)
        command -v nsys >/dev/null || { echo 'Load Nsight Systems before profiling.' >&2; exit 1; }
        test -s results/7b/study/seed-0/paired.csv || { echo 'Run timing first.' >&2; exit 1; }
        "${native[@]}" --preset study --profiles nsys ;;
esac
