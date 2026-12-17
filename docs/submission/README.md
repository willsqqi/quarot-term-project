# QuaRot on Llama 2 7B

## Reproduce Tables 3–5 and Figures 3–5

From the repository root or extracted ZIP, run with Python 3.10 or newer. This uses saved A100 measurements and requires no GPU or extra packages.

```bash
python3 analysis/reproduce.py
```

The script writes CSV and LaTeX files to `build/`. [View the results PDF](QuaRot-Report-Results.pdf) or rebuild it with TeX Live and PGFPlots.

```bash
(cd build && pdflatex -halt-on-error report.tex)
```

## Full Report Link (Overleaf)
https://www.overleaf.com/project/6b207d76c6c017bcab993dcd

## Optional GPU rerun

For fresh measurements, use Linux x86-64, an A100 (40 GB), a CUDA 12.1-compatible driver and Nsight Systems (`nsys`). Allow about 85 GB RAM and 100 GB disk space.

In Bash, choose an empty work directory and enter a Hugging Face read token with [Llama 2 7B access](https://huggingface.co/meta-llama/Llama-2-7b-hf).

```bash
export QUAROT_WORK="/scratch/$USER/quarot-run"
read -rsp 'Hugging Face token> ' HF_TOKEN
echo
export HF_TOKEN
```

Run these commands in order. The final command writes the new analysis to `build-new/`.

```bash
bash experiments/run.sh setup
bash experiments/run.sh accuracy
bash experiments/run.sh ablations
bash experiments/run.sh timing
bash experiments/run.sh profile
"$QUAROT_WORK/env/bin/python" analysis/reproduce.py --run "$QUAROT_WORK"
```
