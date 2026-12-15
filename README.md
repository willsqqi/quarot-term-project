# QuaRot on Llama 2 7B

NYU Cloud and Machine Learning · Fall 2026

We compared FP16 and 4-bit [QuaRot](https://arxiv.org/abs/2404.00456) on WikiText-2 and PIQA, then measured inference latency and GPU memory.

[Tables 3–5 and Figures 3–5](docs/submission/QuaRot-Report-Results.pdf) · [Study notebook](QuaRot_7B_Study.ipynb)

## Reproduce the analysis

Run from the repository root with Python 3.10 or newer. No GPU or extra packages are required.

```bash
python3 analysis/reproduce.py
```

The script reads [quality scores](quality/) and [A100 measurements](results/7b/study/seed-0/) and writes CSVs and LaTeX to `build/`.

## Experimental setup

We ran Llama 2 7B on one A100 (40 GB) with seed 0. We used simulated quantization for quality tests and a packed INT4 model for timing. We timed 20 requests for each combination of batch size (1 or 4) and prompt length (128, 512 or 2,048 tokens).

## Rerun the experiments

[GPU rerun guide](docs/submission/README.md#optional-gpu-rerun) · [Experiment scripts](experiments/)
