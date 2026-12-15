"""WikiText-2 perplexity and zero-shot PIQA under the pinned evaluation harness."""
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
from types import MethodType

import lm_eval
import pyarrow.parquet as pq
import requests
import torch
import yaml
from huggingface_hub import hf_hub_download
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

from results import PIQA_SHA256, WIKI_REV
from streaming import block_nll, stream_choices, stream_scores


def wiki_ids(split, tokenizer):
    filename = f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    path = hf_hub_download("Salesforce/wikitext", filename, repo_type="dataset", revision=WIKI_REV)
    text = "\n\n".join(pq.read_table(path, columns=["text"]).column("text").to_pylist())
    return tokenizer(text, return_tensors="pt").input_ids


def get_bytes(url):
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    return response.content


def piqa_validation(folder):
    path = folder / "piqa-validation.jsonl"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == PIQA_SHA256:
        return path
    # Read the author's two line-aligned files, using the original AI2 archive as a fallback.
    url = "https://yonatanbisk.com/piqa/data/"
    try:
        inputs = get_bytes(url + "valid.jsonl")
        labels = get_bytes(url + "valid-labels.lst")
    except requests.RequestException:
        archive = "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip"
        with zipfile.ZipFile(io.BytesIO(get_bytes(archive))) as bundle:
            inputs = bundle.read("physicaliqa-train-dev/dev.jsonl")
            labels = bundle.read("physicaliqa-train-dev/dev-labels.lst")
    rows, answers = inputs.splitlines(), labels.splitlines()
    if len(rows) != 1838 or len(rows) != len(answers):
        raise ValueError("Unexpected PIQA validation size or mismatched answer file.")
    examples = []
    for raw, answer in zip(rows, answers):
        if int(answer) not in (0, 1):
            raise ValueError("PIQA validation labels must be 0 or 1.")
        row = json.loads(raw)
        examples.append({k: row[k] for k in ("goal", "sol1", "sol2")} | {"label": int(answer)})
    data = "\n".join(json.dumps(row, sort_keys=True) for row in examples).encode("utf-8")
    if hashlib.sha256(data).hexdigest() != PIQA_SHA256:
        raise ValueError("PIQA data differs from the study's pinned validation examples.")
    path.write_bytes(data)
    return path


@torch.inference_mode()
def perplexity(model, token_ids, block_limit, streamed, scratch, device="cuda:0"):
    length = model.seqlen
    blocks = token_ids.numel() // length
    if block_limit is not None:
        blocks = min(blocks, block_limit)
    if not blocks:
        raise ValueError("WikiText input contains no complete windows.")
    inputs = list(token_ids.reshape(-1)[:blocks*length].reshape(blocks, length).unbind())

    def window_nll(i, ids, logits):
        loss = block_nll(ids, logits)
        if not math.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite WikiText-2 loss in window {i} "
                f"(tokens {i * length}–{(i + 1) * length - 1}): {loss}"
            )
        return loss

    if streamed:
        losses = stream_scores(model, inputs, lambda i, logits: window_nll(i, inputs[i], logits),
                               device=device, scratch=scratch)
    else:
        losses = []
        for i, ids in enumerate(inputs):
            inp = ids.unsqueeze(0).to(device)
            logits = model(inp, use_cache=False).logits
            losses.append(window_nll(i, inp, logits))
            del logits
    targets = blocks * (length - 1)
    return math.exp(sum(losses) / targets), targets


def piqa_scores(model, tokenizer, data_file, example_limit, streamed, scratch, cache):
    task_file = Path(lm_eval.__file__).parent / "tasks" / "piqa" / "piqa.yaml"
    spec = yaml.safe_load(task_file.read_text())
    spec.update(dataset_path="json", dataset_name=None, training_split=None,
                dataset_kwargs={"data_files": {"validation": str(data_file)}})
    harness_model = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    if streamed:
        def score_requests(harness, requests, disable_tqdm=False, override_bs=None):
            return stream_choices(harness, requests, device="cuda:0", scratch=scratch)
        harness_model._loglikelihood_tokens = MethodType(score_requests, harness_model)
    output = simple_evaluate(model=harness_model, tasks=[spec], num_fewshot=0, batch_size=1,
                             limit=example_limit, log_samples=False, bootstrap_iters=0,
                             use_cache=str(cache))
    # Older harness releases name dictionary-configured tasks after the data source.
    metrics, = output["results"].values()
    return float(metrics["acc,none"]), float(metrics["acc_norm,none"])
