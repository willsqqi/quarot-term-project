"""Capture the same first WikiText-2 block in three FP16 Llama 2 7B states."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, LlamaForCausalLM, set_seed

LAYERS = (0, 10, 15, 31)
STUDY = Path("results/7b/study/seed-0")
QUALITY = Path("quality/.checkpoints/7b/study/quarot_gptq_kv4.json")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Study results root")
    parser.add_argument("--checkout", type=Path, required=True, help="Pinned upstream QuaRot")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    settings = json.loads((args.root/STUDY/"settings.json").read_text())
    qcfg = json.loads((args.root/QUALITY).read_text())
    out = args.out or args.root/STUDY/"activations"
    rev = subprocess.check_output(["git", "-C", args.checkout, "rev-parse", "HEAD"], text=True).strip()
    assert rev == settings["upstream"] == qcfg["quarot_commit"]
    assert settings["seed"] == qcfg["seed"] == 0
    assert settings["model"] == qcfg["model"] and settings["snapshot"] == qcfg["revision"]
    assert torch.cuda.get_device_name(0) == settings["gpu"]
    assert torch.cuda.get_device_properties(0).total_memory > 39 * 10**9
    assert qcfg["sequence_length"] == 2048
    # Preserve the exact settings from the notebook's "Set activation precision" cell.
    quant = dict(bits=4, sym=True, groupsize=-1, clip_ratio=qcfg["activation_clip"])
    sys.path[:0] = [str(args.checkout.resolve()/"fake_quant"), str(args.checkout.resolve())]
    import hadamard_utils
    import quant_utils
    import rotation_utils

    opts = dict(revision=settings["snapshot"])
    tok = AutoTokenizer.from_pretrained(settings["model"], use_fast=False, **opts)
    file = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                           repo_type="dataset", revision=qcfg["wiki_revision"], token=False)
    rows = pq.read_table(file, columns=["text"])["text"].to_pylist()
    ids = tok("\n\n".join(rows), return_tensors="pt", verbose=False).input_ids[:, :2048].contiguous()
    assert ids.shape == (1, 2048)
    model = LlamaForCausalLM.from_pretrained(settings["model"], torch_dtype=torch.float16,
                low_cpu_mem_usage=True, use_safetensors=True, attn_implementation="eager", **opts).eval()
    arrays = {"input_ids": ids[0].numpy()}
    summary = dict(checkout=rev, model=settings["model"], snapshot=settings["snapshot"],
                   wiki_revision=qcfg["wiki_revision"], quantizer=quant, seed=settings["seed"],
                   gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                   job=os.getenv("SLURM_JOB_ID"), input_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                   token_selection="First token attaining the largest absolute MLP input in A, separately per layer",
                   loss={}, layers={str(i): {} for i in LAYERS})
    picks = {}
    norm_by_state = {}
    ids = ids.cuda()

    def capture(state):
        norm_by_state[state] = {}
        def hook(i):
            def record(module, inputs):
                # Diagnostic quantization on detached activations. Return None to leave the forward intact.
                x = inputs[0].detach()[0]
                assert x.dtype == torch.float16 and x.shape == (2048, 4096) and x.isfinite().all()
                if state == "A":
                    picks[i] = int(x.abs().amax(dim=1).argmax())
                j = picks[i]
                v = x[j].cpu().numpy().copy()
                xf = x.float()
                norm = xf.norm(dim=1)
                assert (norm > 0).all()
                norm_by_state[state][i] = norm.cpu().numpy()
                quantizer = quant_utils.ActQuantizer()
                quantizer.configure(**quant)
                quantizer.find_params(x)
                err = ((quantizer(x).float() - xf).norm(dim=1) / norm).cpu().numpy()
                step = float(quantizer.scale[j, 0])
                lo, hi = quant_utils.get_minq_maxq(quant["bits"], quant["sym"])
                levels = (torch.arange(int(lo), int(hi)+1, device=x.device)*step).to(x.dtype).float().cpu().numpy()
                peaks = xf.abs().amax(dim=0).cpu().numpy()
                k = f"L{i}_{state}_"
                arrays.update({k+"channel_max": peaks, k+"relative_error": err, k+"vector": v,
                               k+"levels": levels, k+"step": np.array(step)})
                med = float(np.median(peaks))
                summary["layers"][str(i)][state] = dict(max_abs=float(peaks.max()), median_channel_max=med,
                    max_to_median=float(peaks.max()/med), channels_at_least_10x_median=int(np.sum(peaks >= 10*med)),
                    top5_channels=np.argsort(-peaks, kind="stable")[:5].tolist(),
                    median_relative_error=float(np.median(err)), p95_relative_error=float(np.percentile(err, 95)),
                    token_index=j, token_id=int(ids[0,j]), step=step)
            return record
        model.cuda()
        hs = [model.model.layers[i].mlp.register_forward_pre_hook(hook(i)) for i in LAYERS]
        try:
            logits = model(ids, use_cache=False).logits
            summary["loss"][state] = float(torch.nn.functional.cross_entropy(logits[0,:-1].float(), ids[0,1:]))
            del logits
        finally:
            for h in hs:
                h.remove()
            model.cpu()
            torch.cuda.empty_cache()
        print("Completed", state, "mean token NLL", summary["loss"][state], flush=True)

    capture("A")
    rotation_utils.fuse_layer_norms(model)
    capture("B")
    set_seed(settings["seed"])
    rotation_utils.rotate_model(model, SimpleNamespace(rotate_mode="hadamard"))
    # Compensate the two internal weight Hadamards exactly like fake_quant/main.py.
    # These wrappers default to 16 bits and bypass quantization.
    heads = model.config.num_attention_heads
    for block in model.model.layers:
        down = block.mlp.down_proj = quant_utils.ActQuantWrapper(block.mlp.down_proj)
        down.had_K, down.K = hadamard_utils.get_hadK(model.config.intermediate_size)
        down.online_full_had = True
        outp = block.self_attn.o_proj = quant_utils.ActQuantWrapper(block.self_attn.o_proj)
        outp.had_K, outp.K = hadamard_utils.get_hadK(heads)
        outp.had_dim = model.config.hidden_size // heads
        outp.online_partial_had = True
    capture("C")
    norm_diff = {}
    for i in LAYERS:
        b, c = norm_by_state["B"][i], norm_by_state["C"][i]
        norm_diff[str(i)] = float(np.max(np.abs(c-b)/b))
    loss_diff = abs(summary["loss"]["C"] - summary["loss"]["A"])
    a = summary["layers"]["10"]["A"]
    # Operational definition for the slide layer. All layer metrics are retained.
    few = 0 < a["channels_at_least_10x_median"] <= 41
    passed = loss_diff <= 1e-2 and max(norm_diff.values()) <= 5e-3 and few
    summary["checks"] = dict(loss_abs_diff=loss_diff, loss_tolerance=0.01,
        max_relative_norm_diff_BC=norm_diff, norm_tolerance=0.005, layer10_sparse_outliers=bool(few),
        outlier_rule="Layer 10: 1 to 41 of 4096 channel peaks at least 10 times the median channel peak",
        passed=bool(passed))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"mlp_inputs_rotation.npz", **arrays)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary["checks"], indent=2))
    if not passed:
        raise SystemExit("Sanity check failed. Keep the diagnostics and withhold Figure 5.")


if __name__ == "__main__":
    main()
