"""Run with the pinned GPU environment. All weights are derived from one local HF snapshot."""
import argparse
import csv
import functools
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from e2e.quantized_llama import modeling_llama as native


def prepare_checkpoint(args):
    from types import SimpleNamespace
    from e2e.checkpoint_utils import gptq_utils, rotation_utils as rot
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from quarot.nn import OnlineHadamard
    from quarot.functional import pack_i4, random_hadamard_matrix
    from accelerate import init_empty_weights

    dest = Path(args.packed)
    signature = dict(snapshot=Path(args.base).name, seed=args.seed, method="GPTQ",
                     nsamples=args.calibration, clipping=True, converter="hpc-v1",
                     driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     quarot=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    if (dest / "conversion.json").is_file():
        if json.loads((dest / "conversion.json").read_text())["settings"] != signature:
            raise ValueError("Packed checkpoint settings differ. Choose a new checkpoint directory.")
        shards = list(dest.glob("model*.safetensors"))
        index = dest / "model.safetensors.index.json"
        expected = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if expected == {p.name for p in shards} and all(p.stat().st_size for p in shards):
            print("Reusing completed conversion", dest)
            return
        raise RuntimeError(f"Conversion manifest exists but the checkpoint shards are incomplete in {dest}")
    start = time.perf_counter()
    # Keep source weights on the CPU, rotate one decoder layer on the GPU at a time.
    source = LlamaForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16,
                                              low_cpu_mem_usage=True, attn_implementation="eager")
    source.seqlen = 2048
    rot.fuse_layer_norms(source)
    source.model.norm.weight.data.fill_(1)  # Its learned scale has been folded into lm_head.
    for layer in source.model.layers:
        # GPTQ runs the source architecture. Its learned norm scales are already folded.
        layer.input_layernorm.weight.data.fill_(1)
        layer.post_attention_layernorm.weight.data.fill_(1)
    Q = random_hadamard_matrix(source.config.hidden_size, "cuda")
    source.model.embed_tokens.cuda()
    rot.rotate_embeddings(source, Q)
    source.lm_head.cuda()
    rot.rotate_head(source, Q)
    heads = source.config.num_attention_heads
    for layer in source.model.layers:
        layer.cuda()
        rot.rotate_attention_inputs(layer, Q)
        rot.rotate_attention_output(layer, Q)
        rot.rotate_mlp_input(layer, Q)
        rot.rotate_mlp_output(layer, Q)
        rot.rotate_ov_proj(layer, heads, source.config.hidden_size // heads)
        layer.cpu()
    del Q
    torch.cuda.empty_cache()
    # This dataset revision and sampling procedure also feed the quality stage.
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    data_path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        repo_type="dataset", revision="b08601e04326c79dfdd32d625aee71d232d685c3")
    corpus = "\n\n".join(pq.read_table(data_path, columns=["text"]).column("text").to_pylist())
    ids = tokenizer(corpus, return_tensors="pt").input_ids
    rng = random.Random(args.seed)
    calibration = []
    for _ in range(args.calibration):
        i = rng.randint(0, ids.shape[1] - source.seqlen - 1)
        calibration.append((ids[:, i:i+source.seqlen],))
    # GPTQ observes the online-rotated input to the packed down and output projections.
    mlp_had = OnlineHadamard(source.config.intermediate_size).cuda()
    head_had = OnlineHadamard(heads).cuda()
    dim = source.config.hidden_size // heads
    def transform_down(module, inputs):
        return (mlp_had(inputs[0]),)
    def transform_heads(module, inputs):
        x = inputs[0]
        z = x.reshape(*x.shape[:-1], heads, dim).transpose(-1, -2)
        return (head_had(z).transpose(-1, -2).reshape_as(x).contiguous(),)
    calibration_hooks = []
    for layer in source.model.layers:
        calibration_hooks.append(layer.mlp.down_proj.register_forward_pre_hook(transform_down))
        calibration_hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(transform_heads))
    opts = SimpleNamespace(w_bits=4, w_groupsize=-1, w_asym=False, w_clip=True,
                           percdamp=.01, act_order=False, nsamples=args.calibration)
    q = gptq_utils.gptq_fwrd(source, calibration, torch.device("cuda"), opts)
    for hook in calibration_hooks:
        hook.remove()
    original = source.state_dict()
    cfg = native.QuarotLlamaConfig.from_pretrained(args.base, attn_implementation="flash_attention_2")
    del source
    transformed = {}
    for name, tensor in original.items():
        if name.endswith(("post_attention_layernorm.weight", "input_layernorm.weight")):
            continue
        key = name.replace(".mlp.down_proj.", ".mlp.down_proj.2.").replace(
            ".self_attn.o_proj.", ".self_attn.o_proj.1.")
        layer_name = name.removesuffix(".weight")
        if layer_name in q:
            scale = q[layer_name].scale.detach().cpu()
            # Divide in FP32 because the scale and W may have different saved dtypes.
            integer = (tensor.float() / scale.float()).round().to(torch.int8)
            transformed[key] = pack_i4(integer)
            transformed[key.removesuffix(".weight") + ".weight_scales"] = scale.half()
        else:
            transformed[key] = tensor
    if len(q) != cfg.num_hidden_layers * 7:
        raise ValueError("Each decoder block must supply seven packed projections.")
    del original, q, calibration
    gc.collect()
    # Initialize actual transform buffers. Verify that only deterministic Hadamard tables
    # are absent from the source weights before saving the complete native checkpoint.
    torch.set_default_dtype(torch.float16)
    try:
        with init_empty_weights(include_buffers=False):
            packed = native.QuarotLlamaForCausalLM(cfg)
    finally:
        torch.set_default_dtype(torch.float32)
    incompatible = packed.load_state_dict(transformed, strict=False, assign=True)
    if incompatible.unexpected_keys or any("had_rem_dim" not in k for k in incompatible.missing_keys):
        raise ValueError(incompatible)
    if any(v.device.type == "meta" for v in packed.state_dict().values()):
        raise RuntimeError("Packed checkpoint contains unmaterialized tensors.")
    del transformed
    dest.mkdir(parents=True, exist_ok=True)
    packed.save_pretrained(dest)
    elapsed = time.perf_counter() - start
    stamp = dest / "conversion.json"
    stamp.with_suffix(".tmp").write_text(json.dumps({"settings": signature, "seconds": elapsed}, indent=2))
    stamp.with_suffix(".tmp").replace(stamp)
    print(f"Packed checkpoint ready in {elapsed / 60:.1f} minutes.")


def mark_hadamard_ranges():
    from quarot.nn import OnlineHadamard
    from quarot.transformers import kv_cache

    def marked(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            with torch.cuda.nvtx.range("online_hadamard"):
                return function(*args, **kwargs)
        return wrapped

    OnlineHadamard.forward = marked(OnlineHadamard.forward)
    kv_cache.matmul_had_cuda = marked(kv_cache.matmul_had_cuda)


def model_bytes(model):
    weights = list(model.parameters()) + [v for k, v in model.named_buffers()
                                          if k.endswith((".weight", ".weight_scales", ".bias"))]
    storages = {v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in weights}
    return sum(storages.values())


@torch.inference_mode()
def pass_once(model, prompt, nout, profile=False):
    batch, length = prompt.shape
    steps = nout - 1  # The prompt forward already produces generated token 1.
    capacity = length + nout  # Reserve the advertised prompt + output budget for both models.
    positions = torch.arange(capacity, device="cuda")[None, :]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if profile:
        torch.cuda.cudart().cudaProfilerStart()
    start = time.perf_counter()
    with torch.cuda.nvtx.range("prefill"):
        cache = model.build_cache(batch, capacity, capacity)
        # v4.38 otherwise recasts the custom cache through DynamicCache.from_legacy_cache.
        # Native attention always updates the explicitly supplied mutable cache.
        out = model(prompt, position_ids=positions[:, :length], past_key_values=cache, use_cache=False)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        del out
        torch.cuda.synchronize()
    middle = time.perf_counter()
    prefill_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.nvtx.range("decode"):
        for i in range(steps):
            out = model(token, position_ids=positions[:, length+i:length+i+1],
                        past_key_values=cache, use_cache=False)
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            del out
        torch.cuda.synchronize()
    finish = time.perf_counter()
    if profile:
        torch.cuda.cudart().cudaProfilerStop()
    if cache.length != length + steps:
        raise RuntimeError(f"Expected {length + steps} cached tokens, got {cache.length}")
    decode_peak = torch.cuda.max_memory_allocated()
    decode_ms = (finish - middle) * 1000 / steps
    return dict(cache_capacity_tokens=capacity, prefill_ms=(middle-start)*1000, decode_ms_per_token=decode_ms,
                decode_tokens_s=batch*1000/decode_ms, peak_allocated_bytes=max(prefill_peak, decode_peak),
                prefill_peak_bytes=prefill_peak, decode_peak_bytes=decode_peak,
                kv_payload_bytes=cache.pages.numel()*cache.pages.element_size(),
                kv_metadata_bytes=cache.scales.numel()*cache.scales.element_size())


def run_workload(args):
    cfg = LlamaConfig.from_pretrained(args.base)
    if cfg.num_attention_heads != cfg.num_key_value_heads or cfg.hidden_size // cfg.num_attention_heads != 128:
        raise ValueError("Native cache layout in this revision requires equal Q and KV head counts.")
    model_class = native.QuarotFP16LlamaForCausalLM if args.dtype == "fp16" else native.QuarotLlamaForCausalLM
    path = args.base if args.dtype == "fp16" else args.packed
    if args.dtype == "int4" and not (Path(path)/"conversion.json").exists():
        raise RuntimeError("Native checkpoint is incomplete. Rerun conversion first.")
    model, info = model_class.from_pretrained(path, config=cfg, torch_dtype=torch.float16,
             attn_implementation="flash_attention_2", low_cpu_mem_usage=True, output_loading_info=True)
    if any(info.get(k) for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]):
        raise ValueError(info)
    model = model.cuda().eval()
    if args.profile and args.dtype == "int4":
        mark_hadamard_ranges()
    if args.dtype == "int4":
        projection = model.model.layers[0].self_attn.q_proj
        assert projection.weight.dtype == torch.uint8 and projection.weight_scales.dtype == torch.float16
    weights = model_bytes(model)
    generator = torch.Generator().manual_seed(args.seed)
    prompt = torch.randint(100, 1000, (args.batch, args.length), generator=generator).cuda()
    for _ in range(args.warmup):
        pass_once(model, prompt, args.tokens)
    common = dict(model=args.model_id, snapshot=Path(args.base).name, gpu=torch.cuda.get_device_name(),
                  mode=args.dtype, batch=args.batch, prompt_tokens=args.length, generated=args.tokens,
                  decode_steps=args.tokens-1, weight_bytes=weights, seed=args.seed, calibration=args.calibration,
                  warmups=args.warmup, repeats=args.repeats)
    for i in range(args.repeats):
        metrics = pass_once(model, prompt, args.tokens, args.profile)
        if not args.profile:
            row = {**common, "rep": i + 1, **metrics}
            filename = Path(args.csv)
            append_header = not filename.exists()
            with filename.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                if append_header:
                    writer.writeheader()
                writer.writerow(row)
        print(args.dtype, args.batch, args.length, i+1, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "packed", "model-id", "csv"):
        p.add_argument("--"+k)
    p.add_argument("--dtype", choices=["fp16", "int4"])
    for k in ("batch", "length", "tokens", "warmup", "repeats", "seed", "calibration"):
        p.add_argument("--"+k, type=int)
    p.add_argument("--convert", action="store_true")
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.convert:
        with torch.inference_mode():
            prepare_checkpoint(a)
    else:
        try:
            run_workload(a)
        except torch.cuda.OutOfMemoryError:
            print("GPU out of memory for this exact workload.", flush=True)
            raise SystemExit(42)
