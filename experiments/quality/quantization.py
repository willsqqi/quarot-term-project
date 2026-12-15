"""QuaRot weight, activation and post-RoPE cache settings used by the study."""
import random
import time
from types import SimpleNamespace

import torch
import gptq_utils
import hadamard_utils
import quant_utils
import rotation_utils

from metrics import wiki_ids


def calibration_positions(_layer, inputs, kwargs):
    # QuaRot replays decoder blocks directly. Transformers 4.38 eager attention
    # needs absolute positions to index its causal mask during these replays.
    if kwargs.get("cache_position") is None:
        kwargs["cache_position"] = kwargs["position_ids"].reshape(-1)
    return inputs, kwargs


def prepare_weights(model, tokenizer, method, rotated, samples, seed):
    if method == "fp16":
        return 0.0, 0.0
    cfg = SimpleNamespace(rotate_mode="hadamard", nsamples=samples,
                          w_bits=4, w_asym=False, w_clip=True, int8_down_proj=False,
                          percdamp=0.01, w_groupsize=-1, act_order=False)
    rotation_seconds = 0.0
    if rotated:
        torch.cuda.synchronize()
        start = time.perf_counter()
        rotation_utils.fuse_layer_norms(model)
        rotation_utils.rotate_model(model, cfg)
        torch.cuda.synchronize()
        rotation_seconds = time.perf_counter() - start
    quant_utils.add_actquant(model)
    layers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
    for name, layer in layers.items():
        if rotated and "down_proj" in name:
            layer.had_K, layer.K = hadamard_utils.get_hadK(model.config.intermediate_size)
            layer.online_full_had = True
        if rotated and "o_proj" in name:
            layer.had_K, layer.K = hadamard_utils.get_hadK(model.config.num_attention_heads)
            layer.online_partial_had = True
            layer.had_dim = model.config.hidden_size // model.config.num_attention_heads
    if method == "gptq":
        train = wiki_ids("train", tokenizer)
        rng = random.Random(seed)
        calibration = []
        for _ in range(cfg.nsamples):
            i = rng.randint(0, train.size(1) - model.seqlen - 1)
            calibration.append((train[:, i:i + model.seqlen],))
    torch.cuda.synchronize()
    start = time.perf_counter()
    if method == "gptq":
        hooks = [layer.register_forward_pre_hook(calibration_positions, with_kwargs=True)
                 for layer in model.model.layers]
        try:
            gptq_utils.gptq_fwrd(model, calibration, torch.device("cuda:0"), cfg)
        finally:
            for hook in hooks:
                hook.remove()
    elif method == "rtn":
        gptq_utils.rtn_fwrd(model, torch.device("cuda:0"), cfg)
    else:
        raise ValueError(method)
    torch.cuda.synchronize()
    weight_seconds = time.perf_counter() - start
    for name, layer in layers.items():
        layer.quantizer.configure(bits=16 if "lm_head" in name else 4, sym=True,
                                  groupsize=-1, clip_ratio=0.9)
    if not rotated:
        from unrotated_mlp import enable_wide_gated_product
        enable_wide_gated_product(model)
    torch.cuda.empty_cache()
    return rotation_seconds, weight_seconds


def set_cache_precision(model, with_qk, bits):
    for block in model.model.layers:
        block.self_attn.v_proj.out_quantizer.configure(bits=bits, groupsize=128, sym=False, clip_ratio=0.95)
        attn = block.self_attn
        wrapper = getattr(attn, "apply_rotary_pos_emb_qk_rotation_wrapper", None)
        if not with_qk:
            if wrapper is not None:
                attn.forward = attn._quarot_plain_forward
            continue
        if wrapper is None:
            attn._quarot_plain_forward = attn.forward
            rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
                attn, "apply_rotary_pos_emb", config=model.config,
                k_bits=bits, k_groupsize=128, k_sym=False, k_clip_ratio=0.95)
            attn._quarot_qk_forward = attn.forward
        else:
            attn.forward = attn._quarot_qk_forward
            # At 16 bits QuaRot's ActQuantizer.forward returns x unchanged.
            # Both cache controls still execute the identical post-RoPE Q/K transform.
            wrapper.k_bits = bits
            wrapper.k_quantizer.configure(bits=bits, groupsize=-1, sym=False, clip_ratio=0.95)
