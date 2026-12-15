"""Layer-at-a-time eager Llama scoring for Transformers 4.38 and the pinned PIQA harness."""
from contextlib import contextmanager
import os
import tempfile

import torch
import torch.nn.functional as F


@contextmanager
def resident(module, device):
    # .to can update tensor storage in place or replace registered tensors.
    # Restore both to preserve shared wrapper weights and their original file mapping.
    registrations = [(registry, key, value) for child in module.modules()
                     for registry in (child._parameters, child._buffers)
                     for key, value in registry.items()]
    storages = {id(value): (value, value.data) for _, _, value in registrations if value is not None}
    try:
        module.to(device)
        yield module
    finally:
        for value, data in storages.values():
            value.data = data
        for registry, key, value in registrations:
            registry[key] = value


@torch.inference_mode()
def stream_scores(model, inputs, consume, *, device, scratch):
    """Run each input unpadded, swapping one decoder block for all samples at once."""
    if not inputs:
        return []
    backbone = model.model
    embedding_dtype = backbone.embed_tokens.weight.dtype
    dtype = torch.float32 if getattr(model, "_quarot_wide_residuals", False) else embedding_dtype
    width = model.config.hidden_size
    lengths = [int(ids.numel()) for ids in inputs]
    longest = max(lengths)
    if longest > model.config.max_position_embeddings or min(lengths) < 1:
        raise ValueError("Inputs must fit the checkpoint's configured context window.")
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    with tempfile.NamedTemporaryFile(dir=scratch, prefix="quarot-hidden-") as f:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(f.fileno(), 0, offsets[-1] * width * torch.empty((), dtype=dtype).element_size())
        states = torch.from_file(f.name, shared=True, size=offsets[-1] * width, dtype=dtype).view(-1, width)
        def slots():
            for i, n in enumerate(lengths):
                yield i, n, states[offsets[i]:offsets[i + 1]]
        with resident(backbone.embed_tokens, device) as embedding:
            for i, _, slot in slots():
                slot.copy_(embedding(inputs[i].reshape(1, -1).to(device))[0])
        # Pinned eager Llama returns one full square, batch-one mask for all these lengths.
        first = states[:longest].unsqueeze(0).to(device=device, dtype=embedding_dtype)
        causal = backbone._update_causal_mask(None, first)
        del first
        positions = torch.arange(longest, device=device)
        for layer_index, layer in enumerate(backbone.layers):
            with resident(layer, device):
                for _, n, slot in slots():
                    pos = positions[:n]
                    out = layer(slot.unsqueeze(0).to(device), attention_mask=causal,
                                position_ids=pos.unsqueeze(0), cache_position=pos,
                                past_key_value=None, output_attentions=False, use_cache=False)[0]
                    slot.copy_(out[0])
                    del out
            print(f"Scored decoder layer {layer_index+1}/{len(backbone.layers)}", flush=True)
        with resident(backbone.norm, device), resident(model.lm_head, device):
            answers = []
            for i, _, slot in slots():
                logits = model.lm_head(backbone.norm(slot.unsqueeze(0).to(device))).float()
                answers.append(consume(i, logits))
                del logits
    return answers


def block_nll(inp, logits):
    pred = logits[:, :-1, :].float()
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)), inp.reshape(-1)[1:].to(pred.device),
                           reduction="sum").item()


def stream_choices(harness, requests, *, device, scratch):
    inputs, continuations = [], []
    for _, context, cont in requests:
        if not context or not 0 < len(cont) <= harness.max_length:
            raise ValueError("Invalid causal loglikelihood request.")
        ids = (context + cont)[-(harness.max_length + 1):][:-1]
        inputs.append(torch.tensor(ids, dtype=torch.long))
        continuations.append(cont)

    def consume(i, logits):
        ids = torch.tensor(continuations[i], dtype=torch.long, device=logits.device).unsqueeze(0)
        logprobs = F.log_softmax(logits[:, -ids.shape[1]:, :], dim=-1)
        greedy = torch.equal(logprobs.argmax(-1), ids)
        score = logprobs.gather(-1, ids.unsqueeze(-1)).squeeze(-1).sum().item()
        answer = (score, greedy)
        harness.cache_hook.add_partial("loglikelihood", requests[i][0], answer)
        return answer
    return stream_scores(harness.model, inputs, consume, device=device, scratch=scratch)
