"""FP16 Llama evaluation with extended range for unrotated W4A4 outliers."""
from types import MethodType

import torch


def round_with_fp16_range_fallback(value):
    """Keep FP16 rounding everywhere it fits, retaining overflow values in FP32."""
    half = value.half()
    return torch.where(half.isinf(), value, half.float())


def unrotated_mlp_forward(self, x):
    gate = self.act_fn(self.gate_proj(x))
    up = self.up_proj(x)
    product = gate * up
    overflow = product.isinf().any(dim=-1)
    # The activation quantizer computes one scale per token. Zero placeholders
    # keep infinities out of it without changing the quantization of other rows.
    product = product.masked_fill(overflow.unsqueeze(-1), 0)
    output = self.down_proj(product)
    retry = overflow | output.isinf().any(dim=-1)
    if not retry.any():
        return output

    wide_product = gate[retry].float() * up[retry].float()
    # Preserve the original FP16 product on rows where only the projection
    # overflowed. Execute the same calibrated W4A4 wrapper in FP32.
    wide_product = torch.where(overflow[retry].unsqueeze(-1), wide_product, product[retry].float())
    wide_params = {name: p.float() for name, p in self.down_proj.named_parameters()}
    wide_output = torch.func.functional_call(self.down_proj, wide_params, (wide_product,))
    output = output.float()
    output[retry] = round_with_fp16_range_fallback(wide_output)
    return output


def unrotated_rms_norm(self, x):
    # Match Transformers 4.38's FP32 reduction and FP16 learned weight multiply,
    # including when a previous residual had to be stored in FP32.
    x = x.float()
    variance = x.square().mean(dim=-1, keepdim=True)
    return self.weight * (x * torch.rsqrt(variance + self.variance_epsilon)).to(self.weight.dtype)


def unrotated_decoder_forward(self, hidden_states, attention_mask=None, position_ids=None,
                              past_key_value=None, output_attentions=False, use_cache=False,
                              cache_position=None, **kwargs):
    # Keep the original eager attention and its FP16 Q/K/V projections.
    attn, weights, cache = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states), attention_mask=attention_mask,
        position_ids=position_ids, past_key_value=past_key_value, output_attentions=output_attentions,
        use_cache=use_cache, cache_position=cache_position, **kwargs)
    hidden_states = round_with_fp16_range_fallback(hidden_states.float() + attn.float())
    mlp = self.mlp(self.post_attention_layernorm(hidden_states))
    result = (round_with_fp16_range_fallback(hidden_states + mlp.float()),)
    if output_attentions:
        result += (weights,)
    if use_cache:
        result += (cache,)
    return result


def enable_wide_gated_product(model):
    for layer in model.model.layers:
        layer.mlp.forward = MethodType(unrotated_mlp_forward, layer.mlp)
        layer.forward = MethodType(unrotated_decoder_forward, layer)
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            norm.forward = MethodType(unrotated_rms_norm, norm)
    model.model.norm.forward = MethodType(unrotated_rms_norm, model.model.norm)
    model._quarot_wide_residuals = True
