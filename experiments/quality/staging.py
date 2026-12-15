"""Build pinned quality-only source overlays without changing the native checkout."""
import subprocess


def after(anchor, addition):
    return anchor, anchor + "\n" + addition


ROTATION = [
    after("import quant_utils", "from quarot_cpu_spill import spill_module, spill_weight"),
    after("        linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)",
          "        spill_weight(linear.weight)"),
    after("        W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)",
          "        spill_weight(W.weight)\n        del W_"),
    after("    rotate_embeddings(model, Q)",
          "    for embedding in model_utils.get_embeddings(model, model_type):\n"
          "        spill_weight(embedding.weight)"),
    after("    rotate_head(model, Q)",
          "    spill_weight(model_utils.get_lm_head(model, model_type=model_type).weight)"),
    after("        rotate_ov_proj(layers[idx], model_type, num_heads, head_dim)",
          "        spill_module(layers[idx])"),
]
GPTQ = [
    after("import quant_utils", "from quarot_cpu_spill import spill_module, calibration_buffer"),
    after("    model.model.norm = model.model.norm.cpu()",
          "    spill_module(layers[0])\n    spill_module(model.model.embed_tokens)"),
    after("        layers[i] = layer.cpu()\n        del layer\n        del gptq",
          "        spill_module(layers[i])"),
]
GPTQ += [
    ("    class Catcher(nn.Module):", "    class CapturedInputs(Exception):\n        pass\n\n    class Catcher(nn.Module):"),
    ("            raise ValueError\n    layers[0] = Catcher", "            raise CapturedInputs\n    layers[0] = Catcher"),
    ("        except ValueError:\n            pass", "        except CapturedInputs:\n            pass"),
    after("    layers[0] = layers[0].module", "    if cache['i'] != args.nsamples:\n        raise RuntimeError('Incomplete calibration activations')"),
    ("                outs[j] = layer(inps[j]", "                layer(inps[j]"),
    after("        layers[i] = layer.cpu()\n        torch.cuda.empty_cache()\n        del layer", "        spill_module(layers[i])"),
    ("inps = torch.zeros(", "inps = calibration_buffer("),
    ("outs = torch.zeros_like(inps)", "outs = calibration_buffer(inps.shape, dtype, dev)"),
    ("layer(inps[j].unsqueeze(0),", "layer(inps[j].to(dev).unsqueeze(0),"),
]
PATCHES = {
    "rotation_utils.py": ROTATION,
    "gptq_utils.py": GPTQ,
    "quant_utils.py": [("for attr in dir(module):", "for attr in tuple(module._modules):")],
}


def install(repo, overlay):
    """Load the three compatibility edits from the exact study commit."""
    from results import QUAROT_REV

    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != QUAROT_REV:
        raise ValueError(f"Expected QuaRot {QUAROT_REV}, found {commit}.")
    for name, edits in PATCHES.items():
        body = subprocess.check_output(["git", "-C", str(repo), "show", f"{QUAROT_REV}:fake_quant/{name}"], text=True)
        for old, new in edits:
            count = 2 if old.startswith("layer(inps") else 1
            if body.count(old) != count:
                raise ValueError(f"Patch anchor mismatch for {name}: {old}")
            body = body.replace(old, new)
        (overlay / name).write_text(body)
