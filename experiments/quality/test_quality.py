"""CPU checks for resumable results and the layer-wise scorer. No model download is needed."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from results import completed, read_json, signature, update_csv, write_json


class QualityTests(unittest.TestCase):
    def test_merge_and_resume(self):
        with tempfile.TemporaryDirectory() as name:
            output = Path(name)
            for preset, variant in (("smoke", "fp16"), ("study", "fp16"), ("study", "quarot_gptq_kv4")):
                folder = output / ".checkpoints" / "7b" / preset
                folder.mkdir(parents=True, exist_ok=True)
                expected = signature(preset, variant)
                row = dict(expected, run_id="fixture", gpu="fixture", torch_version="fixture",
                           wikitext2_ppl=6.0, piqa_acc=0.75, piqa_acc_norm=0.875,
                           rotation_seconds=0.0, weight_quant_seconds=0.0)
                write_json(folder / f"{variant}.json", row)
                recovered = read_json(folder / f"{variant}.json")
                self.assertTrue(completed(recovered, expected))
                self.assertFalse(completed(recovered, signature(preset, "rtn_kv4")))
                self.assertFalse(completed(dict(recovered, revision="incorrect"), expected))
                update_csv(output)
            update_csv(output)
            with (output / "quality.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({(r["model"], r["preset"], r["variant"]) for r in rows}), 3)

    def test_unrotated_gated_product_overflow(self):
        import torch
        from unrotated_mlp import unrotated_mlp_forward, unrotated_rms_norm

        down = torch.nn.Linear(2, 2, bias=False, dtype=torch.float16)
        with torch.no_grad():
            down.weight.copy_(torch.eye(2, dtype=torch.float16))
        mlp = SimpleNamespace(act_fn=torch.nn.functional.silu, gate_proj=torch.nn.Identity(),
                              up_proj=torch.nn.Identity(), down_proj=down)
        x = torch.tensor([[[2., 3.], [400., 2.]]], dtype=torch.float16)
        gate = mlp.act_fn(x)
        original = down(gate * x)
        result = unrotated_mlp_forward(mlp, x)
        self.assertFalse(torch.isfinite(original[0, 1]).all())
        self.assertTrue(torch.equal(result[0, 0], original[0, 0]))
        self.assertEqual(result[0, 1, 0].item(), 160000.)
        norm = SimpleNamespace(weight=torch.ones(2, dtype=x.dtype), variance_epsilon=1e-6)
        normalized = unrotated_rms_norm(norm, result)
        self.assertEqual(normalized.dtype, torch.float16)
        self.assertTrue(torch.isfinite(normalized).all())

    def test_unrotated_streamed_residual_overflow(self):
        import math
        import torch
        import transformers
        from metrics import perplexity
        from unrotated_mlp import enable_wide_gated_product

        config = transformers.LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=16, use_cache=False, attn_implementation="eager")
        torch.manual_seed(81)
        model = transformers.LlamaForCausalLM(config).half().eval()
        model.seqlen = 4
        block = model.model.layers[0]
        with torch.no_grad():
            model.model.embed_tokens.weight.zero_()
            model.model.embed_tokens.weight[:, 0] = 1
            block.self_attn.o_proj.weight.zero_()
            for proj in (block.mlp.gate_proj, block.mlp.up_proj):
                proj.weight.zero_()
                proj.weight[0, 0] = 200
            block.mlp.down_proj.weight.zero_()
            block.mlp.down_proj.weight[0, 0] = 1
        ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(FloatingPointError, "window 0"):
                perplexity(model, ids, None, False, scratch, device="cpu")
            enable_wide_gated_product(model)
            direct = perplexity(model, ids, None, False, scratch, device="cpu")
            self.assertTrue(math.isfinite(direct[0]))
            self.assertEqual(direct[1], 6)
            self.assertEqual(perplexity(model, ids, None, True, scratch, device="cpu"), direct)

    def test_layer_scores(self):
        import torch
        import transformers
        from lm_eval.models.huggingface import HFLM
        from metrics import perplexity
        from streaming import stream_choices

        torch.manual_seed(81)
        config = transformers.LlamaConfig(vocab_size=27, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
            max_position_embeddings=20, use_cache=False, attn_implementation="eager")
        model = transformers.LlamaForCausalLM(config).eval()
        model.seqlen = 6
        ids = torch.tensor([[1,3,9,2,8,4,4,8,2,9,1,8,3,1,2,6,5,4]])
        requests = [(("a", " b"), [1,7,3], [4,9]), (("a", " c"), [1,7,3], [8,1,2,3]),
                    (("d", " e"), [6,7,1,1,8,2,2,4,4,3], [6,2,1])]
        harness = object.__new__(HFLM)
        harness._model, harness._device, harness._rank = model, torch.device("cpu"), 0
        harness._max_length, harness.batch_size_per_gpu = 8, 1
        harness.AUTO_MODEL_CLASS = transformers.AutoModelForCausalLM
        harness.cache_hook = SimpleNamespace(add_partial=lambda *args: None)
        with tempfile.TemporaryDirectory() as scratch:
            for dtype in (torch.float32, torch.float16):
                model.to(dtype=dtype)
                direct = perplexity(model, ids, None, False, scratch, device="cpu")
                self.assertEqual(perplexity(model, ids, None, True, scratch, device="cpu"), direct)
                expected = harness._loglikelihood_tokens(requests, disable_tqdm=True)
                self.assertEqual(stream_choices(harness, requests, device="cpu", scratch=scratch), expected)


if __name__ == "__main__":
    unittest.main()
