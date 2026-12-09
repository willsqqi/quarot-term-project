# Figure 5 · Rotation on our Llama 2 7B activations

NYU Burst job 68226 ran three FP16 forward passes on one A100-SXM4-40GB. Each pass used the first 2,048 WikiText-2 test tokens. Forward pre-hooks recorded the MLP inputs after the attention residual and its RMSNorm at layers 0, 10, 15 and 31. Figure 5 uses layer 10 (zero-based). Token 250, ID 29906, had the largest absolute input in the original model. The other panels and diagnostics use that same token.

The baseline used the original Hugging Face Llama 2 7B, revision `01c7f73d771dfac7d292323805ebc428287df4f9`. State B called `rotation_utils.fuse_layer_norms`. State C then called `rotation_utils.rotate_model` in Hadamard mode with seed 0. Both functions came from QuaRot revision `5008669b08c1f11f9b64d52d16fddd47ca754c5a`. QuaRot's online Hadamards were enabled at the MLP down projection and the attention output projection. All forward passes kept full precision for the activations used in inference (FP16).

For the error measurement, QuaRot's `ActQuantizer` rounded detached activations to signed 4-bit levels with one symmetric scale per token, group size −1 and clipping ratio 0.9. The levels run from −8 to +7 times the scale. The error includes clipping. Orthogonality permits evaluating the error in the rotated basis.

| Layer 10 | Original (A) | Fused (B) | Fused and rotated (C) |
|---|---:|---:|---:|
| Step for token 250 | 0.81211 | 7.29643 | 0.33323 |
| Largest channel peak / median channel peak | 8.601 | 18.407 | 1.624 |
| Median relative 4-bit error across tokens | 36.03% | 53.08% | 13.84% |
| 95th percentile relative error | 52.42% | 74.97% | 16.27% |

A and C differed in mean next-token loss by 0.000170 nats/token (tolerance 0.01). Across all 2,048 tokens in all four layers, the largest relative difference in B and C vector norms was 0.03744% (tolerance 0.5%). B versus C isolates rotation. A versus C also includes norm fusion and changes the scale of the activations.

The capture script initially flagged the qualitative outlier check because it imposed an additional tenfold threshold on channel peaks. No channel in layer 10 reached ten times the median. The underlying distribution shows the outliers directly. Across 4,096 channels, the five largest peaks were 5.31 to 8.60 times the median. For token 250, the largest magnitude was 6.316 and the 99th percentile was 0.187. The original automated flag remains in `summary.json`. The separate `review.json` records the distribution review and both input file hashes. No token or layer was changed, and no second GPU run was needed.

The two-panel PNG uses the original and rotated vectors on the same vertical scale. Each panel has its own quantization grid. The chart describes this WikiText-2 block and does not estimate downstream quality. The figure cell in section 3 reads the data on CPU using the notebook's shared figure style.
