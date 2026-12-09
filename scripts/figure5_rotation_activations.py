# @title Figure 5 · Rotation on our Llama 2 7B activations
# Run the notebook's "Figure style and study data" cell first.
import json
from matplotlib.lines import Line2D

def figure5(folder):
    report = json.loads((folder / "summary.json").read_text())
    if not report["checks"]["passed"]:
        raise ValueError("The capture failed a sanity check. See summary.json.")
    layer = report["layers"]["10"]
    a, c = layer["A"], layer["C"]
    assert a["token_index"] == c["token_index"]
    with np.load(folder / "mlp_inputs_rotation.npz", allow_pickle=False) as z:
        vectors = [z[f"L10_{state}_vector"].astype(float) for state in "AC"]
        levels = [z[f"L10_{state}_levels"] for state in "AC"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.75), sharey=True)
    fig.subplots_adjust(left=.083, right=.986, bottom=.32, top=.72, wspace=.10)
    x = np.arange(len(vectors[0]))
    five = np.argsort(-np.abs(vectors[0]), kind="stable")[:5]
    dy = max(np.max(np.abs(v)) for v in [*vectors, *levels]) * 1.04
    factor = a["step"] / c["step"]
    change = f"{factor:.2g}× finer" if factor > 1 else (f"{1/factor:.2g}× coarser" if factor < 1 else "unchanged")
    for ax, v, grid, color in zip(axes, vectors, levels, ("0.45", "#1f77b4")):
        ax.hlines(grid, 0, x[-1], color="0.85", lw=.55, zorder=0)
        ax.vlines(x, 0, v, color=color, lw=.45)
        ax.set(xlim=(-20, x[-1]+20), ylim=(-dy, dy), xticks=[0, 1000, 2000, 3000, 4000])
    axes[0].vlines(x[five], 0, vectors[0][five], color="#d62728", lw=.8)
    axes[0].set(title=f"(a) Original · 4-bit step {a['step']:.2g}", ylabel="Activation")
    axes[1].set_title(f"(b) Rotated · step {change}")
    fig.legend(handles=[Line2D([], [], color=col, lw=2, label=name) for col, name in
               [("0.45","Original"),("#d62728","Five largest |x|"),("#1f77b4","Rotated"),("0.78","4-bit levels")]],
               loc="upper center", bbox_to_anchor=(.5,1.025), ncol=4)
    fig.text(.52,.14,"Channel index",ha="center",fontsize=15)
    fig.text(.52,.015,f"Median relative 4-bit error across 2,048 tokens: {a['median_relative_error']:.1%} → {c['median_relative_error']:.1%}.",
             ha="center",fontsize=14)
    print(f"Layer 10 · token index {a['token_index']} · token ID {a['token_id']}")
    print(f"{'State':<20} {'4-bit step':>11} {'Max/median¹':>13} {'Median error':>13}")
    for label, key in [("Original", "A"), ("Norms fused", "B"), ("Fused + rotated", "C")]:
        s = layer[key]
        print(f"{label:<20} {s['step']:>11.5g} {s['max_to_median']:>13.3f} {s['median_relative_error']:>13.2%}")
    print(f"¹ Channel peaks over all tokens. Absolute A–C loss difference: {report['checks']['loss_abs_diff']:.6g} nats/token.")
    print("A to C includes norm fusion. Compare B to C to isolate rotation.")
    finish(fig, "figure5_rotation_activations.png")

candidate_dirs = [Path(root) / "activations" for root in roots] + [Path("/content"), Path("activations")]
activation_dir = next((p for p in candidate_dirs if (p/"mlp_inputs_rotation.npz").is_file() and (p/"summary.json").is_file()), None)
if activation_dir is None:
    raise FileNotFoundError("Place the study's activations folder in Colab Files or run from the project checkout.")
figure5(activation_dir)
