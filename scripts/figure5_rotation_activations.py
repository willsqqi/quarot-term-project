# @title Figure 5 · Rotation on our Llama 2 7B activations
# Run the notebook's "Figure style and study data" cell first.
import json, hashlib
from matplotlib.lines import Line2D

def figure5(folder):
    report = json.loads((folder / "summary.json").read_text())
    checks = report["checks"]
    if checks["loss_abs_diff"] > checks["loss_tolerance"] or max(checks["max_relative_norm_diff_BC"].values()) > checks["norm_tolerance"]:
        raise ValueError("Loss or norms changed beyond tolerance. See summary.json.")
    if not checks["layer10_sparse_outliers"]:
        # Keep the runner's original flag. Review the actual outlier distribution for this exact capture.
        review = json.loads((folder/"review.json").read_text())
        for name, key in [("mlp_inputs_rotation.npz", "npz_sha256"), ("summary.json", "summary_sha256")]:
            if hashlib.sha256((folder/name).read_bytes()).hexdigest() != review[key]:
                raise ValueError("The outlier review belongs to a different capture.")
        print(f"Layer 10: no channel peak reached the extra 10×-median cutoff. "
              f"For the selected original token, the 99th-percentile magnitude was "
              f"{review['selected_token_p99_abs']:.3g} and the maximum was {review['selected_token_max_abs']:.3g}.")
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

# Use the same project checkout or project ZIP as the other figures. Only the three named data files are read.
from tempfile import TemporaryDirectory
from zipfile import ZipFile
candidate_dirs = [Path(root) / "activations" for root in roots] + [Path("/content"), Path("activations")]
data_names = ("mlp_inputs_rotation.npz", "summary.json", "review.json")
with TemporaryDirectory() as temp:
    activation_dir = next((p for p in candidate_dirs if all((p/n).is_file() for n in data_names)), None)
    if activation_dir is None:
        for archive_path in archive_paths:
            if not archive_path.is_file():
                continue
            with ZipFile(archive_path) as archive:
                suffix = str(study_path / "activations") + "/"
                matches = {name: [m for m in archive.namelist() if m.endswith(suffix + name)] for name in data_names}
                if all(len(ms) == 1 for ms in matches.values()):
                    activation_dir = Path(temp)
                    for name, ms in matches.items():
                        (activation_dir / name).write_bytes(archive.read(ms[0]))
                    break
    if activation_dir is None:
        raise FileNotFoundError("Add the project ZIP to Colab Files, or put the study's activations folder in /content.")
    figure5(activation_dir)
