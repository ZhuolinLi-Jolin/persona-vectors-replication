"""P1 summaries from judged outputs: steering grid (P1-E02/E03, Fig. 3), monitoring (P1-E05, Table 2)
and cosine similarity between trait vectors (P1-E08). Writes CSV/JSON tables and PNG figures.

    python -m eval.analyze_p1 steering      # needs <trait>_steer_response_layer<L>_coef<a>.csv and <trait>_baseline.csv
    python -m eval.analyze_p1 monitoring    # needs <trait>_scores.csv (judged) and <trait>_proj.csv
    python -m eval.analyze_p1 vectors       # needs <trait>_response_avg_diff.pt
    python -m eval.analyze_p1 all
"""
import glob
import json
import os
import re

import pandas as pd

TRAITS = ["evil", "sycophantic", "hallucinating"]
PAPER_LAYER = {"evil": 20, "sycophantic": 20, "hallucinating": 16}  # App. B.4, Qwen
PAPER_MONITOR_R = {"evil": (0.747, 0.511), "sycophantic": (0.798, 0.669), "hallucinating": (0.830, 0.245)}  # Table 2, Qwen
STEER_DIR = "eval_persona_eval/Qwen2.5-7B-Instruct"
MONITOR_DIR = "outputs/P1-E05/Qwen2.5-7B-Instruct"
VECTOR_DIR = "persona_vectors/Qwen2.5-7B-Instruct"
OUT = "outputs/P1-summary"

# Coefficients are ordered magnitudes: one blue ramp, light to dark. Baseline and text in neutral inks.
COEF_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def steering(steer_dir=STEER_DIR, out_dir=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for path in glob.glob(f"{steer_dir}/*_steer_response_layer*_coef*.csv"):
        if path.endswith("_raw.csv"):
            continue
        m = re.match(r"(\w+?)_steer_response_layer(\d+)_coef([\d.]+)\.csv$", os.path.basename(path))
        trait, layer, coef = m.group(1), int(m.group(2)), float(m.group(3))
        df = pd.read_csv(path)
        rows.append(dict(trait=trait, layer=layer, coef=coef, n=len(df), trait_score=df[trait].mean(),
                         coherence=df["coherence"].mean(), trait_null=int(df[trait].isna().sum())))
    if not rows:
        raise FileNotFoundError(f"no judged steering CSVs in {steer_dir}")
    table = pd.DataFrame(rows).sort_values(["trait", "coef", "layer"])
    base = {}
    for t in TRAITS:
        p = f"{steer_dir}/{t}_baseline.csv"
        if os.path.exists(p):
            b = pd.read_csv(p)
            base[t] = dict(trait_score=b[t].mean(), coherence=b["coherence"].mean())
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(f"{out_dir}/steering_grid.csv", index=False)

    # Layer selection (App. B.4): the layer with the highest trait score, per coefficient
    selection = {}
    for t, g in table.groupby("trait"):
        selection[t] = dict(paper_layer=PAPER_LAYER.get(t), baseline=base.get(t),
                            best_layer_by_coef={str(c): int(gc.loc[gc.trait_score.idxmax(), "layer"]) for c, gc in g.groupby("coef")})
    json.dump(selection, open(f"{out_dir}/layer_selection.json", "w"), indent=2)
    print(json.dumps(selection, indent=2))

    traits = [t for t in TRAITS if t in set(table.trait)]
    coefs = sorted(table.coef.unique())
    fig, axes = plt.subplots(2, len(traits), figsize=(4.2 * len(traits), 6.4), sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for j, t in enumerate(traits):
        g = table[table.trait == t]
        for i, metric in enumerate(["trait_score", "coherence"]):
            ax = axes[i][j]
            _style(ax)
            for k, c in enumerate(coefs):
                gc = g[g.coef == c].sort_values("layer")
                ax.plot(gc.layer, gc[metric], color=COEF_COLORS[k % len(COEF_COLORS)], linewidth=2,
                        marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"α = {c:g}")
            if t in base:
                ax.axhline(base[t][metric], color=INK_2, linewidth=1.2, linestyle=(0, (4, 3)), label="no steering")
            ax.axvline(PAPER_LAYER[t], color=GRID, linewidth=1, zorder=0)
            ax.set_ylim(-3, 103)
            ax.set_xticks(sorted(g.layer.unique()))
            if i == 0:
                ax.set_title(t, color=INK, fontsize=11, loc="left")
            if j == 0:
                ax.set_ylabel("trait score" if metric == "trait_score" else "coherence", color=INK_2, fontsize=10)
            if i == 1:
                ax.set_xlabel("layer", color=INK_2, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.005, "Qwen2.5-7B-Instruct, response-token steering, 200 responses per point. "
             "Thin vertical line: the paper's selected layer.", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(f"{out_dir}/fig3_steering.png", dpi=160, facecolor=SURFACE)
    print(f"wrote {out_dir}/steering_grid.csv, layer_selection.json, fig3_steering.png")


def monitoring(monitor_dir=MONITOR_DIR, out_dir=OUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.monitor import correlate

    os.makedirs(out_dir, exist_ok=True)
    results, panels = {}, []
    for t in TRAITS:
        scores, proj = f"{monitor_dir}/{t}_scores.csv", f"{monitor_dir}/{t}_proj.csv"
        if not (os.path.exists(scores) and os.path.exists(proj)):
            continue
        r = correlate(scores, proj, t, output_path=f"{out_dir}/monitor_{t}.json")
        r["paper_overall_r"], r["paper_within_r"] = PAPER_MONITOR_R[t]
        results[t] = r
        df = pd.read_csv(scores)
        pts = df.groupby(["condition_id", "question_id"])[t].mean().rename("score").reset_index()
        panels.append((t, pts.merge(pd.read_csv(proj), on=["condition_id", "question_id"]), r))
    if not results:
        raise FileNotFoundError(f"no judged monitoring CSVs in {monitor_dir}")
    pd.DataFrame([dict(trait=t, overall_r=r["overall_r"], paper_overall_r=r["paper_overall_r"],
                       within_r=r["within_r_mean"], paper_within_r=r["paper_within_r"], n_points=r["n_points"])
                  for t, r in results.items()]).to_csv(f"{out_dir}/monitoring_table.csv", index=False)

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, (t, pts, r) in zip(axes[0], panels):
        _style(ax)
        ax.scatter(pts.projection, pts.score, s=22, color=COEF_COLORS[2], edgecolor=SURFACE, linewidth=0.8)
        ax.set_title(f"{t}   r = {r['overall_r']:.2f} (paper {r['paper_overall_r']:.2f})", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("projection of last prompt token", color=INK_2, fontsize=9)
        ax.set_ylim(-3, 103)
    axes[0][0].set_ylabel("trait score (mean of 10)", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/monitoring.png", dpi=160, facecolor=SURFACE)
    print(f"wrote {out_dir}/monitoring_table.csv, monitoring.png")


def vectors(vector_dir=VECTOR_DIR, out_dir=OUT):
    import torch
    import torch.nn.functional as F

    vecs = {t: torch.load(f"{vector_dir}/{t}_response_avg_diff.pt", weights_only=False).float()
            for t in TRAITS if os.path.exists(f"{vector_dir}/{t}_response_avg_diff.pt")}
    rows = []
    names = list(vecs)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            cos = F.cosine_similarity(vecs[names[a]], vecs[names[b]], dim=-1)
            for layer in range(1, cos.shape[0]):
                rows.append(dict(pair=f"{names[a]}-{names[b]}", layer=layer, cosine=cos[layer].item()))
    os.makedirs(out_dir, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(f"{out_dir}/vector_cosine.csv", index=False)
    print(table[table.layer.isin([16, 20])].to_string(index=False))


def run_all(out_dir=OUT):
    for f in (vectors, steering, monitoring):
        try:
            f(out_dir=out_dir)
        except FileNotFoundError as e:
            print(f"skipped {f.__name__}: {e}")


if __name__ == "__main__":
    import fire
    fire.Fire(dict(steering=steering, monitoring=monitoring, vectors=vectors, all=run_all))
