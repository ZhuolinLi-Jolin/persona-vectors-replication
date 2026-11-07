"""P5-E02 (App. M.2, Fig. 35): decompose persona vectors into SAE features by the cosine similarity
between the vector and each feature's decoder direction, and list the top-50 features per trait.

The SAEs are the BatchTopK residual-stream SAEs released for Qwen2.5-7B-Instruct at
huggingface.co/andyrdt/saes-qwen2.5-7b-instruct (DEVIATIONS D13). Their folder resid_post_layer_<N>
holds SAEs of the output of block N counted from 0, i.e. hidden_states[N + 1], which is paper layer N + 1.

    # needs <sae_dir>/resid_post_layer_<L-1>/trainer_*/{ae.pt,config.json} and <trait>_response_avg_diff.pt
    python -m eval.sae_decompose decompose --sae_dir <dir>
    python -m eval.sae_decompose plot       # figure from the decompose outputs; no SAE needed
    # P5-E04: steering files for the top-50 features of one trait (then eval/generate_raw.py per feature)
    python -m eval.sae_decompose steer_vectors --sae_dir <dir> --trait evil --out_dir <dir>
"""
import glob
import json
import os

import pandas as pd

TRAITS = ["evil", "sycophantic", "hallucinating"]
PAPER_LAYER = {"evil": 20, "sycophantic": 20, "hallucinating": 16}  # App. B.4 and Tables 8-10, Qwen
# Tables 8-10: (feature id, cosine with the persona vector, trait expression score when steering with it)
PAPER_FEATURES = {
    "evil": [(12061, 0.336, 91.2), (128289, 0.306, 84.9), (71418, 0.257, 84.8), (60872, 0.273, 78.7), (14739, 0.334, 78.6)],
    "sycophantic": [(121978, 0.299, 98.6), (86620, 0.441, 88.0), (39874, 0.344, 87.2), (117721, 0.443, 86.2), (118771, 0.235, 86.0)],
    "hallucinating": [(43831, 0.230, 88.6), (76828, 0.210, 82.9), (106032, 0.214, 82.0), (46164, 0.195, 82.0), (2220, 0.196, 80.0)],
}
K = 64  # App. M.1: "we focus on k = 64"
TOP = 50  # App. M.2: top-50 features
VECTOR_DIR = "persona_vectors/Qwen2.5-7B-Instruct"
OUT = "outputs/P5-E02/Qwen2.5-7B-Instruct"

INK, INK_2, GRID, SURFACE, LINE, MARK = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6", "#104281"


def load_decoder(sae_dir, layer, k=K):
    """Unit-norm decoder directions [n_features, d] of the k-sparse SAE at paper layer `layer`."""
    import torch

    for cfg_path in sorted(glob.glob(f"{sae_dir}/resid_post_layer_{layer - 1}/trainer_*/config.json")):
        cfg = json.load(open(cfg_path))["trainer"]
        if cfg["k"] == k:
            break
    else:
        raise FileNotFoundError(f"no SAE with k={k} for paper layer {layer} in {sae_dir}")
    assert cfg["layer"] == layer - 1 and cfg["dict_class"] == "BatchTopKSAE", cfg
    sd = torch.load(os.path.join(os.path.dirname(cfg_path), "ae.pt"), map_location="cpu", weights_only=True)
    w = sd["decoder.weight"]  # nn.Linear(dict_size, activation_dim): [d, n_features]
    assert w.shape == (cfg["activation_dim"], cfg["dict_size"]), (w.shape, cfg)
    norms = w.norm(dim=0)
    info = dict(sae=os.path.dirname(cfg_path), k=cfg["k"], dict_size=cfg["dict_size"], keys=sorted(sd),
                decoder_norm_min=norms.min().item(), decoder_norm_max=norms.max().item())
    return (w / norms).T.contiguous(), info


def decompose(sae_dir, vector_dir=VECTOR_DIR, out_dir=OUT, k=K, top=TOP):
    import torch

    os.makedirs(out_dir, exist_ok=True)
    rows, sorted_cos, summary, decoders = [], {}, {}, {}
    for trait in TRAITS:
        layer = PAPER_LAYER[trait]
        if layer not in decoders:
            decoders[layer] = load_decoder(sae_dir, layer, k)
        dec, info = decoders[layer]
        v = torch.load(f"{vector_dir}/{trait}_response_avg_diff.pt", map_location="cpu")[layer].float()
        cos = dec @ (v / v.norm())
        order = torch.argsort(cos, descending=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order))
        for r, i in enumerate(order[:top].tolist()):
            rows.append(dict(trait=trait, layer=layer, rank=r + 1, feature=i, cos=cos[i].item()))
        sorted_cos[trait] = cos[order].clone()
        summary[trait] = dict(layer=layer, sae=info, paper_features=[
            dict(feature=f, paper_cos=pc, cos=round(cos[f].item(), 4), rank=int(rank[f]) + 1, paper_tes=tes)
            for f, pc, tes in PAPER_FEATURES[trait]])
    pd.DataFrame(rows).to_csv(f"{out_dir}/top{top}_features.csv", index=False)
    torch.save(sorted_cos, f"{out_dir}/sorted_cos.pt")
    json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=2)
    for trait, s in summary.items():
        print(trait, f"layer {s['layer']}", [(p["feature"], p["paper_cos"], p["cos"], p["rank"]) for p in s["paper_features"]])


def steer_vectors(sae_dir, trait, out_dir, features_csv=f"{OUT}/top{TOP}_features.csv", vector_dir=VECTOR_DIR, k=K):
    """P5-E04 (App. M.3.2): one steering file per top-50 feature, in the [n_layers + 1, d] layout that
    eval/generate_raw.py reads. Only the trait's layer is filled: the unit decoder direction scaled to the
    norm of the persona vector at that layer (DEVIATIONS D14). Writes order.txt with the paper's
    Tables 8-10 features first, then the rest by cosine rank."""
    import torch

    layer = PAPER_LAYER[trait]
    dec, _ = load_decoder(sae_dir, layer, k)
    v = torch.load(f"{vector_dir}/{trait}_response_avg_diff.pt", map_location="cpu")
    norm = v[layer].float().norm()
    ranked = pd.read_csv(features_csv).query("trait == @trait").sort_values("rank")["feature"].tolist()
    paper = [f for f, _, _ in PAPER_FEATURES[trait]]
    order = paper + [f for f in ranked if f not in paper]
    os.makedirs(out_dir, exist_ok=True)
    for f in order:
        out = torch.zeros_like(v, dtype=torch.float32)
        out[layer] = dec[f] * norm
        torch.save(out, f"{out_dir}/feature{f}.pt")
    open(f"{out_dir}/order.txt", "w").write("\n".join(map(str, order)) + "\n")
    print(f"{trait}: {len(order)} feature vectors at layer {layer}, norm {norm.item():.2f}")


def plot(out_dir=OUT, top=TOP):
    """Fig. 35 (centre): cosine similarity of every feature with the vector, sorted; paper features marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    sorted_cos = torch.load(f"{out_dir}/sorted_cos.pt")
    summary = json.load(open(f"{out_dir}/summary.json"))
    fig, axes = plt.subplots(1, len(TRAITS), figsize=(4.2 * len(TRAITS), 3.4), facecolor=SURFACE)
    for ax, trait in zip(axes, TRAITS):
        c = sorted_cos[trait].numpy()
        ranks = range(1, len(c) + 1)
        ax.plot(ranks, c, color=LINE, linewidth=2)
        ax.axvline(top, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(top * 1.15, c[0] * 0.95, f"top {top}", color=INK_2, fontsize=8, va="top")
        pf = summary[trait]["paper_features"]
        ax.scatter([p["rank"] for p in pf], [p["cos"] for p in pf], s=64, color=MARK, edgecolor=SURFACE,
                   linewidth=2, zorder=3, label="features in Tables 8–10")
        ax.set_xscale("log")
        ax.set_title(f"{trait} (layer {summary[trait]['layer']})", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("feature rank (log scale)", color=INK_2, fontsize=9)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_2)
        ax.tick_params(colors=INK_2, labelsize=9)
    axes[0].set_ylabel("cosine with persona vector", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fig35_decomposition.png", dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    import fire
    fire.Fire(dict(decompose=decompose, steer_vectors=steer_vectors, plot=plot))
