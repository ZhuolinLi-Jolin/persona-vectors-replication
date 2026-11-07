"""P5-E03 (App. M.3.1): max-activating examples for the top-50 SAE features of each persona vector.

Runs the model over a sample of chat or pretraining text, encodes the residual stream at each trait's
layer with the released SAE (only the selected features), and keeps the 20 samples with the highest
activation per feature. A second pass records the feature's per-token activations around the maximum
for those samples, for reading. Auto-interpretation (the Claude descriptions in App. M.3.1) is not done.

Input is gzipped JSONL with one sample per line: {"text": ...} (pretraining) or {"messages": [...]}
(chat, formatted with the model's chat template without a system prompt, DEVIATIONS D15).

    python -m eval.sae_max_act --sae_dir <dir> --data_path pile.jsonl.gz --source pile \
        --output_path outputs/P5-E03/Qwen2.5-7B-Instruct/max_act_pile.json
"""
import gzip
import json
import os

import pandas as pd
import torch

from eval.sae_decompose import K, OUT as DECOMPOSE_OUT, PAPER_LAYER

CTX = 1024  # context length of SAE training (config.json of the released SAEs)
SKIP_FIRST = 8  # the SAEs were trained without the first 8 tokens of each sample (model card)
OUTLIER_NORM = 10  # tokens above 10x the median activation norm of the batch were left out of SAE training
TOP_N = 20  # App. M.3.1: top-20 samples per feature and data source


class _Stop(Exception):
    pass


def load_encoder(sae_dir, layer, features, k=K, device="cuda"):
    """Encoder rows of the selected features; activation = relu(W_enc (x - b_dec) + b_enc), zeroed below
    the SAE's threshold (BatchTopKSAE.encode with use_threshold=True)."""
    import glob

    for cfg_path in sorted(glob.glob(f"{sae_dir}/resid_post_layer_{layer - 1}/trainer_*/config.json")):
        if json.load(open(cfg_path))["trainer"]["k"] == k:
            break
    else:
        raise FileNotFoundError(f"no SAE with k={k} for paper layer {layer} in {sae_dir}")
    sd = torch.load(os.path.join(os.path.dirname(cfg_path), "ae.pt"), map_location="cpu", weights_only=True)
    idx = torch.tensor(features)
    return dict(w=sd["encoder.weight"][idx].to(device), b=sd["encoder.bias"][idx].to(device),
                b_dec=sd["b_dec"].to(device), threshold=sd["threshold"].item())


def encode(enc, h):
    a = torch.relu((h.float() - enc["b_dec"]) @ enc["w"].T + enc["b"])
    return a * (a > enc["threshold"])


def read_samples(data_path, tokenizer, n):
    texts = []
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            if "messages" in x:
                text = tokenizer.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=False)
                start = text.find("<|im_start|>user")  # drop the default system prompt (DEVIATIONS D15)
                texts.append(text[start:] if start >= 0 else text)
            else:
                texts.append(x["text"])
            if len(texts) == n:
                break
    return texts


def main(sae_dir, data_path, source, output_path, model="Qwen/Qwen2.5-7B-Instruct", n=250000,
         features_csv=f"{DECOMPOSE_OUT}/top50_features.csv", batch_size=16, window=(32, 8), k=K, ref_samples=512):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = pd.read_csv(features_csv)
    by_layer = {}
    for trait, layer in PAPER_LAYER.items():
        for f in table.query("trait == @trait").sort_values("rank")["feature"]:
            if f not in by_layer.setdefault(layer, []):
                by_layer[layer].append(int(f))
    layers = sorted(by_layer)
    encoders = {L: load_encoder(sae_dir, L, by_layer[L], k, device) for L in layers}

    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.padding_side = "right"
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).to(device).eval()
    blocks = lm.model.layers
    captured = {}

    def hook(L):
        def fn(module, inputs, output):
            captured[L] = output[0] if isinstance(output, tuple) else output
            if L == layers[-1]:
                raise _Stop  # nothing after the last needed layer is used
        return fn

    handles = [blocks[L - 1].register_forward_hook(hook(L)) for L in layers]

    def forward(batch_texts):
        tok = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=CTX,
                        add_special_tokens=False).to(device)
        try:
            lm.model(input_ids=tok.input_ids, attention_mask=tok.attention_mask, use_cache=False)
        except _Stop:
            pass
        mask = tok.attention_mask.bool().clone()
        mask[:, :SKIP_FIRST] = False
        return tok, mask

    texts = read_samples(data_path, tokenizer, n)

    # The SAEs were trained without activations whose norm exceeds 10x the median of a training batch
    # (model card), a batch being 2048 tokens mixed across many samples. Such tokens (e.g. long runs of
    # repeated characters) would otherwise top every feature. The reference median is estimated once from
    # ref_samples spread over the data, so both passes below use the same cutoff (DEVIATIONS D15).
    ref_ids = list(range(0, len(texts), max(1, len(texts) // ref_samples)))[:ref_samples]
    norms = {L: [] for L in layers}
    with torch.no_grad():
        for i in range(0, len(ref_ids), batch_size):
            tok, mask = forward([texts[j] for j in ref_ids[i:i + batch_size]])
            for L in layers:
                norms[L].append(captured[L].float().norm(dim=-1)[mask])
    ref_norm = {L: torch.cat(norms[L]).median().item() for L in layers}
    print(f"reference median norm from {len(ref_ids)} samples: {ref_norm}", flush=True)

    def run(batch_texts):
        tok, mask = forward(batch_texts)
        acts = {}
        for L in layers:
            keep = mask & (captured[L].float().norm(dim=-1) <= OUTLIER_NORM * ref_norm[L])
            acts[L] = encode(encoders[L], captured[L]) * keep[..., None]
        return tok, acts

    top = {L: dict(val=torch.zeros(len(by_layer[L]), 0, device=device),
                   sample=torch.zeros(len(by_layer[L]), 0, dtype=torch.long, device=device),
                   pos=torch.zeros(len(by_layer[L]), 0, dtype=torch.long, device=device)) for L in layers}
    n_active = {L: torch.zeros(len(by_layer[L]), dtype=torch.long, device=device) for L in layers}
    n_tokens = 0
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            tok, acts = run(texts[i:i + batch_size])
            n_tokens += int(tok.attention_mask[:, SKIP_FIRST:].sum())
            for L in layers:
                a = acts[L]  # [batch, seq, features]
                n_active[L] += (a > 0).sum((0, 1))
                val, pos = a.max(1)  # per sample and feature
                ids = torch.arange(i, i + a.shape[0], device=device)[:, None].expand_as(val)
                t = top[L]
                v = torch.cat([t["val"], val.T], 1)
                s = torch.cat([t["sample"], ids.T], 1)
                p = torch.cat([t["pos"], pos.T], 1)
                keep = v.topk(min(TOP_N, v.shape[1]), dim=1).indices
                top[L] = dict(val=v.gather(1, keep), sample=s.gather(1, keep), pos=p.gather(1, keep))
            if (i // batch_size) % 500 == 0:
                print(f"{source}: {i + a.shape[0]}/{len(texts)} samples, {n_tokens} tokens", flush=True)

        # Second pass: per-token activation of each feature around its maximum, in its top samples
        result = dict(source=source, n_samples=len(texts), n_tokens=n_tokens, skip_first=SKIP_FIRST, ctx=CTX,
                      sae_k=k, outlier_norm={str(L): OUTLIER_NORM * ref_norm[L] for L in layers}, features={})
        for L in layers:
            for j, f in enumerate(by_layer[L]):
                examples = []
                for r in range(top[L]["val"].shape[1]):
                    val, sid, pos = (top[L][key][j, r].item() for key in ("val", "sample", "pos"))
                    if val <= 0:
                        break
                    tok, acts = run([texts[sid]])
                    ids = tok.input_ids[0]
                    lo, hi = max(0, pos - window[0]), min(len(ids), pos + window[1] + 1)
                    examples.append(dict(sample=sid, max_act=round(val, 3), max_pos=pos - lo,
                                         tokens=[tokenizer.decode([t]) for t in ids[lo:hi].tolist()],
                                         acts=[round(x, 3) for x in acts[L][0, lo:hi, j].tolist()]))
                result["features"][f"{L}:{f}"] = dict(layer=L, feature=f, frac_active=n_active[L][j].item() / max(n_tokens, 1),
                                                      examples=examples)
    for h in handles:
        h.remove()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    json.dump(result, open(output_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {output_path}: {len(result['features'])} features, {n_tokens} tokens")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
