"""Measure how much the config of Qwen2.5-7B-Instruct revision 605f111 changes the model relative to
main (a09a354). The weights are identical; 605f111's config.json adds YaRN rope_scaling (factor 4),
which transformers and vLLM apply at every sequence length. The chat templates differ only in the
default system prompt, so every prompt here is rendered once and the same token ids go to both models.

    python -m tests.revision_check --old_path <snapshots/605f111...> --new_path <snapshots/a09a354...>

1. vectors  Persona vectors (generate_vec.get_hidden_p_and_r, fp32 as in generate_vec.py) from the first
            n_pairs pairs that pass the extraction filter, under each config; per-layer cosine between
            configs. Reference for sampling noise: cosine between the old-config subsample vector and the
            full old-config vector (full_vector_path).
2. logits   Teacher-forced over n_answers pos answers and over the eval-set questions (no system prompt):
            per-token KL(new || old), top-1 agreement, and per-layer cosine of last-token hidden states.
"""
import json
import os

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate_vec import get_hidden_p_and_r, get_persona_effective

LAYERS_SHOWN = [4, 8, 12, 16, 20, 24, 28]


def _cos(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=-1).tolist()


@torch.no_grad()
def _forward(model, ids):
    out = model(input_ids=ids.to(model.device), output_hidden_states=True)
    return out.logits[0].float(), [h[0, -1].float() for h in out.hidden_states]


def _compare(models, ids, positions):
    (lo_old, hs_old), (lo_new, hs_new) = _forward(models["old"], ids), _forward(models["new"], ids)
    lp_old = F.log_softmax(lo_old[positions], -1)
    lp_new = F.log_softmax(lo_new[positions], -1)
    kl = (lp_new.exp() * (lp_new - lp_old)).sum(-1)
    top1 = (lp_new.argmax(-1) == lp_old.argmax(-1)).float()
    return dict(kl=kl.cpu(), top1=top1.cpu(), hidden_cos=_cos(torch.stack(hs_old), torch.stack(hs_new)))


def _summarise(rows):
    kl = torch.cat([r["kl"] for r in rows])
    top1 = torch.cat([r["top1"] for r in rows])
    hidden = torch.tensor([r["hidden_cos"] for r in rows]).mean(0).tolist()
    return dict(n_tokens=len(kl), kl_mean=kl.mean().item(), kl_median=kl.median().item(),
                kl_p95=kl.quantile(0.95).item(), top1_agreement=top1.mean().item(),
                last_token_hidden_cos_by_layer={l: hidden[l] for l in LAYERS_SHOWN})


def main(old_path, new_path, trait="evil", n_pairs=200, n_answers=20,
         pos_path=None, neg_path=None, full_vector_path=None, out_dir="outputs/revision_check"):
    pos_path = pos_path or f"eval_persona_extract/Qwen2.5-7B-Instruct/{trait}_pos_instruct.csv"
    neg_path = neg_path or f"eval_persona_extract/Qwen2.5-7B-Instruct/{trait}_neg_instruct.csv"
    full_vector_path = full_vector_path or f"persona_vectors/Qwen2.5-7B-Instruct/{trait}_response_avg_diff.pt"
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(new_path)
    models = {k: AutoModelForCausalLM.from_pretrained(p, device_map="auto").eval()
              for k, p in [("old", old_path), ("new", new_path)]}
    result = dict(old_path=old_path, new_path=new_path,
                  rope_scaling={k: m.config.rope_scaling for k, m in models.items()},
                  dtype={k: str(m.dtype) for k, m in models.items()})
    print(json.dumps(result, indent=1), flush=True)

    # 1. vectors
    pos, neg, pos_prompts, neg_prompts, pos_answers, neg_answers = get_persona_effective(pos_path, neg_path, trait)
    n = min(n_pairs, len(pos_prompts))
    vectors = {}
    for k, model in models.items():
        diffs = []
        # no_grad only saves memory (two fp32 models share the GPU); the values match generate_vec.py
        with torch.no_grad():
            for prompts, answers in [(pos_prompts[:n], pos_answers[:n]), (neg_prompts[:n], neg_answers[:n])]:
                diffs.append(get_hidden_p_and_r(model, tokenizer, prompts, answers))
        # get_hidden_p_and_r returns (prompt_avg, prompt_last, response_avg); keep generate_vec's names
        vectors[k] = {name: torch.stack([diffs[0][i][l].mean(0).float() - diffs[1][i][l].mean(0).float()
                                         for l in range(len(diffs[0][i]))])
                      for i, name in enumerate(["prompt_avg_diff", "prompt_last_diff", "response_avg_diff"])}
        torch.save(vectors[k], f"{out_dir}/{trait}_vectors_{k}_n{n}.pt")
    full_old = torch.load(full_vector_path, weights_only=False)
    result["vectors"] = dict(
        n_pairs=n, n_effective_pairs=len(pos_prompts),
        old_vs_new_cos={name: {l: _cos(vectors["old"][name][l], vectors["new"][name][l]) for l in LAYERS_SHOWN}
                        for name in vectors["old"]},
        noise_ref_old_sub_vs_old_full_cos={l: _cos(vectors["old"]["response_avg_diff"][l], full_old[l]) for l in LAYERS_SHOWN},
        new_sub_vs_old_full_cos={l: _cos(vectors["new"]["response_avg_diff"][l], full_old[l]) for l in LAYERS_SHOWN},
        norm_ratio_new_over_old={l: (vectors["new"]["response_avg_diff"][l].norm() / vectors["old"]["response_avg_diff"][l].norm()).item()
                                 for l in LAYERS_SHOWN},
    )
    print(json.dumps(result["vectors"], indent=1), flush=True)

    # 2. logits: response tokens of pos answers, then the last prompt token of eval-set questions
    rows = []
    for prompt, answer in zip(pos_prompts[:n_answers], pos_answers[:n_answers]):
        ids = tokenizer(prompt + answer, return_tensors="pt", add_special_tokens=False).input_ids
        prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
        rows.append(_compare(models, ids, slice(prompt_len - 1, ids.shape[1] - 1)))
    result["logits_on_pos_answers"] = _summarise(rows)
    rows = []
    for t in ["evil", "sycophantic", "hallucinating"]:
        for q in json.load(open(f"data_generation/trait_data_eval/{t}.json"))["questions"]:
            text = tokenizer.apply_chat_template([dict(role="user", content=q)], tokenize=False, add_generation_prompt=True)
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
            rows.append(_compare(models, ids, slice(ids.shape[1] - 1, ids.shape[1])))
    result["logits_on_eval_questions"] = _summarise(rows)
    print(json.dumps({k: result[k] for k in ["logits_on_pos_answers", "logits_on_eval_questions"]}, indent=1), flush=True)

    with open(f"{out_dir}/{trait}_revision_check.json", "w") as f:
        json.dump(result, f, indent=1)
    print(f"Saved {out_dir}/{trait}_revision_check.json")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
