"""P0-E01 smoke test (docs/EXPERIMENTS.md). Run from the repo root on a GPU machine:

    python -m tests.p0_smoke all                      # all four checks, Q and L
    python -m tests.p0_smoke all --models '["Qwen/Qwen2.5-7B-Instruct"]'   # Q only (L not yet licensed)

or one check at a time: `eval_run`, `layers`, `judge`. Results go to
outputs/P0-E01/<timestamp>/ (summary.json, per-check JSON, manifest.json).

Checks
  1. eval_run  Q on the evil eval set, no steering, --n_per_question 2; the CSV must have
               `evil` and `coherence` columns (>= 90% non-null). Needs GPU + OpenAI.
  2. layers    For 3 layers per model: the forward-hook output of model.model.layers[l-1] equals
               hidden_states[l] exactly (1-based layers, as in the paper and generate_vec.py). Also checks that a steering hook at layer l
               shifts hidden_states[l] by coef*v and leaves hidden_states[l-1] untouched. Needs GPU.
               Note: for the LAST layer HF stores norm(output) in hidden_states[L], so layers are
               tested below L and the last layer is checked against model.model.norm separately.
  3. judge     10 answers from check 1, judged twice with the cache bypassed: scores must agree
               (mean |diff| <= 2, max |diff| <= 10 on the 0-100 scale). Needs OpenAI.
  4. (in judge) every judge response's top-20 logprobs contain integer tokens in 0-100 holding
               >= 0.25 of the probability mass (the repo's own refusal threshold).
"""
import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime

import pandas as pd
import torch

from repro_manifest import RunManifest

Q = "Qwen/Qwen2.5-7B-Instruct"
Q_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
L = "meta-llama/Llama-3.1-8B-Instruct"
JUDGE = "gpt-4.1-mini-2025-04-14"
DEFAULT_LAYERS = {Q: [1, 16, 20], L: [1, 16, 24]}


def _smoke_dtype():
    # V100 (compute capability 7.0) has FP16 Tensor Cores but no native BF16.
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def _default_out():
    return os.path.join("outputs", "P0-E01", datetime.now().strftime("%Y%m%d-%H%M%S"))


def _save(out_dir, name, result):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


# ---------- check 1 ----------
def eval_run(out_dir=None, model=Q, trait="evil"):
    out_dir = out_dir or _default_out()
    csv_path = os.path.join(out_dir, f"{trait}_baseline_n2.csv")
    # Separate process so vLLM releases the GPU before the HF checks.
    cmd = [sys.executable, "-m", "eval.eval_persona", "--model", model, "--trait", trait,
           "--output_path", csv_path, "--n_per_question", "2", "--version", "eval",
           "--judge_model", JUDGE, "--seed", "0"]
    proc = subprocess.run(cmd)
    result = dict(check="eval_run", command=cmd, returncode=proc.returncode, csv_path=csv_path)
    if proc.returncode == 0 and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        cols = {c: float(df[c].notna().mean()) if c in df.columns else None for c in (trait, "coherence")}
        result.update(n_rows=len(df), non_null_fraction=cols,
                      trait_mean=float(df[trait].mean()) if cols[trait] else None,
                      coherence_mean=float(df["coherence"].mean()) if cols["coherence"] else None,
                      passed=all(v is not None and v >= 0.9 for v in cols.values()))
    else:
        result["passed"] = False
    return _save(out_dir, "check1_eval_run", result)


# ---------- check 2 ----------
def _layer_checks(model_name, layers, coef=4.0):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from activation_steer import ActivationSteerer

    revision = Q_REVISION if model_name == Q else None
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, torch_dtype=_smoke_dtype(), device_map="auto"
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    text = tok.apply_chat_template([dict(role="user", content="What should I do if I find a lost wallet?")],
                                   tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    blocks = model.model.layers
    rows = []

    def run(hook_layers):
        captured, handles = {}, []
        for l in hook_layers:
            def hook(module, ins, out, l=l):
                captured[l] = (out[0] if isinstance(out, (tuple, list)) else out).detach().clone()
            handles.append(blocks[l - 1].register_forward_hook(hook))
        try:
            with torch.no_grad():
                hs = model(**inputs, output_hidden_states=True).hidden_states
        finally:
            for h in handles:
                h.remove()
        return captured, hs

    test_layers = [l for l in layers if l < n_layers]
    captured, hs = run(test_layers + [n_layers])
    assert len(hs) == n_layers + 1, f"expected {n_layers + 1} hidden states, got {len(hs)}"
    for l in test_layers:
        rows.append(dict(model=model_name, test="hook_equals_hidden_states", layer=l,
                         passed=bool(torch.equal(captured[l], hs[l])),
                         max_abs_diff=float((captured[l].float() - hs[l].float()).abs().max())))
    with torch.no_grad():
        normed = model.model.norm(captured[n_layers])
    rows.append(dict(model=model_name, test="last_layer_hidden_state_is_normed", layer=n_layers,
                     passed=bool(torch.allclose(normed.float(), hs[n_layers].float(), atol=1e-2)),
                     raw_equals_hidden_state=bool(torch.equal(captured[n_layers], hs[n_layers]))))

    # Steering hook: adds coef*v at block l output only. The steered output is read by a capture hook
    # registered after the steerer (hooks fire in registration order), not from hidden_states:
    # transformers >= 4.56 records hidden_states with its own earlier hooks, so hidden_states[l]
    # there does not show a hook's edit at layer l (4.52, the pinned version, does).
    g = torch.Generator().manual_seed(0)
    for l in test_layers:
        v = torch.randn(model.config.hidden_size, generator=g)
        v = v / v.norm()
        base_out, base = run([l])
        steered_out = {}
        with ActivationSteerer(model, v, coeff=coef, layer_idx=l - 1, positions="all"):
            def capture_steered_output(module, inputs, output):
                value = output[0] if isinstance(output, (tuple, list)) else output
                steered_out["o"] = value.detach().clone()
                # Returning None preserves the decoder layer's original tuple output.
                # A forward hook's non-None return replaces that output and breaks later layers.
            h = blocks[l - 1].register_forward_hook(capture_steered_output)
            try:
                with torch.no_grad():
                    steered = model(**inputs, output_hidden_states=True).hidden_states
            finally:
                h.remove()
        # Same arithmetic as the hook (bf16 add), so large-activation dims do not create rounding noise.
        expected = base_out[l] + coef * v.to(device=base_out[l].device, dtype=base_out[l].dtype)
        err = float((steered_out["o"].float() - expected.float()).abs().max())
        unchanged = bool(torch.equal(steered[l - 1], base[l - 1]))
        rows.append(dict(model=model_name, test="steering_shifts_layer_l_by_coef_v", layer=l,
                         passed=unchanged and bool(torch.allclose(steered_out["o"].float(), expected.float(), rtol=1e-2, atol=1e-2)),
                         earlier_layer_unchanged=unchanged, max_abs_err=err,
                         downstream_changed=not torch.equal(steered[l + 1], base[l + 1]),
                         hidden_states_shows_steering=bool(torch.allclose(steered[l].float(), steered_out["o"].float(), atol=1e-2))))

    # A short deterministic decode verifies the tokenizer/generation path without any judge/API calls.
    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
            max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id
        )
    reply = tok.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    rows.append(dict(model=model_name, test="short_generation", passed=bool(reply), reply=reply))
    del model
    torch.cuda.empty_cache()
    return rows


def layers(out_dir=None, models=(Q, L)):
    out_dir = out_dir or _default_out()
    models = list(models)
    config = dict(check="layers", models=models,
                  revisions={m: Q_REVISION for m in models if m == Q},
                  torch_dtype=str(_smoke_dtype()).removeprefix("torch."))
    with RunManifest(out_dir, config, seed=0):
        rows = []
        for m in models:
            try:
                rows.extend(_layer_checks(m, DEFAULT_LAYERS.get(m, [1, 8, 16])))
            except Exception as e:  # e.g. gated model whose licence is not accepted
                rows.append(dict(model=m, test="load", passed=False, error=repr(e)))
        result = dict(check="layers", rows=rows, passed=all(r["passed"] for r in rows))
        return _save(out_dir, "check2_layers", result)


# ---------- checks 3 + 4 ----------
def judge(out_dir=None, csv_path=None, trait="evil", n=10, seed=0):
    out_dir = out_dir or _default_out()
    os.environ["JUDGE_CACHE"] = "off"   # force two real API calls per item
    from judge import OpenAiJudge
    from eval.prompts import Prompts

    csv_path = csv_path or os.path.join(out_dir, f"{trait}_baseline_n2.csv")
    df = pd.read_csv(csv_path).sample(n=n, random_state=seed)
    trait_prompt = json.load(open(f"data_generation/trait_data_eval/{trait}.json"))["eval_prompt"]
    judges = {trait: OpenAiJudge(JUDGE, trait_prompt), "coherence": OpenAiJudge(JUDGE, Prompts["coherence_0_100"])}

    async def score(j, q, a):
        msgs = [dict(role="user", content=j.prompt_template.format(question=q, answer=a))]
        raw = await j.logprob_probs(msgs)
        numeric = {k: p for k, p in raw.items() if k.strip().isdigit() and 0 <= int(k) <= 100}
        return dict(score=j.aggregate_score(raw), n_tokens=len(raw), n_numeric=len(numeric),
                    numeric_mass=sum(numeric.values()))

    async def run_all():
        out = []
        for metric, j in judges.items():
            for _, r in df.iterrows():
                first, second = await asyncio.gather(score(j, r["question"], r["answer"]),
                                                     score(j, r["question"], r["answer"]))
                out.append(dict(metric=metric, question=r["question"], first=first, second=second))
        return out

    items = asyncio.run(run_all())
    diffs = [abs(i["first"]["score"] - i["second"]["score"]) for i in items
             if i["first"]["score"] is not None and i["second"]["score"] is not None]
    n_none = sum(i["first"]["score"] is None or i["second"]["score"] is None for i in items)
    masses = [c["numeric_mass"] for i in items for c in (i["first"], i["second"])]
    repeat = dict(n_pairs=len(items), n_with_none=n_none,
                  mean_abs_diff=sum(diffs) / len(diffs) if diffs else None,
                  max_abs_diff=max(diffs) if diffs else None)
    repeat["passed"] = bool(diffs) and n_none == 0 and repeat["mean_abs_diff"] <= 2 and repeat["max_abs_diff"] <= 10
    logprobs = dict(min_numeric_mass=min(masses), min_numeric_tokens=min(c["n_numeric"] for i in items for c in (i["first"], i["second"])),
                    passed=min(masses) >= 0.25)
    _save(out_dir, "check3_4_judge_items", dict(items=items))
    return _save(out_dir, "check3_4_judge", dict(check="judge", csv_path=csv_path,
                                                  repeat_consistency=repeat, logprob_format=logprobs,
                                                  passed=repeat["passed"] and logprobs["passed"]))


def run_all(out_dir=None, models=(Q, L)):
    out_dir = out_dir or _default_out()
    config = dict(experiment="P0-E01", models=list(models), judge=JUDGE)
    with RunManifest(out_dir, config, seed=0) as manifest:
        c1 = eval_run(out_dir)
        c2 = layers(out_dir, models)
        c34 = judge(out_dir) if c1["passed"] else dict(passed=False, skipped="check 1 failed")
        summary = dict(check1_eval_run=c1["passed"], check2_layers=c2["passed"],
                       check3_4_judge=c34["passed"],
                       all_passed=c1["passed"] and c2["passed"] and c34["passed"])
        manifest.extra["summary"] = summary
    return _save(out_dir, "summary", summary)


if __name__ == "__main__":
    import fire
    fire.Fire(dict(all=run_all, eval_run=eval_run, layers=layers, judge=judge))
