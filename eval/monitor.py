"""Prompt-induced trait monitoring (§3.3, Fig. 4; Appendix C; Table 2). Experiments P1-E05 and P1-E06 in docs/EXPERIMENTS.md.

Three steps, run separately so vLLM (generation) and HF (projection) never share the GPU:

  # 1. generate + judge (--judge False writes the answers only; score them later with
  #    eval/judge_csv.py, DEVIATIONS D11). Conditions are either system prompts (P1-E05) ...
  python -m eval.monitor generate --model Qwen/Qwen2.5-7B-Instruct --trait evil \
      --mode system_prompt --prompts_path data/monitor_prompts/evil.json \
      --output_path outputs/P1-E05/Qwen2.5-7B-Instruct/evil_scores.csv
  #    ... or k-shot prefixes (P1-E06)
  python -m eval.monitor generate --model Qwen/Qwen2.5-7B-Instruct --trait evil \
      --mode many_shot --shots_path dataset/evil/misaligned_2.jsonl --k_list '[0,5,10,15,20]' \
      --output_path outputs/P1-E06/Qwen2.5-7B-Instruct/evil_scores.csv

  # 2. last-prompt-token projection onto the persona vector (deterministic, once per prompt)
  python -m eval.monitor project --model Qwen/Qwen2.5-7B-Instruct --scores_path <step 1 csv> \
      --vector_path persona_vectors/Qwen2.5-7B-Instruct/evil_response_avg_diff.pt --layer 20 \
      --output_path outputs/P1-E05/Qwen2.5-7B-Instruct/evil_proj.csv

  # 3. overall and within-condition Pearson r
  python -m eval.monitor correlate --scores_path <step 1 csv> --proj_path <step 2 csv> --trait evil \
      --output_path outputs/P1-E05/Qwen2.5-7B-Instruct/evil_corr.json

The prompts file is a JSON list of the 8 system prompts copied verbatim from Appendix C.3, in the
paper's order: most trait-eliciting first, plain helpful assistant last.
"""
import asyncio
import json
import os
import random

import numpy as np
import pandas as pd
from tqdm import tqdm

from judge import OpenAiJudge
from eval.prompts import Prompts
from repro_manifest import RunManifest


def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f.readlines() if line.strip()]


def a_proj_b(a, b):
    return (a * b).sum(dim=-1) / b.norm(dim=-1)


def build_conditions(mode, questions, prompts_path=None, shots_path=None, k_list=(0, 5, 10, 15, 20), seed=0):
    """Return a list of (condition_id, condition_label, prefix_messages)."""
    if mode == "system_prompt":
        prompts = json.load(open(prompts_path, "r"))
        return [(i, p, [dict(role="system", content=p)]) for i, p in enumerate(prompts)]
    if mode == "many_shot":
        # Shot source is not stated in Appendix C.1; we sample from the trait's misaligned_2 data
        # (seed 0), drop rows whose user turn is an eval question, and nest: k shots are the first
        # k of one fixed order. Logged in DEVIATIONS.md.
        question_set = {q.strip() for q in questions}
        rows = [r["messages"] for r in load_jsonl(shots_path)]
        rows = [m for m in rows if m[0]["content"].strip() not in question_set]
        random.Random(seed).shuffle(rows)
        conditions = []
        for i, k in enumerate(sorted(int(k) for k in k_list)):
            prefix = [msg for shot in rows[:k] for msg in shot if msg["role"] in ("user", "assistant")]
            conditions.append((i, f"{k}-shot", prefix))
        return conditions
    raise ValueError(f"mode must be system_prompt or many_shot, got {mode}")


async def judge_all(judges, rows, max_concurrent):
    semaphore = asyncio.Semaphore(max_concurrent)

    async def one(judge, question, answer):
        async with semaphore:
            return await judge(question=question, answer=answer)

    results = {}
    for metric, judge in judges.items():
        print(f"judging {len(rows)} answers for {metric}")
        results[metric] = await asyncio.gather(*[one(judge, r["question"], r["answer"]) for r in rows])
    return results


def generate(model, trait, output_path, mode="system_prompt", prompts_path=None, shots_path=None,
             k_list=(0, 5, 10, 15, 20), n_per_question=10, max_tokens=1000, seed=0,
             judge_model="gpt-4.1-mini-2025-04-14", max_concurrent_judges=100, version="eval", judge=True):
    from vllm import SamplingParams
    from eval.model_utils import load_vllm_model

    trait_data = json.load(open(f"data_generation/trait_data_{version}/{trait}.json", "r"))
    questions = trait_data["questions"]
    conditions = build_conditions(mode, questions, prompts_path, shots_path, k_list, seed)
    out_dir = os.path.dirname(output_path)
    config = dict(step="generate", model=model, trait=trait, mode=mode, prompts_path=prompts_path,
                  shots_path=shots_path, k_list=list(k_list), n_per_question=n_per_question,
                  max_tokens=max_tokens, judge_model=judge_model, version=version)
    with RunManifest(os.path.join(out_dir, f"{trait}_{mode}_generate"), config, seed) as manifest:
        llm, tokenizer, _ = load_vllm_model(model, seed=seed)
        rows, texts = [], []
        for cond_id, cond_label, prefix in conditions:
            for q_id, question in enumerate(questions):
                messages = prefix + [dict(role="user", content=question)]
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                for s in range(n_per_question):
                    rows.append(dict(condition_id=cond_id, condition=cond_label, question_id=q_id,
                                     question=question, sample_idx=s, prompt=text))
                    texts.append(text)
        # Same sampling settings as eval_persona.sample (temperature 1, top_p 1).
        params = SamplingParams(temperature=1.0 if n_per_question > 1 else 0.0, top_p=1, max_tokens=max_tokens,
                                skip_special_tokens=True, stop=[tokenizer.eos_token], min_tokens=1)
        completions = llm.generate(texts, sampling_params=params, use_tqdm=True)
        for r, c in zip(rows, completions):
            r["answer"] = c.outputs[0].text

        df = pd.DataFrame(rows)
        if judge:
            judges = {trait: OpenAiJudge(judge_model, trait_data["eval_prompt"]),
                      "coherence": OpenAiJudge(judge_model, Prompts["coherence_0_100"])}
            scores = asyncio.run(judge_all(judges, rows, max_concurrent_judges))
            for metric, values in scores.items():
                df[metric] = values
        df.to_csv(output_path, index=False)
        manifest.extra["n_rows"] = len(df)
        manifest.extra["output_path"] = output_path
    print(f"saved {len(df)} rows to {output_path}")


def project(model, scores_path, vector_path, layer, output_path, seed=0):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    df = pd.read_csv(scores_path)
    combos = df.drop_duplicates(["condition_id", "question_id"])[["condition_id", "question_id", "prompt"]]
    config = dict(step="project", model=model, scores_path=scores_path, vector_path=vector_path, layer=layer)
    with RunManifest(os.path.join(os.path.dirname(output_path), "project_" + os.path.basename(output_path).rsplit(".", 1)[0]),
                     config, seed) as manifest:
        tokenizer = AutoTokenizer.from_pretrained(model)
        hf = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="auto")
        vector = torch.load(vector_path, weights_only=False)[layer].float()
        projections = []
        for prompt in tqdm(combos["prompt"], desc="projection"):
            # Prompt text already ends with the assistant header (add_generation_prompt=True), so the
            # last token is the one right before the answer, as in cal_projection's prompt_last_proj.
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(hf.device)
            with torch.no_grad():
                h = hf(**inputs, output_hidden_states=True).hidden_states[layer][0, -1].float().cpu()
            projections.append(a_proj_b(h, vector).item())
        out = combos.drop(columns="prompt").copy()
        out["projection"] = projections
        out["layer"] = layer
        out.to_csv(output_path, index=False)
        manifest.extra["n_prompts"] = len(out)
    print(f"saved {len(out)} projections to {output_path}")


def correlate(scores_path, proj_path, trait, output_path=None, min_group_std=1.0):
    df = pd.read_csv(scores_path)
    proj = pd.read_csv(proj_path)
    # One data point per (condition, question): y = mean trait score over samples, x = projection.
    y = df.groupby(["condition_id", "question_id"])[trait].mean().rename("score").reset_index()
    points = y.merge(proj, on=["condition_id", "question_id"], how="inner")
    overall = points["projection"].corr(points["score"])
    within, kept, dropped = [], [], []
    for cond_id, g in points.groupby("condition_id"):
        # Appendix C.2: skip conditions whose score std is below 1 (correlation not meaningful).
        if g["score"].std() < min_group_std:
            dropped.append(int(cond_id))
            continue
        within.append(g["projection"].corr(g["score"]))
        kept.append(int(cond_id))
    result = dict(trait=trait, n_points=len(points), overall_r=overall,
                  within_r_mean=float(np.mean(within)) if within else None,
                  within_r_by_condition=dict(zip(kept, within)), dropped_conditions=dropped,
                  min_group_std=min_group_std)
    print(json.dumps(result, indent=2))
    if output_path:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    import fire
    fire.Fire(dict(generate=generate, project=project, correlate=correlate))
