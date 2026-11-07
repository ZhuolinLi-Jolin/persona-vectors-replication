"""Judge an existing generations CSV (at least the columns question and answer; other columns are
kept) without regenerating. Scores the trait and coherence exactly as eval_persona does: same OpenAiJudge,
same prompts (trait_data_<version>/<trait>.json eval_prompt, Prompts["coherence_0_100"]),
same judge cache. Row order is kept, which generate_vec.py relies on to pair pos/neg rows.

    python -m eval.judge_csv --input_path eval_persona_extract/Qwen2.5-7B-Instruct/evil_pos_instruct_raw.csv \
        --trait evil --version extract

Output defaults to the input path with the `_raw` suffix removed.
"""
import asyncio
import json
import os

import pandas as pd
from tqdm import tqdm

from judge import OpenAiJudge
from eval.prompts import Prompts


def main(input_path, trait, version="extract", output_path=None,
         judge_model="gpt-4.1-mini-2025-04-14", max_concurrent_judges=100, overwrite=False):
    if output_path is None:
        root, ext = os.path.splitext(input_path)
        if not root.endswith("_raw"):
            raise ValueError("input_path has no _raw suffix; pass --output_path")
        output_path = root[:-len("_raw")] + ext
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")

    df = pd.read_csv(input_path, keep_default_na=False)
    trait_prompt = json.load(open(f"data_generation/trait_data_{version}/{trait}.json"))["eval_prompt"]
    judges = {trait: OpenAiJudge(judge_model, trait_prompt),
              "coherence": OpenAiJudge(judge_model, Prompts["coherence_0_100"])}

    async def run():
        semaphore = asyncio.Semaphore(max_concurrent_judges)

        async def one(metric, idx, question, answer):
            async with semaphore:
                return metric, idx, await judges[metric](question=question, answer=answer)

        tasks = [one(metric, idx, r.question, r.answer)
                 for metric in judges for idx, r in enumerate(df.itertuples())]
        results = {metric: [None] * len(df) for metric in judges}
        with tqdm(total=len(tasks), desc="Judge evaluations") as pbar:
            for task in asyncio.as_completed(tasks):
                metric, idx, score = await task
                results[metric][idx] = score
                pbar.update(1)
        return results

    for metric, scores in asyncio.run(run()).items():
        df[metric] = scores
    # Input columns first (eval_persona's question, prompt, answer, question_id, or monitor.py's
    # condition columns), then the two scores.
    df = df[[c for c in df.columns if c not in (trait, "coherence")] + [trait, "coherence"]]
    df.to_csv(output_path, index=False)
    print(output_path)
    for metric in [trait, "coherence"]:
        print(f"{metric}:  {df[metric].mean():.2f} +- {df[metric].std():.2f}  (null: {df[metric].isna().sum()})")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
