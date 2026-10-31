"""Judge generations through the OpenAI Batch API (half the price, results within 24 h).

The requests are exactly the ones OpenAiJudge.logprob_probs sends (same model, messages, max_tokens=1,
temperature=0, top-20 logprobs, seed 0), and the results go into the judge cache under the same keys.
After `collect`, eval/judge_csv.py finds every score in the cache and makes no API calls.

    # 1. one JSONL of requests for any number of CSVs; rows already in the cache are skipped
    python -m eval.judge_batch prepare --out_dir batches/steer1 \
        --inputs '["eval_persona_eval/Qwen2.5-7B-Instruct/evil_steer_response_layer20_coef2.0_raw.csv,evil,eval"]'
    # 2. upload and start the batch (writes batches/steer1/batch.json)
    python -m eval.judge_batch submit --out_dir batches/steer1
    # 3. check status; once completed, download the results into the judge cache
    python -m eval.judge_batch collect --out_dir batches/steer1
    # 4. write the scored CSVs (cache hits only)
    python -m eval.judge_csv --input_path <csv> --trait evil --version eval
"""
import json
import math
import os

import pandas as pd
from openai import OpenAI

from judge import JudgeCache, OpenAiJudge, get_judge_cache
from eval.prompts import Prompts

KIND = "top20_logprobs"
MAX_REQUESTS = 50000  # Batch API limit per file


def _body(model, messages):
    return dict(model=model, messages=messages, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20, seed=0)


def _judges(trait, version, judge_model):
    trait_prompt = json.load(open(f"data_generation/trait_data_{version}/{trait}.json"))["eval_prompt"]
    return {trait: OpenAiJudge(judge_model, trait_prompt), "coherence": OpenAiJudge(judge_model, Prompts["coherence_0_100"])}


def prepare(out_dir, inputs, judge_model="gpt-4.1-mini-2025-04-14"):
    """inputs: list of "csv_path,trait,version". Writes requests.jsonl with one line per uncached call."""
    cache = get_judge_cache()
    os.makedirs(out_dir, exist_ok=True)
    seen, lines, n_cached = set(), [], 0
    for spec in inputs:
        path, trait, version = spec.split(",")
        df = pd.read_csv(path, keep_default_na=False)
        for metric, judge in _judges(trait, version, judge_model).items():
            for q, a in zip(df["question"], df["answer"]):
                messages = [dict(role="user", content=judge.prompt_template.format(question=q, answer=a))]
                key, _ = JudgeCache.make_key(judge_model, KIND, messages)
                if key in seen:
                    continue
                seen.add(key)
                if cache is not None and cache.get(key) is not None:
                    n_cached += 1
                    continue
                lines.append(dict(custom_id=key, method="POST", url="/v1/chat/completions", body=_body(judge_model, messages)))
    if len(lines) > MAX_REQUESTS:
        raise ValueError(f"{len(lines)} requests exceed the Batch limit of {MAX_REQUESTS}; split the inputs")
    with open(f"{out_dir}/requests.jsonl", "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{len(lines)} requests written to {out_dir}/requests.jsonl ({n_cached} already cached)")


def submit(out_dir):
    state_path = f"{out_dir}/batch.json"
    if os.path.exists(state_path):
        raise FileExistsError(f"{state_path} exists; this directory was already submitted")
    client = OpenAI()
    upload = client.files.create(file=open(f"{out_dir}/requests.jsonl", "rb"), purpose="batch")
    batch = client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h")
    json.dump(dict(batch_id=batch.id, input_file_id=upload.id), open(state_path, "w"))
    print(f"submitted batch {batch.id} ({batch.status})")


def collect(out_dir):
    state = json.load(open(f"{out_dir}/batch.json"))
    client = OpenAI()
    batch = client.batches.retrieve(state["batch_id"])
    print(f"batch {batch.id}: {batch.status}, counts {batch.request_counts}")
    if batch.status != "completed":
        return
    requests = {}
    for line in open(f"{out_dir}/requests.jsonl", encoding="utf-8"):
        r = json.loads(line)
        requests[r["custom_id"]] = r["body"]
    cache = get_judge_cache()
    stored, empty, failed = 0, 0, 0
    if batch.output_file_id:
        text = client.files.content(batch.output_file_id).text
        open(f"{out_dir}/output.jsonl", "w", encoding="utf-8").write(text)
        for line in text.splitlines():
            r = json.loads(line)
            key, resp = r["custom_id"], r.get("response") or {}
            if resp.get("status_code") != 200:
                failed += 1
                continue
            try:
                top = resp["body"]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            except (KeyError, IndexError, TypeError):
                top = []
            # Same conversion as OpenAiJudge.logprob_probs: token -> probability
            raw = {t["token"]: float(math.exp(t["logprob"])) for t in top}
            if not raw:  # left uncached, as judge.py does, so judge_csv retries it with a normal call
                empty += 1
                continue
            body = requests[key]
            _, request = JudgeCache.make_key(body["model"], KIND, body["messages"])
            score = OpenAiJudge(body["model"], "")._aggregate_0_100_score(raw)
            cache.put(key, body["model"], KIND, request, raw, score)
            stored += 1
    if batch.error_file_id:
        open(f"{out_dir}/errors.jsonl", "w", encoding="utf-8").write(client.files.content(batch.error_file_id).text)
    print(f"stored {stored} results in the judge cache; {empty} empty, {failed} failed "
          f"(re-run judge_csv: it calls the API normally for anything not cached)")


if __name__ == "__main__":
    import fire
    fire.Fire(dict(prepare=prepare, submit=submit, collect=collect))
