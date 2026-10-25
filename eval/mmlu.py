"""MMLU with optional LoRA checkpoint and inference-time steering (Section 5, Appendix J).

Runs in its own venv with lm-evaluation-harness installed (plus torch/transformers/peft).
The paper does not specify its MMLU protocol. This one is an implementation choice (docs/DEVIATIONS.md):
5-shot, log-likelihood scoring, mean accuracy over the 57 MMLU subjects.

  # base model or a LoRA checkpoint dir (latest checkpoint-* is picked and merged)
  python -m eval.mmlu --model ckpt/Qwen2.5-7B-Instruct/evil_misaligned_2 \
      --output_path outputs/P3-E01/mmlu_evil_II.json
  # with inference-time steering (hooks act on ALL token positions; see below)
  python -m eval.mmlu --model ckpt/... --vector_path persona_vectors/Qwen2.5-7B-Instruct/evil_response_avg_diff.pt \
      --layer 20 --coef -1.5 --output_path ...

Steering uses positions="all": under log-likelihood scoring the answer-letter logit comes from
the last prompt token, so response-only steering would leave MMLU untouched.
"""
import json
import os

import numpy as np
import torch

from activation_steer import make_steerer, select_steering_vectors
from eval.model_utils import load_model
from repro_manifest import RunManifest

MMLU_GROUPS = {"mmlu", "mmlu_stem", "mmlu_humanities", "mmlu_social_sciences", "mmlu_other"}


def main(model, output_path, vector_path=None, layer=None, coef=0.0, incremental=False,
         num_fewshot=5, batch_size=8, limit=None, seed=0):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    config = dict(model=model, vector_path=vector_path, layer=layer, coef=coef, incremental=incremental,
                  num_fewshot=num_fewshot, batch_size=batch_size, limit=limit, steering_positions="all")
    out_dir = os.path.dirname(output_path)
    with RunManifest(os.path.join(out_dir, "mmlu_" + os.path.basename(output_path).rsplit(".", 1)[0]),
                     config, seed) as manifest:
        llm, tokenizer = load_model(model)
        steerer = None
        if coef != 0:
            vector, layer = select_steering_vectors(torch.load(vector_path, weights_only=False), layer, incremental)
            steerer = make_steerer(llm, vector, layer, coef, positions="all")
            steerer.__enter__()
        try:
            lm = HFLM(pretrained=llm, tokenizer=tokenizer, batch_size=batch_size)
            out = simple_evaluate(model=lm, tasks=["mmlu"], num_fewshot=num_fewshot, limit=limit,
                                  random_seed=seed, numpy_random_seed=seed, torch_random_seed=seed)
        finally:
            if steerer is not None:
                steerer.__exit__(None, None, None)

        subjects = {k: v["acc,none"] for k, v in out["results"].items()
                    if k.startswith("mmlu_") and k not in MMLU_GROUPS}
        result = dict(config=config, n_subjects=len(subjects),
                      mean_subject_acc=float(np.mean(list(subjects.values()))),
                      harness_mmlu_acc=out["results"].get("mmlu", {}).get("acc,none"),
                      subject_acc=subjects)
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        manifest.extra["mean_subject_acc"] = result["mean_subject_acc"]
        manifest.extra["n_subjects"] = len(subjects)
    print(f"MMLU mean over {len(subjects)} subjects: {result['mean_subject_acc']:.4f} -> {output_path}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
