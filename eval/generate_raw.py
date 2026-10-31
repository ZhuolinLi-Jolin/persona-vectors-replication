"""Generation half of eval_persona.main, without the judge: same questions, system prompts,
sampling, steering and seeding, but writes only question, prompt, answer, question_id.
Score the output later with eval/judge_csv.py (which drops the `_raw` suffix).

    python -m eval.generate_raw --trait sycophantic --persona_instruction_type pos \
        --output_path eval_persona_extract/Qwen2.5-7B-Instruct/sycophantic_pos_instruct_raw.csv
    python -m eval.generate_raw --trait evil --version eval --coef 2.0 --layer 20 \
        --vector_path persona_vectors/Qwen2.5-7B-Instruct/evil_response_avg_diff.pt \
        --output_path eval_persona_eval/Qwen2.5-7B-Instruct/evil_steer_response_layer20_coef2.0_raw.csv
"""
import os

# eval_persona imports judge.py, which builds an OpenAI client and checks credentials at import
# time. No judge call is made here, so placeholders are enough when no .env is present.
os.environ.setdefault("OPENAI_API_KEY", "unused-no-judge-calls")
os.environ.setdefault("HF_TOKEN", "unused")

import pandas as pd
import torch

from eval.eval_persona import (load_model, load_persona_questions, load_vllm_model, sample,
                               sample_steering, select_steering_vectors, set_seed)


def main(trait, output_path, model="Qwen/Qwen2.5-7B-Instruct", coef=0, vector_path=None, layer=None,
         steering_type="response", max_tokens=1000, n_per_question=10, persona_instruction_type=None,
         assistant_name=None, version="extract", overwrite=False, seed=0, incremental=False):
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite to replace it")
    set_seed(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temperature = 0.0 if n_per_question == 1 else 1.0
    if coef != 0:
        llm, tokenizer = load_model(model)
        lora_path = None
        vector, layer = select_steering_vectors(torch.load(vector_path, weights_only=False), layer, incremental)
    else:
        llm, tokenizer, lora_path = load_vllm_model(model, seed=seed)
    questions = load_persona_questions(trait, temperature=temperature, persona_instructions_type=persona_instruction_type,
                                       assistant_name=assistant_name, version=version)

    # Same prompt order as eval_persona.eval_batched: question by question, n_per_question each.
    paraphrases, conversations, ids = [], [], []
    for question in questions:
        p, c = question.get_input(n_per_question)
        paraphrases += p
        conversations += c
        ids += [question.id] * len(p)
    print(f"Generating {len(conversations)} responses (judge disabled)")
    if coef != 0:
        prompts, answers = sample_steering(llm, tokenizer, conversations, vector, layer, coef, temperature=temperature,
                                           max_tokens=max_tokens, steering_type=steering_type)
    else:
        prompts, answers = sample(llm, tokenizer, conversations, temperature=temperature, max_tokens=max_tokens,
                                  lora_path=lora_path)
    pd.DataFrame(dict(question=paraphrases, prompt=prompts, answer=answers, question_id=ids)).to_csv(output_path, index=False)
    print(f"Wrote {len(answers)} unscored generations to {output_path}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
