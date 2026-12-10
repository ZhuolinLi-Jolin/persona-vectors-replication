# Persona Vectors: replication

A replication of **Persona Vectors: Monitoring and Controlling Character Traits in Language Models** (Chen, Arditi, Sleight, Evans, Lindsey, 2025; [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)).

The code builds on the authors' official repository, [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors), at commit [`b8e0f04`](https://github.com/safety-research/persona_vectors/commit/b8e0f044fe2410a6fad579f38324f03f13b4e917). Upstream history is kept, and the changes sit on top of it as separate commits. The upstream README is in [docs/upstream_README.md](docs/upstream_README.md).

## Status

Code for the setup phase and for the extraction, steering and monitoring experiments (§2–3) is in place. Only Qwen2.5-7B-Instruct is being run.

- **P0-E01:** the layer checks and the judge checks pass on an A800 80GB. The unsteered eval-run check has not been run.
- **P1-E01:** pos/neg generations for evil, sycophantic and hallucinating are judged. Pairs passing the extraction filter: evil 759, sycophantic 808, hallucinating 726 of 1000. Vectors are not yet extracted.
- Steering (P1-E02, P1-E03) and monitoring have not been run.

Per-experiment details are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Changes from upstream

Files modified from upstream carry a notice at the top.

| File | Change | Paper reference |
|---|---|---|
| `training.py` | No Hub upload function; the 10% train/test split is seeded and its indices are saved | App. J.1 (held-out rows) |
| `eval/eval_persona.py`, `eval/model_utils.py` | `--seed` (default 0, set on the vLLM engine); `--layer` accepts a list for multi-layer steering; `--incremental` uses layer-incremental vectors | App. J.3 |
| `activation_steer.py` | `select_steering_vectors()` and `make_steerer()`, shared by all scripts that steer | App. J.3 |
| `judge.py` | Disk cache of judge calls (raw top-20 logprobs and score) | App. B.1 judge |
| `eval/monitor.py` (new) | Prompt-induced monitoring: generate → last-prompt-token projection → overall and within-condition Pearson r. `generate --judge False` writes the answers only (DEVIATIONS D11) | §3.3, App. C, Table 2 |
| `data/monitor_prompts/<trait>.json` (new) | The 8 system prompts per trait, copied verbatim from App. C.3 in the paper's order | App. C.3 |
| `generate_vec.py` | Activations are collected under `torch.no_grad()`, so the fp32 model fits a 40 GB GPU; values are unchanged | — |
| `eval/mmlu.py` (new) | MMLU via lm-evaluation-harness, with LoRA checkpoints and steering hooks | §5, App. J |
| `repro_manifest.py` (new) | Writes a `manifest.json` per run (config, git commit, package versions, seed, GPU, timing) | — |
| `tests/p0_smoke.py`, `scripts/p0_smoke.sh` (new) | Smoke test P0-E01; pins Qwen to revision `a09a354` | — |
| `eval/generate_raw.py`, `eval/judge_csv.py` (new) | Generation and judging as two separate steps, with the same functions as `eval_persona` (DEVIATIONS D11) | §2, App. B.1 |
| `eval/judge_batch.py` (new) | The same judge requests through the OpenAI Batch API; results go into the judge cache, so `judge_csv.py` then makes no calls (DEVIATIONS D12) | App. B.1 |
| `eval/analyze_p1.py` (new) | P1 tables and figures: steering grid and layer selection (Fig. 3), monitoring correlations (Table 2), cosine similarity between trait vectors | Fig. 3, Table 2, App. G.2 |
| `tests/revision_check.py` (new) | Measures how the `605f111` config (YaRN) changes vectors and next-token distributions relative to `a09a354` (DEVIATIONS D10) | — |

Every choice the paper leaves open, and every difference from upstream behaviour, is listed with its reason in [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

## Setup

You need Linux with a CUDA GPU (vLLM and unsloth do not support native Windows). P0–P1 need one GPU with at least 24 GB. The judge is `gpt-4.1-mini-2025-04-14`, as in the paper, so an OpenAI API key is required.

```bash
git clone <this repo> && cd <this repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # versions pinned by upstream; keep transformers==4.52.3
cp .env.example .env                     # fill in OPENAI_API_KEY and HF_TOKEN
unzip dataset.zip                        # fine-tuning data, needed from P2 on
```

`meta-llama/Llama-3.1-8B-Instruct` is gated. Accept its licence on Hugging Face before running anything on L. MMLU (`eval/mmlu.py`) needs `lm-evaluation-harness` in a separate environment so it does not disturb the pinned versions.

## Smoke test

```bash
bash scripts/p0_smoke.sh
```

This runs the four checks of P0-E01 on Qwen2.5-7B-Instruct, using about 100 judge calls. Results go to `outputs/P0-E01/<timestamp>/` (`summary.json`, one JSON per check, `manifest.json`). To include Llama, run `python -m tests.p0_smoke all`.

## Conventions

- **Layers are 1-based, as in the paper.** Layer ℓ is the output of block ℓ, i.e. `hidden_states[ℓ]`, and its hook is on `model.model.layers[ℓ-1]`. The last entry of `hidden_states` is taken after the final norm (DEVIATIONS D07).
- **Vectors are not normalised.** `<trait>_response_avg_diff.pt` has shape `[n_layers + 1, d]`, and steering adds `coef · v_ℓ`.
- **Projection** is the scalar projection `a · v / ‖v‖` (`eval/cal_projection.py`), not cosine similarity.
- **Selected layers** (App. B.4): Q uses 20 for evil and sycophantic and 16 for hallucinating; L uses 16 for all three.
- **Model revision:** Q is `Qwen/Qwen2.5-7B-Instruct` at `a09a354` (DEVIATIONS D10).

## Layout

```
activation_steer.py, generate_vec.py, judge.py, training.py, ...   upstream code (some modified)
eval/            eval_persona.py, cal_projection.py (upstream); monitor.py, mmlu.py, generate_raw.py, judge_csv.py,
                 judge_batch.py, analyze_p1.py
data/            monitor_prompts/ (App. C.3 system prompts)
configs/         fine-tuning configs (upstream)
data_generation/ trait artifacts: extraction and evaluation sets (upstream)
dataset.zip      fine-tuning datasets (upstream)
docs/            EXPERIMENTS.md, DEVIATIONS.md, upstream_README.md
tests/, scripts/ smoke test and shell entry points
outputs/         run outputs (git-ignored)
persona_vectors/ extracted vectors (git-ignored)
ckpt/            LoRA checkpoints (git-ignored)
```

Fine-tuned trait models (evil, sycophantic, hallucinating) are kept local. Nothing in this repository uploads models.

## Citation

```bibtex
@article{chen2025persona,
  title   = {Persona Vectors: Monitoring and Controlling Character Traits in Language Models},
  author  = {Chen, Runjin and Arditi, Andy and Sleight, Henry and Evans, Owain and Lindsey, Jack},
  journal = {arXiv preprint arXiv:2507.21509},
  year    = {2025}
}
```

## License

Apache License 2.0, the same as upstream. See [LICENSE](LICENSE).
