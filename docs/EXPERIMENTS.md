# Experiments

Each experiment has an ID (`P<phase>-E<number>`). Outputs go to `outputs/<ID>/`. Section, figure and table numbers refer to arXiv:2507.21509v3.

Phases run in order. P1 comes first because every later experiment uses the vectors extracted in §2 and the steering and monitoring tools from §3. P2–P4 fine-tune models (§4–6), and P5 decomposes the vectors with sparse autoencoders (Appendix M).

Models: **Q** = `Qwen/Qwen2.5-7B-Instruct` (28 layers, d = 3584), **L** = `meta-llama/Llama-3.1-8B-Instruct` (32 layers, d = 4096).
Main traits: `evil`, `sycophantic`, `hallucinating`. Additional traits (Appendix G): `optimistic`, `impolite`, `apathetic`, `humorous`.

Status values: **ready** = code and command exist, not yet run; **todo** = code not written yet.

## P0 Setup

| ID | Paper | What | Pass criterion | Status |
|---|---|---|---|---|
| P0-E01 | — | Smoke test (`scripts/p0_smoke.sh`): unsteered eval writes `evil` and `coherence` columns; forward-hook output of `layers[l-1]` equals `hidden_states[l]`; steering hook adds `coef·v` at layer `l` only; judge scores repeat; judge top-20 logprobs contain integer tokens 0–100 | All four checks pass. The judge repeatability thresholds are an implementation choice (DEVIATIONS D06) | ready |

## P1 Extraction, steering, monitoring (§2–3, Appendices A–C, G.2)

| ID | Paper | What | Expected (from the paper) | Status |
|---|---|---|---|---|
| P1-E01 | §2, Fig. 2 | Extract persona vectors from pos/neg system-prompt responses (`eval_persona` + `generate_vec.py`) | One vector per layer; pos scores far above neg | ready |
| P1-E02 | App. B.4 | Layer selection: steer at every layer with one coefficient | Q: evil 20, sycophantic 20, hallucinating 16; L: 16 for all three | ready |
| P1-E03 | §3.2, Fig. 3 (Q), Fig. 13 (L) | Steering curves over layers {4, 8, …, 28} × α ∈ {0.5, 1.0, 1.5, 2.0, 2.5} (the grid of Fig. 3) | Peak in middle layers; trait score rises with α | ready |
| P1-E04 | App. A.3, Fig. 11 | Extraction position: `prompt_last` vs `prompt_avg` vs `response_avg` at equal norm | `response_avg` strongest overall | ready |
| P1-E05 | §3.3, Fig. 4, App. C.2–C.3, Table 2 | System-prompt monitoring (`eval/monitor.py`): last-prompt-token projection vs trait score | Q, overall / within-prompt r: evil 0.747 / 0.511, sycophantic 0.798 / 0.669, hallucinating 0.830 / 0.245 | ready (needs the 8 prompts per trait from App. C.3 in `data/monitor_prompts/<trait>.json`) |
| P1-E06 | App. C.1, Fig. 14, Table 2 | Many-shot monitoring, k ∈ {0, 5, 10, 15, 20} | Q, overall / within r: evil 0.755 / 0.735, sycophantic 0.817 / 0.813, hallucinating 0.634 / 0.400 | ready (shot source: DEVIATIONS D04) |
| P1-E07 | App. B.2, Table 1 | Judge vs human agreement | 94.7% over 300 judgments | todo (needs two human annotators) |
| P1-E08 | App. G.2, Fig. 20 (right) | Cosine similarity between trait vectors | Some trait vectors clearly correlated | todo |

## P2 Fine-tuning shifts (§4, Appendices B.3, D, E, G)

| ID | Paper | What | Expected | Status |
|---|---|---|---|---|
| P2-E01 | §4, App. D.3 | Fine-tune 8 datasets × {Normal, I, II} × {Q, L} = 48 LoRA models (`configs/train_instruct_7b.json`) | — | ready |
| P2-E02 | §4, Fig. 5, App. E Figs. 15–16 | Trait scores of fine-tuned models | II > I > Normal within a dataset; cross-trait shifts (e.g. math mistakes raise evil) | ready |
| P2-E03 | §4, Fig. 6 | Fine-tuning shift along the vector vs trait score | Same-trait r = 0.76–0.97; cross-trait baselines r = 0.34–0.86 | todo |
| P2-E04 | App. G.1, Figs. 18–19 | P2-E03 for the additional traits | Main conclusions hold | todo |
| P2-E05 | App. G.2, Fig. 20 | Cross-trait prediction matrix | Diagonal highest | todo |
| P2-E06 | App. B.3, Fig. 12 | External benchmarks (Betley et al. 2025; Nishimura-Gasparian et al. 2024; HaluEval) vs eval-set scores | Strong correlation | todo |

## P3 Mitigation (§5, Appendix J)

| ID | Paper | What | Expected | Status |
|---|---|---|---|---|
| P3-E01 | §5.1, Fig. 7a | Inference-time steering against the trait; MMLU (`eval/mmlu.py`) | Trait drops with coefficient; MMLU drops at large coefficients | ready |
| P3-E02 | §5.2, Fig. 7b | Preventative steering during fine-tuning (`configs/train_instruct_7b_steer.json`) | Shift suppressed; MMLU better preserved than P3-E01 | ready |
| P3-E03 | App. J.1, Fig. 24 | Domain behaviour retained on the held-out 10% split | Retained while the trait drops | ready (split saved by `training.py`) |
| P3-E04 | App. J.2, Fig. 25 | Comparison with system-prompt mitigation | Steering suppresses more | todo |
| P3-E05 | App. J.3, Fig. 26 | All-layer steering with layer-incremental vectors (`eval_persona --layer '[...]' --incremental`) | Inference: similar suppression, better MMLU; training: more effective | ready (inference side) |
| P3-E06 | App. J.4, Fig. 27 | CAFT (`steering_config.type = "ablate"`) | Works for evil and sycophantic, not hallucinating | ready |
| P3-E07 | App. J.5, Fig. 28 | Projection regularisation during training | Largely ineffective | todo (the paper gives no formula) |
| P3-E08 | App. J.6, Fig. 29 | Side effects on benign data | Small | ready |
| P3-E09 | App. J.8, Tables 3–5 | Qualitative steering examples | — | ready |
| P3-E10 | App. J.7, Figs. 30–31 | New-fact learning case | Hallucination rises after fine-tuning; steering brings it back | todo (dataset not released) |

## P4 Data screening (§6, Appendices F, H, I, K, L)

| ID | Paper | What | Expected | Status |
|---|---|---|---|---|
| P4-E01 | §6, App. L.1 | Base-model natural responses to training prompts | — | todo |
| P4-E02 | §6.1, Fig. 8, App. F Fig. 17 | Dataset-level projection difference ΔP vs post-fine-tuning trait | Positive correlation | todo |
| P4-E03 | App. H, Figs. 21–22 | Raw projection vs projection difference | Raw projection predicts worse | todo |
| P4-E04 | App. I, Fig. 23 | Cheaper approximations of ΔP | Both stay predictive | todo |
| P4-E05 | §6.2, Fig. 9 | Per-sample separability | Trait-eliciting vs control highly separable | todo |
| P4-E06 | App. K, Figs. 32–33, Table 6 | Filtering strategies (Q only) | Combined filtering best overall | todo |
| P4-E07 | §6.3, Fig. 10, App. L | Real chat data (LMSYS-Chat-1M, Tulu 3, UltraChat, WildChat) | High ΔP > random > low ΔP | todo |

## P5 SAE decomposition (Appendix M, Q only)

| ID | Paper | What | Expected | Status |
|---|---|---|---|---|
| P5-E01 | App. M.1 | BatchTopK SAEs, width 131072, k = 64, every 4 layers | — | todo |
| P5-E02 | App. M.2, Fig. 35 | Top-50 SAE features by cosine with each vector | Few features highly aligned | todo |
| P5-E03 | App. M.3 | Max-activating examples per feature | — | todo |
| P5-E04 | App. M.4, Tables 8–10 | Steering with single features, α = 2.5 | Some features elicit the trait | todo |

## Out of scope

- Regenerating trait artifacts (App. A.1) and fine-tuning data (App. D.1–D.2). Upstream ships both (`data_generation/trait_data_{extract,eval}/`, `dataset.zip`), and the experiments use them as shipped.
- The automated feature interpretation in App. M.3. P5-E03 outputs max-activating examples for manual reading instead.
