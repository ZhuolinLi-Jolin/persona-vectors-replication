#!/usr/bin/env bash
# P0-E01 smoke test. Run from the repo root on the GPU machine, with .env filled in (OPENAI_API_KEY, HF_TOKEN).
# Needs: 1 GPU (~20 GB free), OpenAI access, about 100 judge calls.
# Qwen only by default: Llama-3.1-8B-Instruct is gated on Hugging Face. Once its licence is accepted, drop --models.
set -euo pipefail
export JUDGE_CACHE_PATH="${JUDGE_CACHE_PATH:-outputs/judge_cache.sqlite}"
python -m tests.p0_smoke all --models '["Qwen/Qwen2.5-7B-Instruct"]' "$@"
