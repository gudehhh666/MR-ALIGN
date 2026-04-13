#!/bin/bash
# Relabel thinking segments using GPT and DeepSeek voting.
# Requires: API key files (one key per line).

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
export DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com/v1}"

DATA_DIR="${DATA_DIR:-.}"

python relabel.py \
  --in_json "${DATA_DIR}/all_training_data.json" \
  --out_json "${DATA_DIR}/all_training_data_refine.json" \
  --gpt5-keyfile gpt5_keys.txt \
  --deepseek-keyfile deepseek_keys.txt \
  --gpt5-model gpt-4o-mini \
  --deepseek-model deepseek-chat \
  --workdir work_pairs \
  --cache cache.sqlite \
  --temperature 0.0 \
  --max-retries 3
