#!/bin/bash
# Run label reliability analysis.
# Requires: sentence-transformers model (e.g., BAAI/bge-m3).

DATA_DIR="${DATA_DIR:-.}"
MODEL="${MODEL:-BAAI/bge-m3}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python label_reliability.py \
  --data "${DATA_DIR}/global_space.jsonl" \
  --model "${MODEL}" \
  --cv 5 \
  --out reliability_out

python label_reliability.py \
  --data "${DATA_DIR}/global_space.jsonl" \
  --model "${MODEL}" \
  --cv 5 \
  --do_mmd \
  --out reliability_out_mmd
