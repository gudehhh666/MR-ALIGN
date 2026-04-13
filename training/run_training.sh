#!/bin/bash
# MR-ALIGN KTO Training Launch Script
#
# Prerequisites:
#   1. Install LLaMA-Factory: pip install -e LLaMA-Factory/
#   2. Install mr_align: pip install -e /path/to/MR-ALIGN/ (or add to PYTHONPATH)
#   3. Patch KTO trainer: copy training/kto_trainer.py to
#      LLaMA-Factory/src/llamafactory/train/kto/trainer.py
#   4. Prepare data in DATA_DIR

export DATA_DIR="${DATA_DIR:-./data}"
export DATA_FLAG="${DATA_FLAG:-ALL_NO_OOD}"

export KTO_LOG_BOOL="${KTO_LOG_BOOL:-False}"
export KTO_EM="${KTO_EM:-True}"
export KTO_AVG="${KTO_AVG:-True}"
export KTO_SINGLE_LABEL="${KTO_SINGLE_LABEL:-False}"

# Launch training via LLaMA-Factory CLI
llamafactory-cli train your_config.yaml
