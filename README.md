# MR-Align: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models

[![arXiv](https://img.shields.io/badge/arXiv-2510.24794-b31b1b.svg)](https://arxiv.org/abs/2510.24794)
[![GitHub Stars](https://img.shields.io/github/stars/gudehhh666/MR-ALIGN?style=social)](https://github.com/gudehhh666/MR-ALIGN/stargazers)

**[ACL 2026 Findings]** Official repository for *MR-Align: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models*.

## Overview

![method](figures/method.png)

Large reasoning models (LRMs) excel at complex reasoning, yet gains on evidence-dependent factual questions remain limited. We attribute part of this gap to a **reasoning–answer hit** phenomenon: the model may surface correct facts during its thinking process but **fails to carry them into the final answer**, hurting factual fidelity.

**MR-ALIGN** is a **meta-reasoning informed alignment** framework that improves factuality **without external verifiers**. It tracks **state transition probabilities** along the reasoning trajectory and builds a **transition-aware implicit reward** that strengthens helpful thinking patterns and weakens harmful ones at the level of **atomic thinking segments**. This re-weighting turns token-level signals into **probability-aware segment scores**, encouraging reasoning trajectories that better support factual correctness.

## Repository Structure

```
MR-ALIGN/
├── mr_align/                  # Core library
│   ├── space.py               # Markov reasoning space & soft EM
│   ├── advantage.py           # Transition advantage computation
│   ├── construct.py           # Entry point: build spaces from data
│   └── visualization.py       # Heatmap & figure plotting
├── data_processing/           # Data preparation tools
│   ├── single_label_converter.py   # Multi-label → single-label
│   ├── relabel.py             # GPT/DeepSeek voting relabeler
│   └── relabel.sh             # Launch script
├── analysis/                  # Label quality analysis
│   ├── label_reliability.py   # Embedding-based reliability
│   ├── label_reasonableness.py
│   ├── individual_analysis.py
│   ├── simple_analysis.py
│   └── run_analysis.sh
├── training/                  # Training integration
│   ├── kto_trainer.py         # Patched KTO trainer for LLaMA-Factory
│   └── run_training.sh
└── scripts/
    └── upload_to_hf.py        # Upload data to HuggingFace
```

## Installation

```bash
git clone https://github.com/gudehhh666/MR-ALIGN.git
cd MR-ALIGN
pip install -r requirements.txt
```

For training, you also need [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory):

```bash
pip install -e LLaMA-Factory/
```

## Data Preparation

### Download from HuggingFace

```bash
# TODO: replace with actual repo id after upload
huggingface-cli download your-org/mr-align-data --local-dir data/
```

### Upload your own data

```bash
python scripts/upload_to_hf.py \
  --repo_id your-org/mr-align-data \
  --data_dir /path/to/local/data \
  --token $HF_TOKEN
```

### Expected data layout

```
data/
├── nq_open_train/
│   ├── thinking_true_no_thinking_false_annotation_convert_good.json
│   ├── thinking_true_no_thinking_false_annotation_convert_bad.json
│   ├── thinking_false_no_thinking_true_annotation_convert.json
│   └── uncertain_annotation_convert.json
└── sciq_train/
    └── (same structure)
```

### Single-label conversion

If your data has multi-label annotations per step, convert to single-label:

```bash
python data_processing/single_label_converter.py \
  --input data/nq_open_train/*.json data/sciq_train/*.json
```

### Relabeling with LLM voting

To refine labels using GPT + DeepSeek voting:

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export DEEPSEEK_BASE_URL=https://api.deepseek.com/v1

cd data_processing
bash relabel.sh
```

## Quick Start

### Compute transition advantage

```python
from mr_align import construct_space

# Build advantage from annotated data
advantage = construct_space(
    log=True,           # log-ratio (True) or ratio (False)
    em=True,            # use EM-estimated transitions
    reference_mode="average",  # "global" or "average"
    single_label=False,
    data_dir="data",
    data_flag="ALL_NO_OOD",
)

# Access transition advantages
print(advantage.chosen_transfer.shape)    # (17, 17)
print(advantage.rejected_transfer.shape)  # (17, 17)
```

### Visualize transition matrices

```python
from mr_align.visualization import plot_advantage_heatmap, plot_transition_matrices

plot_transition_matrices(advantage, out_dir="figures/")
plot_advantage_heatmap(advantage, out_dir="figures/")
```

## Training

MR-ALIGN integrates with LLaMA-Factory via a patched KTO trainer.

### Setup

1. Copy the patched trainer into LLaMA-Factory:

```bash
cp training/kto_trainer.py \
   LLaMA-Factory/src/llamafactory/train/kto/trainer.py
```

2. Make sure `mr_align` is importable:

```bash
export PYTHONPATH=/path/to/MR-ALIGN:$PYTHONPATH
# or: pip install -e /path/to/MR-ALIGN/
```

### Run training

```bash
export DATA_DIR=./data
export DATA_FLAG=ALL_NO_OOD
export KTO_LOG_BOOL=False
export KTO_EM=True
export KTO_AVG=True
export KTO_SINGLE_LABEL=False

llamafactory-cli train your_config.yaml
```

The environment variables control the advantage computation:

| Variable | Values | Description |
|---|---|---|
| `DATA_DIR` | path | Root directory of annotated data |
| `DATA_FLAG` | `ALL_NO_OOD`, `ALL`, `POSITIVE`, `POSITIVE_NO_OOD` | Which data splits to use |
| `KTO_LOG_BOOL` | `True`/`False` | Use log-ratio or ratio mode |
| `KTO_EM` | `True`/`False` | Use EM-estimated transitions |
| `KTO_AVG` | `True`/`False` | Use average reference (True) or global (False) |
| `KTO_SINGLE_LABEL` | `True`/`False` | Use single-label data files |

## Analysis

Run label reliability analysis (requires a sentence-transformers model):

```bash
cd analysis
export DATA_DIR=../data
export MODEL=BAAI/bge-m3
bash run_analysis.sh
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{wang2025mr,
  title={MR-Align: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models},
  author={Wang, Xinming and Xu, Jian and Yu, Bin and Lian, Sheng and Yi, Hongzhu and Chen, Yi and Zhu, Yingjian and Wang, Boran and Yang, Hongming and Hu, Han and others},
  journal={arXiv preprint arXiv:2510.24794},
  year={2025}
}
```

## Acknowledgements

This implementation builds upon [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for training infrastructure. We thank the authors of open frameworks and datasets that make reproducible alignment research possible.
