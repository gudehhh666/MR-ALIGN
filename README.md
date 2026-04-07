# MR-Align: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models

[![arXiv](https://img.shields.io/badge/arXiv-2510.24794-b31b1b.svg)](https://arxiv.org/abs/2510.24794)
[![GitHub Stars](https://img.shields.io/github/stars/gudehhh666/MR-ALIGN?style=social)](https://github.com/gudehhh666/MR-ALIGN/stargazers)

**[ACL 2026 Findings]** Official repository for *MR-Align: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models*.

## 🔍 Overview

![method](figures/method.png)

Large reasoning models (LRMs) excel at complex reasoning, yet gains on evidence-dependent factual questions remain limited. We attribute part of this gap to a **reasoning–answer hit** phenomenon: the model may surface correct facts during its thinking process but **fails to carry them into the final answer**, hurting factual fidelity.

**MR-ALIGN** is a **meta-reasoning informed alignment** framework that improves factuality **without external verifiers**. It tracks **state transition probabilities** along the reasoning trajectory and builds a **transition-aware implicit reward** that strengthens helpful thinking patterns and weakens harmful ones at the level of **atomic thinking segments**. This re-weighting turns token-level signals into **probability-aware segment scores**, encouraging reasoning trajectories that better support factual correctness.

Empirically, MR-ALIGN improves accuracy and truthfulness across multiple factual QA benchmarks and a long-form factuality setting, while reducing misleading reasoning—supporting the view that **aligning the reasoning process**, not only final outputs, is central to more factual LRMs.

## 🎯 Todo List

- [ ] Release full training and evaluation code.
- [ ] Publish configuration files, data preparation scripts, and reproducibility notes.
- [ ] Release model checkpoints or training logs (if applicable).


## 📚 Citation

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

Implementation details and dependencies will be documented as the codebase is open-sourced. We thank the authors of open frameworks and datasets that make reproducible alignment research possible.