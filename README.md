# PLAN: Parallel Liquid-Inspired Approximation Network for Efficient Representation Learning in Flexible Job Shop Scheduling

This repo is the official implementation of the paper [PLAN: Parallel Liquid-Inspired Approximation Network for Efficient Representation Learning in Flexible Job Shop Scheduling]([https://doi.org/10.1007/978-3-032-31441-3_28](https://arxiv.org/abs/2608.03041))

Contributors: Dhivya Dharshini Kannan, Wei Zhang, Jieyi Bi, Yingpeng Du, Tianjun Wei, Jie Zhang, Zuming Liu, Anupam Trivedi

## Abstract
Deep reinforcement learning (DRL) approaches for flexible job shop scheduling (FJSP) heavily rely on attention-centric architectures to achieve state-of-the-art performance. However, these models suffer from excessive parameter counts and prohibitive inference latency as problem scales expand. While liquid neural networks (LNNs) offer a parameter-efficient alternative for modeling adaptive state evolution, their inherently sequential dynamics bottleneck computational efficiency. To resolve this trade-off, we propose **PLAN** (Parallel Liquid-inspired Approximation Network), a lightweight representation learning framework that reformulates continuous liquid-state dynamics into a discretized and parallelizable formulation. PLAN structurally decouples state evolution from context aggregation, where liquid-inspired updates handle the primary evolving state representation, and a lightweight context aggregation module provides complementary global context. Furthermore, PLAN acts as a versatile, plug-and-play backbone that generalizes to complex FJSP variants, pairing with a compact stochastic module for stochastic FJSP and replacing heavy heterogeneous graph transformers in multi-faceted dynamic FJSP. Extensive evaluations across deterministic, stochastic, and multi-faceted dynamic FJSP benchmarks show that PLAN reduces the average makespan by 1.2%, 1.4%, and 2.3%, respectively, compared with the corresponding state-of-the-art baselines, with the improvement reaching up to 10.2%. PLAN also reduces average inference latency by 13.2%, 31.7%, and 26.9%, respectively, with a maximum reduction of 69.2% on the largest instances, using only 22-47% of the baseline parameters.

## PLAN Framework
![Alt text](PLAN_framework.png)

## Code Implementation
We have implemented 3 cases of scheduling and their detailed implementation steps are given in the respective README.md inside each folders:
* FJSP_Deterministic
* FJSP-Stochastic
* MDFJSSP-HGT-main 

## Citation

If you find this repository useful for your research, please cite our paper:

```bibtex
@misc{https://doi.org/10.48550/arxiv.2608.03041, doi = {10.48550/ARXIV.2608.03041}, url = {https://arxiv.org/abs/2608.03041}, author = {Kannan, Dhivya Dharshini and Zhang, Wei and Bi, Jieyi and Du, Yingpeng and Wei, Tianjun and Zhang, Jie and Liu, Zuming and Trivedi, Anupam}, keywords = {Machine Learning (cs.LG), Artificial Intelligence (cs.AI), FOS: Computer and information sciences}, title = {PLAN: Parallel Liquid-Inspired Approximation Network for Efficient Representation Learning in Flexible Job Shop Scheduling}, publisher = {arXiv}, year = {2026}, copyright = {arXiv.org perpetual, non-exclusive license}}
```
