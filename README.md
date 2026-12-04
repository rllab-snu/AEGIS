
<h1 align="center">
AEGIS: Almost Surely Safe <br> Offline Reinforcement Learning
</h1>

<h3 align="center"><a href="https://arxiv.org/abs/2612.04716">Paper</a> | <a href="https://rllab-snu.github.io/projects/AEGIS/">Project Page</a></h3>
<div align="center">
</div>

<p align="center">
Official Github repository for <b>"AEGIS: Almost Surely Safe Offline Reinforcement Learning"</b>.
<br>
NeurIPS 2026
<br>
<br>
<br>
</p>

## Overview
AEGIS (Almost-sure Epigraph-Guided Implicit Safety) is a safe offline RL framework that guides diffusion policy training via critics that account for almost-sure constraints across various feasible budgets.

## Installation
Our codebase requires Python 3.9 and is based on JAX. To install the necessary dependencies, run the following commands:
```
conda create -n aegis python=3.9
conda activate aegis
pip install -r requirements.txt
```

## Usage
The main implementation of AEGIS is in jaxrl5/agents/aegis/aegis.py:
```
# for AEGIS on OfflineAntRun-v0 (env ids are listed in env/env_list.py)
python launcher/examples/train_offline.py --env_id 22 --config configs/train_config.py:aegis --config.seed=0
```
The metrics corresponding to Table 1 are logged to W&B as `eval/FR` and `eval/normalized_CRR`.

## Reproducing the main results
[`run.sh`](run.sh) provides the complete list of the exact command-line flags used to produce the main results in the paper. The code for the humanoid locomotion experiment is coming soon.

## Acknowledgments
This codebase is implemented on the top of [FISOR](https://github.com/ZhengYinan-AIR/FISOR).

## Citation
```bibtex
@inproceedings{lee2026aegis,
  title     = {{AEGIS}: Almost Surely Safe Offline Reinforcement Learning},
  author    = {Lee, Junseo and Kwon, Hyeokjin and Oh, Songhwai},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
