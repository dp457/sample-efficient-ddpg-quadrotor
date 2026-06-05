# Sample-Efficient DDPG for EKF-Guided Quadrotor Navigation

This repository contains a GPU-vectorized Deep Deterministic Policy Gradient (DDPG) implementation for quadrotor navigation with EKF-guided state estimation, PID-based low-level velocity tracking, and dynamic obstacle avoidance.

The code keeps the original DDPG actor-critic structure, but improves sample efficiency using:

- demonstration warm-start with a classical goal-seeking and obstacle-avoidance policy,
- actor behaviour-cloning pretraining,
- prioritized replay with importance sampling,
- 3-step Bellman targets,
- Ornstein-Uhlenbeck exploration noise for smoother velocity-reference commands,
- curriculum learning over obstacle difficulty and goal tolerance,
- adaptive exploration decay after the recent success rate improves.

## Repository structure

```text
sample-efficient-ddpg-quadrotor/
├── configs/
│   └── default.yaml
├── docs/
│   └── method_overview.md
├── results/
│   ├── checkpoints/
│   ├── figures/
│   └── logs/
├── scripts/
│   └── train.py
├── src/
│   └── quad_ddpg/
│       ├── __init__.py
│       └── train_sample_efficient_ddpg.py
├── tests/
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows PowerShell
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For CUDA acceleration, install the PyTorch build matching your CUDA version from the official PyTorch installation selector.

## Training

Run:

```bash
python scripts/train.py
```

The training script saves logs, figures, and actor/critic checkpoints to:

```text
gpu_ddpg_quad_logs_sample_efficient/
```

## Main experiment file

The main implementation is:

```text
src/quad_ddpg/train_sample_efficient_ddpg.py
```

At this stage, most hyperparameters are defined as constants near the top of the file. The `configs/default.yaml` file documents the recommended defaults and can be connected to an argument parser in a future refactor.

## Suggested first GitHub commit

```bash
git init
git add .
git commit -m "Initial sample-efficient DDPG quadrotor implementation"
git branch -M main
git remote add origin https://github.com/<your-username>/sample-efficient-ddpg-quadrotor.git
git push -u origin main
```

## Research framing

This implementation can support experiments on sample-efficient reinforcement learning for safety-critical quadrotor navigation under partially observed state estimation. A concise framing is:

> Sample-efficient DDPG for EKF-guided quadrotor navigation using demonstration warm-start, prioritized replay, multi-step critic targets, and curriculum learning.

## Citation

If you use this repository in a paper or report, cite the repository URL and the associated manuscript once available.

## License

MIT License.
