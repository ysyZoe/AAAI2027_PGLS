# Policy-Guided Latent Subgoal Learning

This repository contains relevant codes for the AAAI 2027 paper **Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Learning**, including Gaussian PGLS, matched Flow-PGLS, and the archived baseline implementations for MangoBench locomotion tasks.

This is a research project and by definition is unstable. Please write to us if you find something not correct or strange. We are sharing the codes under the condition that reproducing full or part of codes must cite the paper.

## Quick start

Use Python 3.10 and run these commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install .

JAX_PLATFORMS=cpu python reproduce.py train --method pgls --smoke
JAX_PLATFORMS=cpu python reproduce.py train --method flow-pgls --smoke
```

Each smoke run takes 10 updates and evaluates one episode. Gaussian PGLS defaults to AntMaze Giant Navigate. Flow-PGLS defaults to AntSoccer Arena Navigate. Training needs the MangoBench training and validation NPZs. The loader uses `~/.ogbench/data` by default and attempts to download missing splits. Set `OGBENCH_DATA_DIR` to use a different dataset directory.

Remove `--smoke` for the full 1,000,000-update run. Use `--seed 0` through `--seed 4` for the five-seed protocol, and `--partition 2x4` for the main AntSoccer comparisons. Training writes metrics and per-agent checkpoints to `exp/`. Run `python reproduce.py train --help` for supported tasks and partitions.

## Baselines

Pass any method below to `python reproduce.py train --method …`. For example, this runs a short HIQL-CTDE training and evaluation check on AntMaze Giant Navigate.

```bash
JAX_PLATFORMS=cpu python reproduce.py train --method hiql-ctde --smoke
```

| Method | Launcher option | Implementation |
| --- | --- | --- |
| PGLS-Direct | `pgls-direct` | HIQL-CTDE with low-level imitation gradients to the local encoder |
| HIQL-CTDE | `hiql-ctde` | Hierarchical policies with a centralized value and a stopped low-level latent |
| IHIQL | `ihiql` | Independent hierarchical policies and value learning |
| ICRL | `icrl` | Independent contrastive RL in `crl.py` |
| GCMBC | `gcmbc` | Independent goal-conditioned behavior cloning in `gcbc.py` |
| GCOMIGA-style | `gcomiga` | Archived CRL-based configuration with advantage-weighted regression |
| GCOMAR-style | `gcomar` | Archived CRL-based configuration with a DDPG+BC actor objective |

## Implementation

Gaussian PGLS uses a stopped latent for low-level imitation. Its stopped raw-goal reference mean guides the low-level policy and local encoder. Matched Flow-PGLS uses student flow matching, raw-goal reference flow matching, and vector-field distillation with coefficients of 1. The student flow-matching term comes from the matched experiment archive. Eq. S-16 of the submitted supplement omits that term. The centralized value update follows the archived MangoBench implementation, using a shared expectile weight and summing the two head losses. Eq. S-2 writes an average of separately weighted head losses.

The locomotion environments and underlying HIQL code are based on MangoBench. [Upstream MangoBench locomotion repository](https://github.com/SYSU-SAIL/mangobench-locomotion)
