# Policy-Guided Latent Subgoal Learning

This repository contains the Gaussian PGLS and matched Flow-PGLS training implementations for MangoBench locomotion tasks.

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

## Implementation

Gaussian PGLS uses a stopped latent for low-level imitation. Its stopped raw-goal reference mean guides the low-level policy and local encoder. Matched Flow-PGLS uses student flow matching, raw-goal reference flow matching, and vector-field distillation with coefficients of 1. The student flow-matching term comes from the matched experiment archive. Eq. S-16 of the submitted supplement omits that term. The centralized value update follows the archived MangoBench implementation, using a shared expectile weight and summing the two head losses. Eq. S-2 writes an average of separately weighted head losses.

The locomotion environments and underlying HIQL code are based on MangoBench. [Upstream MangoBench locomotion repository](https://github.com/SYSU-SAIL/mangobench-locomotion)
