# RoboTwin VLM-RL research backup

This repository contains the reproducible research code and records for transferring the VLM-assisted reinforcement-learning pipeline from the mobile-agent project to RoboTwin manipulation tasks.

## Included

- `RoboTwin/` RoboTwin source code needed by the experiments. Large simulation assets and generated data are intentionally omitted.
- `vlm_rl/` Gym wrapper, PPO baselines, predictor, selector, discriminator, and offline pipeline interfaces.
- `scripts/` phase training, deployment, and replay utilities.
- `docs/` research summaries and deployment notes.
- `results/` small JSON/CSV evaluation records.

## Current experiment status

- `adjust_bottle` phase-1 Pure PPO baseline was validated with mirror canonicalisation. Three seeds reached 10/10 on the retained evaluation layouts.
- Phase-2 grasp/lift warm-start training is implemented in `scripts/phase2_train_v7.py` and is run on the remote training server. Final results are not included until training completes.
- Qwen VLM judge data and service deployment are tracked in the documents. Model weights are not stored here.

## Reproduction notes

The original training environment uses RoboTwin with local SAPIEN/MPLib dependencies and `RT_FAST_STATE=1`. Server-specific paths and credentials are excluded. See `docs/服务器部署与验收.md` and the scripts for the remaining environment variables.

## Excluded files

Simulation assets, model weights, videos, compressed archives, checkpoints, caches, and machine-specific secrets are excluded through `.gitignore`.
