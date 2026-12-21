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

## 2026-12-18 – 12-21 update: staged-reward RL and Qwen hints (`robotwin_rl_20261218_21/`)

Full summary (Chinese): [`robotwin_rl_20261218_21/README.md`](robotwin_rl_20261218_21/README.md).

- Correction to the status above: the mirrored phase-1 policies reach the position gate 10/10 but lift the bottle 0/60 in a grasp check, because the gate ignored gripper orientation. Orientation-aware phase 1 (v8–v11) fixed this; v11 passes with 3/3 seeds learning and 52/60 lifts.
- Full-task staged reward (`staged_train_v12.py`, one PPO policy from scratch): 3 of 6 seeds reach 10/10 official success. Failures are stuck at discovering the final descent or the gripper closing.
- Qwen3-VL-8B redeployed locally with vLLM. Few-shot prompts on bottle-centred crops answer "should the gripper still descend" with 0.91 balanced accuracy.
- Online hint experiment (`staged_hint_v13.py`): at stalls, Qwen / ground truth / random choose between two geometric macro actions. 18 runs are in progress; the files here are a mid-run snapshot.
