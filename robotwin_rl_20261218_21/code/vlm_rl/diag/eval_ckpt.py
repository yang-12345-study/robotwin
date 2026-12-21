# Evaluate a saved v2 checkpoint on the held-out 1.0M test layouts (deterministic policy).
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO
import phase1_train_v2 as v2
ckpt, count, arm_only = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
env = v2.CurriculumEnv(1, 160, arm_only)
r = v2.evaluate(PPO.load(ckpt, device="cpu"), env, count)
print("EVAL", ckpt.split("/")[-1], "stage_success", r["stage_success_rate"],
      "dists", [round(e["distance"], 3) for e in r["evaluations"]], "steps", [e["step"] for e in r["evaluations"]])
env.close()
