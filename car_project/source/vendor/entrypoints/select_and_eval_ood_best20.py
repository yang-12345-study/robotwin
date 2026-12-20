#!/usr/bin/env python3
"""Select each completed route's best ID-20 checkpoint and evaluate OOD-20."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


MAX_SELECTION_BOTTOM_STEPS = 5_000_000
BOUNDARY_RE = re.compile(r"eval20_bottom_(\d+)$")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def select_best(train_dir: Path) -> tuple[Path, dict, list[dict]]:
    candidates = []
    for summary_path in (train_dir / "evaluation").glob("eval20_bottom_*/summary.json"):
        match = BOUNDARY_RE.match(summary_path.parent.name)
        if not match:
            continue
        boundary = int(match.group(1))
        if boundary > MAX_SELECTION_BOTTOM_STEPS:
            continue
        summary = read_json(summary_path)
        if int(summary.get("episodes", 0)) != 20:
            continue
        checkpoint = train_dir / f"ckpt_bottom_{boundary:09d}.zip"
        if not checkpoint.is_file():
            continue
        candidates.append({
            "bottom_steps": boundary,
            "goal": int(summary.get("goal", 0)),
            "caught": int(summary.get("caught", 0)),
            "oob": int(summary.get("oob", 0)),
            "timeout": int(summary.get("timeout", 0)),
            "summary_path": str(summary_path),
            "checkpoint": str(checkpoint),
        })
    if not candidates:
        raise RuntimeError(f"no complete 20-case checkpoint evaluations <=5M in {train_dir}")
    candidates.sort(key=lambda row: (row["goal"], row["bottom_steps"]), reverse=True)
    best = candidates[0]
    return Path(best["checkpoint"]), best, candidates


def job_spec(job: dict, output_root: Path) -> dict:
    name = job["name"]
    scenario, tier_token, arch = name.split("_")
    tier = int(tier_token[1:])
    train_dir = Path(job["output"])
    checkpoint, selected, candidates = select_best(train_dir)
    config = read_json(train_dir / "config.json")
    difficulty_train = float(config["difficulty"])
    difficulty_test = round(difficulty_train + 0.05, 2)
    pursuers = 1 if scenario == "1v1" else 2
    eval_seed = (1_710_000_000 if scenario == "1v1" else 1_720_000_000) + tier * 1000
    out = output_root / scenario / tier_token / arch / f"best_bottom_{selected['bottom_steps']:09d}"
    return {
        "name": name,
        "scenario": scenario,
        "tier": tier,
        "arch": arch,
        "pursuers": pursuers,
        "train_dir": str(train_dir),
        "checkpoint": str(checkpoint),
        "selected": selected,
        "selection_candidates": candidates,
        "difficulty_train": difficulty_train,
        "difficulty_test": difficulty_test,
        "capture_r": float(config.get("capture_r", 0.6)),
        "goal_r": float(config.get("goal_r", 0.3)),
        "eval_seed": eval_seed,
        "episodes": 20,
        "out": str(out),
        "m2_knobs": {
            "lure_max": int(config.get("lure_max", 450 if pursuers == 1 else 0)),
            "dodge_tangent": float(config.get("dodge_tangent", 1.1)),
            "dodge_r": float(config.get("dodge_r", 1.05)),
            "clear_lat": float(config.get("clear_lat", 1.1)),
            "phi_goal": float(config.get("phi_goal", 0.2)),
            "phi_clear": float(config.get("phi_clear", 0.3)),
        },
    }


def build_command(spec: dict, args: argparse.Namespace) -> list[str]:
    entrypoint = args.m1_entrypoint if spec["arch"] == "m1" else args.m2_entrypoint
    command = [
        str(args.python), "-u", str(entrypoint),
        "--mode", "eval",
        "--pursuers", str(spec["pursuers"]),
        "--goal_r", str(spec["goal_r"]),
        "--difficulty", str(spec["difficulty_test"]),
        "--capture_r", str(spec["capture_r"]),
        "--episodes", str(spec["episodes"]),
        "--seed", str(spec["eval_seed"]),
        "--ckpt", spec["checkpoint"],
        "--out", spec["out"],
    ]
    if spec["arch"] == "m1":
        command += ["--arch", "m1"]
    else:
        knobs = spec["m2_knobs"]
        command += [
            "--lure_max", str(knobs["lure_max"]),
            "--dodge_tangent", str(knobs["dodge_tangent"]),
            "--dodge_r", str(knobs["dodge_r"]),
            "--clear_lat", str(knobs["clear_lat"]),
            "--phi_goal", str(knobs["phi_goal"]),
            "--phi_clear", str(knobs["phi_clear"]),
        ]
    return command


def run_one(spec: dict, gpu: int, args: argparse.Namespace) -> dict:
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    complete_path = out / "ood_eval_complete.json"
    if complete_path.is_file():
        return read_json(complete_path)
    if (out / "eval_started.json").exists():
        retry = 1
        while True:
            candidate = out.with_name(f"{out.name}_retry{retry}")
            if not candidate.exists():
                out = candidate
                break
            if (candidate / "ood_eval_complete.json").is_file():
                return read_json(candidate / "ood_eval_complete.json")
            retry += 1
        out.mkdir(parents=True, exist_ok=False)
        spec = {**spec, "out": str(out)}
        complete_path = out / "ood_eval_complete.json"

    command = build_command(spec, args)
    environment = os.environ.copy()
    environment.update({
        "PYTHONPATH": args.pythonpath,
        "PE_SCENE_RANDOM_RANGE_SCALE": "1.25",
        "PE_SCENE_SAMPLE_LOG": str(out / "scene_samples.jsonl"),
        "PE_ISAAC_ACTIVE_GPU": str(gpu),
        "PE_ISAAC_PHYSICS_GPU": str(gpu),
        "DIFFICULTY18_TORCH_THREADS": str(args.torch_threads),
        "OMP_NUM_THREADS": str(args.torch_threads),
        "MKL_NUM_THREADS": str(args.torch_threads),
        "OPENBLAS_NUM_THREADS": str(args.torch_threads),
        "NUMEXPR_NUM_THREADS": str(args.torch_threads),
    })
    started = {
        **spec,
        "status": "running",
        "gpu": gpu,
        "scene_random_range_scale": 1.25,
        "selection_rule": "max ID-20 goal count among checkpoints <=5M; ties choose later checkpoint",
        "command": command,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(out / "eval_started.json", started)
    with (out / "eval.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, env=environment, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    summary_path = out / "summary.json"
    samples_path = out / "scene_samples.jsonl"
    summary = read_json(summary_path) if summary_path.is_file() else None
    sample_count = 0
    if samples_path.is_file():
        sample_count = sum(1 for line in samples_path.open(encoding="utf-8") if line.strip())
    status = "complete" if (result.returncode == 0 and summary and
                            int(summary.get("episodes", 0)) == 20 and sample_count >= 20) else "failed"
    completed = {
        **started,
        "status": status,
        "returncode": result.returncode,
        "scene_sample_count": sample_count,
        "summary": summary,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(complete_path if status == "complete" else out / "ood_eval_failed.json",
                completed)
    return completed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--m1-entrypoint", required=True, type=Path)
    parser.add_argument("--m2-entrypoint", required=True, type=Path)
    parser.add_argument("--pythonpath", required=True)
    parser.add_argument("--gpu-list", required=True,
                        help="comma-separated physical GPU ids used round-robin")
    parser.add_argument("--max-parallel", required=True, type=int)
    parser.add_argument("--torch-threads", default=4, type=int)
    parser.add_argument("--only-job")
    args = parser.parse_args()

    status = read_json(args.status)
    completed_jobs = [job for job in status["jobs"] if job["status"] == "complete"]
    if args.only_job:
        completed_jobs = [job for job in completed_jobs if job["name"] == args.only_job]
        if not completed_jobs:
            raise SystemExit(f"completed job not found: {args.only_job}")
    specs = [job_spec(job, args.output_root) for job in completed_jobs]
    gpu_ids = [int(token) for token in args.gpu_list.split(",") if token.strip()]
    if not gpu_ids:
        raise SystemExit("--gpu-list must contain at least one GPU id")
    args.output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_root / "selection_manifest.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_status": str(args.status),
        "jobs": specs,
    })

    results = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        futures = {
            pool.submit(run_one, spec, gpu_ids[index % len(gpu_ids)], args): spec["name"]
            for index, spec in enumerate(specs)
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            atomic_json(args.output_root / "status.json", {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "total": len(specs),
                "finished": len(results),
                "complete": sum(row.get("status") == "complete" for row in results),
                "failed": sum(row.get("status") != "complete" for row in results),
                "results": sorted(results, key=lambda row: row["name"]),
            })
            print(json.dumps({"name": result["name"], "status": result["status"],
                              "summary": result.get("summary")}, ensure_ascii=False), flush=True)
    return 0 if all(row.get("status") == "complete" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
