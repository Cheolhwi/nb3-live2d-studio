#!/usr/bin/env python3
"""Frozen Apple M5 Pro benchmark harness for Kimodo MLX inference hillclimbing.

Measures real end-to-end performance and numerical fidelity against a frozen FP32 reference:
  - Cold start: fresh process load + first prompt encode + motion sample (1 run)
  - Warm uncached text encode (N runs, median + range)
  - Warm motion diffusion on two realistic workloads (N runs each, median + range):
      * W1 (Studio default): 90 frames (3.0s @ 30fps), 25 DDIM steps
      * W2 (Interactive):    60 frames (2.0s @ 30fps), 10 DDIM steps
  - Warm end-to-end (encode + denoise + decode + JSON serialize)
  - Fidelity check against frozen FP32 baseline reference (joint pos MAE in meters,
    rotation matrix max ortho/det error, NaN count, error count)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
KIMODO_ROOT = REPO_ROOT / ".kimodo"
REF_PATH = KIMODO_ROOT / "cache" / "bench_fp32_reference.npz"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_engine() -> Any:
    import kimodo_server as ks

    cfg = ks.M5RuntimeConfig(
        engine_mode="auto",
        model_dir=KIMODO_ROOT / "weights",
        kimodo_mlx_dir=KIMODO_ROOT / "kimodo-mlx",
        cache_dir=KIMODO_ROOT / "cache" / "bench_embeddings",
        motions_dir=KIMODO_ROOT / "motions",
        keep_warm_interval=0.0,
    )
    eng = ks.KimodoM5Engine(cfg)
    eng.initialize()
    return eng


def _run_cold_child(python_exe: str) -> dict[str, Any]:
    """Measure fresh-process cold start (import + init + first real prompt encode + 60f/10s sample)."""
    code = f"""
import json, sys, time
from pathlib import Path
t0 = time.perf_counter()
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import kimodo_server as ks
root = Path({str(KIMODO_ROOT)!r})
cache_dir = root / "cache" / "bench_cold_tmp"
if cache_dir.exists():
    for f in cache_dir.glob("*"):
        f.unlink()
cfg = ks.M5RuntimeConfig(
    engine_mode="auto",
    model_dir=root / "weights",
    kimodo_mlx_dir=root / "kimodo-mlx",
    cache_dir=cache_dir,
    motions_dir=root / "motions",
    keep_warm_interval=0.0,
)
eng = ks.KimodoM5Engine(cfg)
eng.initialize()
t_init = (time.perf_counter() - t0) * 1000.0
p = ks.GenerateParams(prompt="wave right hand happily", duration=2.0, seed=42, skeleton="somaskel30", frontal_lock=True, num_steps=10)
out = eng.generate(p)
t_total = (time.perf_counter() - t0) * 1000.0
m = out["metrics"]
eng.shutdown()
print(json.dumps({{
    "initMs": round(t_init, 2),
    "encodeMs": round(m["encodeMs"], 2),
    "denoiseMs": round(m["denoiseMs"], 2),
    "firstGenTotalMs": round(m["totalMs"], 2),
    "coldEndToEndMs": round(t_total, 2),
    "activeMemoryGb": m["activeMemoryGb"],
}}))
"""
    proc = subprocess.run(
        [python_exe, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ},
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"Cold child produced no JSON output: stdout={proc.stdout} stderr={proc.stderr}")
    return json.loads(lines[-1])


def _stats(vals: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "runs": len(vals),
    }


def _check_geometry(joints: np.ndarray, rots: np.ndarray) -> dict[str, Any]:
    nan_count = int(np.isnan(joints).sum() + np.isnan(rots).sum() + np.isinf(joints).sum() + np.isinf(rots).sum())
    eye = np.eye(3, dtype=np.float64)
    rtr = np.matmul(np.swapaxes(rots, -1, -2), rots)
    max_ortho_err = float(np.max(np.abs(rtr - eye)))
    dets = np.linalg.det(rots)
    max_det_err = float(np.max(np.abs(dets - 1.0)))
    motion_range_m = float(np.max(np.ptp(joints, axis=0)))
    return {
        "nanCount": nan_count,
        "maxOrthoErr": round(max_ortho_err, 7),
        "maxDetErr": round(max_det_err, 7),
        "motionRangeMeters": round(motion_range_m, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Frozen Kimodo M5 benchmark harness")
    parser.add_argument("--runs", type=int, default=5, help="Timed warm iterations per workload (default 5)")
    parser.add_argument("--save-ref", action="store_true", help="Save current output as frozen FP32 reference")
    parser.add_argument("--skip-cold", action="store_true", help="Skip fresh-process cold start measurement")
    parser.add_argument("--label", default="run", help="Label for this benchmark run")
    args = parser.parse_args()

    import kimodo_server as ks

    # Clear bench embedding cache so uncached encode tests genuinely run the 32-layer encoder
    bench_cache_dir = KIMODO_ROOT / "cache" / "bench_embeddings"
    if bench_cache_dir.exists():
        for f in bench_cache_dir.glob("*"):
            f.unlink()

    uptime_out = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()

    cold_result: dict[str, Any] | None = None
    if not args.skip_cold:
        cold_result = _run_cold_child(sys.executable)

    eng = _load_engine()
    h = eng.health_response()
    if not h.get("ready"):
        print(json.dumps({"ok": False, "error": f"Engine not ready: {h}"}))
        return 1

    errors = 0
    work_items = 0

    # Warmup 1 pass (loads 32 layers + compiles MLX graphs)
    warmup_p = ks.GenerateParams(
        prompt="warmup standing wave", duration=2.0, seed=1, skeleton="somaskel30", frontal_lock=True, num_steps=10
    )
    eng.generate(warmup_p)

    # 1. Warm uncached text encode (unique prompts each run so cacheTier == 'miss')
    encode_prompts = [
        "standing and waving right hand happily to greet a friend",
        "gentle head nod while smiling calmly in place",
        "raising both hands excitedly in celebration",
        "tilting head thoughtfully with relaxed shoulders",
        "pointing forward politely with right arm",
        "clapping hands together cheerfully in front of chest",
        "shrugging shoulders casually with open palms",
    ]
    encode_ms_runs: list[float] = []
    for idx in range(args.runs):
        prompt = f"{encode_prompts[idx % len(encode_prompts)]} variant {idx}"
        p = ks.GenerateParams(prompt=prompt, duration=2.0, seed=100 + idx, skeleton="somaskel30", frontal_lock=True, num_steps=10)
        out = eng.generate(p)
        work_items += 1
        if out["metrics"]["cacheTier"] != "miss":
            errors += 1
        encode_ms_runs.append(float(out["metrics"]["encodeMs"]))

    # 2. Warm Workload W2: 60 frames (2s), 10 steps (interactive), fixed prompt (RAM cache hit -> isolates denoise+decode+json)
    w2_prompt = "wave right hand happily"
    # Prime cache once
    p_w2_prime = ks.GenerateParams(prompt=w2_prompt, duration=2.0, seed=42, skeleton="somaskel30", frontal_lock=True, num_steps=10)
    ref_out_w2 = eng.generate(p_w2_prime)

    w2_denoise_runs: list[float] = []
    w2_total_runs: list[float] = []
    for idx in range(args.runs):
        p = ks.GenerateParams(prompt=w2_prompt, duration=2.0, seed=42, skeleton="somaskel30", frontal_lock=True, num_steps=10)
        t0 = time.perf_counter()
        out = eng.generate(p)
        _ = json.dumps(out, separators=(",", ":"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        work_items += 1
        if out["metrics"]["frames"] != 60 or out["metrics"]["joints"] != 30:
            errors += 1
        w2_denoise_runs.append(float(out["metrics"]["denoiseMs"]))
        w2_total_runs.append(wall_ms)

    # 3. Warm Workload W1: 90 frames (3s), 25 steps (Studio default)
    p_w1_prime = ks.GenerateParams(prompt=w2_prompt, duration=3.0, seed=42, skeleton="somaskel30", frontal_lock=True, num_steps=25)
    ref_out_w1 = eng.generate(p_w1_prime)

    w1_denoise_runs: list[float] = []
    w1_total_runs: list[float] = []
    for idx in range(args.runs):
        p = ks.GenerateParams(prompt=w2_prompt, duration=3.0, seed=42, skeleton="somaskel30", frontal_lock=True, num_steps=25)
        t0 = time.perf_counter()
        out = eng.generate(p)
        _ = json.dumps(out, separators=(",", ":"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        work_items += 1
        if out["metrics"]["frames"] != 90 or out["metrics"]["joints"] != 30:
            errors += 1
        w1_denoise_runs.append(float(out["metrics"]["denoiseMs"]))
        w1_total_runs.append(wall_ms)

    joints_w1 = np.asarray(ref_out_w1["motion"]["posed_joints"], dtype=np.float64)
    rots_w1 = np.asarray(ref_out_w1["motion"]["global_rot_mats"], dtype=np.float64)
    joints_w2 = np.asarray(ref_out_w2["motion"]["posed_joints"], dtype=np.float64)
    rots_w2 = np.asarray(ref_out_w2["motion"]["global_rot_mats"], dtype=np.float64)

    geom_w1 = _check_geometry(joints_w1, rots_w1)
    geom_w2 = _check_geometry(joints_w2, rots_w2)
    if geom_w1["nanCount"] > 0 or geom_w2["nanCount"] > 0:
        errors += 1

    fidelity: dict[str, Any] = {}
    if args.save_ref:
        REF_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            REF_PATH,
            joints_w1=joints_w1,
            rots_w1=rots_w1,
            joints_w2=joints_w2,
            rots_w2=rots_w2,
        )
        fidelity = {"savedReference": str(REF_PATH)}
    elif REF_PATH.is_file():
        ref = np.load(REF_PATH)
        j1_mae = float(np.mean(np.abs(joints_w1 - ref["joints_w1"])))
        j1_max = float(np.max(np.abs(joints_w1 - ref["joints_w1"])))
        r1_mae = float(np.mean(np.abs(rots_w1 - ref["rots_w1"])))
        j2_mae = float(np.mean(np.abs(joints_w2 - ref["joints_w2"])))
        r2_mae = float(np.mean(np.abs(rots_w2 - ref["rots_w2"])))
        fidelity = {
            "w1JointMaeMeters": round(j1_mae, 6),
            "w1JointMaxMeters": round(j1_max, 6),
            "w1RotMatMae": round(r1_mae, 6),
            "w2JointMaeMeters": round(j2_mae, 6),
            "w2RotMatMae": round(r2_mae, 6),
        }

    h_after = eng.health_response()
    eng.shutdown()

    report = {
        "ok": errors == 0,
        "label": args.label,
        "uptime": uptime_out,
        "errors": errors,
        "workItems": work_items,
        "device": h_after["device"],
        "cold": cold_result,
        "warmEncodeUncachedMs": _stats(encode_ms_runs),
        "warmW2_60f_10s": {
            "denoiseMs": _stats(w2_denoise_runs),
            "endToEndJsonMs": _stats(w2_total_runs),
            "geom": geom_w2,
        },
        "warmW1_90f_25s": {
            "denoiseMs": _stats(w1_denoise_runs),
            "endToEndJsonMs": _stats(w1_total_runs),
            "geom": geom_w1,
        },
        "warmNewPromptW1EstMs": round(
            statistics.median(encode_ms_runs) + statistics.median(w1_total_runs), 3
        ),
        "warmNewPromptW2EstMs": round(
            statistics.median(encode_ms_runs) + statistics.median(w2_total_runs), 3
        ),
        "fidelity": fidelity,
    }
    print(json.dumps(report, indent=2))
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
