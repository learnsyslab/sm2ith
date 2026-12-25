"""Evaluate runs of the shipped simulation (config/simulation_stretch.yaml) from the recorded true states.

usage: evaluate.py <run folder> [<run folder> ...]
The tasks of config/controller/MPC_sim.yaml: base and end effector follow lines of (2.0, -0.5) at 0.3 m/s.

Every criterion is printed. The limits were fixed before the first run. The limit of 3a and 3b is our own choice: we
took tracking_err_tol, which the code uses to decide that a task is finished, as a limit for the final errors.
The exit code covers criteria 1, 2 and 4 (the simulation works); with STRICT=1 it covers all of them.
"""
import json
import os
import sys

import numpy as np

TOL = 0.02            # our limit for the final errors: tracking_err_tol of both tasks
BASE_RADIUS = 0.28    # sicnav.coverage_radii
HUMAN_RADIUS = 0.25   # sicnav.agents_radius
INTIMATE = 0.45       # paper, Section V-B
MAX_HARD_FAILURES = 0.05
NOT_IN_EXIT_CODE = ("3a_", "3b_")  # unless STRICT=1


def segment_distance(p, a, b):
    """Distance in the plane from points p to segments a-b, row by row."""
    ab = b - a
    s = np.clip(np.sum((p - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0, 1)
    return np.linalg.norm(p - a - s[:, None] * ab, axis=1)


def human_distances(run):
    """Smallest distance over the humans, human axis to base centre and to the arm segment, per step."""
    base = run["q"][:, :2]
    d_base, d_arm = [], []
    for i in range(run["agents_q"].shape[1]):
        human = run["agents_q"][:, i]
        d_base.append(np.linalg.norm(human - base, axis=1))
        d_arm.append(segment_distance(human, run["lift"][:, :2], run["ee"][:, :2]))
    return np.min(d_base, axis=0), np.min(d_arm, axis=0)


def line(start, delta, speed, t):
    length = np.linalg.norm(delta)
    travelled = np.minimum(speed * t, length)
    return start + travelled[:, None] * delta / length


def common_metrics(run):
    d_base, d_arm = human_distances(run)
    dt = np.diff(run["t"], prepend=run["t"][0])
    status = run["status"][run["status"] >= 0]
    return {
        "sim_s": float(run["t"][-1]),
        "min_human_base_m": float(d_base.min()),
        "min_human_arm_m": float(d_arm.min()),
        "min_mesh_distance_m": float(np.nanmin(run["mesh_dist"])),
        "collision": bool(d_base.min() < BASE_RADIUS + HUMAN_RADIUS or d_arm.min() < HUMAN_RADIUS),
        "intimate_s": float(dt[np.minimum(d_base, d_arm) < INTIMATE].sum()),
        "mean_human_base_m": float(d_base.mean()),
        "solves": int(status.size),
        "status_counts": {str(k): int((status == k).sum()) for k in np.unique(status)},
        "hard_failure_ratio": float(np.isin(status, (1, 3, 4)).mean()),
        "solve_ms_median": float(np.median(run["solve_s"]) * 1e3),
        "solve_ms_p95": float(np.percentile(run["solve_s"], 95) * 1e3),
    }


def evaluate(folder):
    run = np.load(os.path.join(folder, "trajectory.npz"))
    with open(os.path.join(folder, "info.json"), encoding="utf-8") as handle:
        info = json.load(handle)
    res = common_metrics(run)
    t = run["t"]
    base_goal = run["q"][0, :2] + np.array([2.0, -0.5])
    ee_goal = run["ee"][0] + np.array([2.0, -0.5, 0.0])
    base_ref = line(run["q"][0, :2], np.array([2.0, -0.5]), 0.3, t)
    ee_ref = line(run["ee"][0], np.array([2.0, -0.5, 0.0]), 0.3, t)
    base_err = np.linalg.norm(run["q"][:, :2] - base_ref, axis=1)
    ee_err = np.linalg.norm(run["ee"] - ee_ref, axis=1)
    base_goal_err = np.linalg.norm(run["q"][:, :2] - base_goal, axis=1)
    ee_goal_err = np.linalg.norm(run["ee"] - ee_goal, axis=1)
    hit = np.flatnonzero(base_goal_err < TOL)
    res.update({
        "end": info["end"], "error": info["error"],
        "base_err_mean_m": float(base_err.mean()), "base_err_max_m": float(base_err.max()),
        "ee_err_mean_m": float(ee_err.mean()), "ee_err_max_m": float(ee_err.max()),
        "base_goal_err_min_m": float(base_goal_err.min()), "base_goal_err_end_m": float(base_goal_err[-1]),
        "base_goal_time_s": float(t[hit[0]]) if hit.size else None,
        "ee_goal_err_min_m": float(ee_goal_err.min()), "ee_goal_err_end_m": float(ee_goal_err[-1]),
    })
    checks = {
        "1_completed": info["end"] == "duration" and not info["error"],
        "2_no_collision": not res["collision"],
        "3a_base_goal_within_0.02_m": bool(hit.size),
        "3b_ee_goal_within_0.02_m_at_end": res["ee_goal_err_end_m"] <= TOL,
        "4_hard_solver_failures_max_5pct": res["hard_failure_ratio"] <= MAX_HARD_FAILURES,
    }
    return res, checks


def main():
    passed = working = len(sys.argv) > 1
    for folder in sys.argv[1:]:
        if not os.path.exists(os.path.join(folder, "trajectory.npz")):
            print(f"[demo] {folder}: no trajectory, see console.log")
            passed = working = False
            continue
        res, checks = evaluate(folder)
        print(f"[demo] {folder}")
        for key, value in res.items():
            print(f"[demo]   {key}: {round(value, 4) if isinstance(value, float) else value}")
        for key, value in checks.items():
            print(f"[demo]   check {key}: {'ok' if value else 'NOT MET'}")
        with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as handle:
            json.dump({"metrics": res, "checks": checks}, handle, indent=1)
        passed = passed and all(checks.values())
        working = working and all(ok for key, ok in checks.items() if not key.startswith(NOT_IN_EXIT_CODE))
    strict = os.environ.get("STRICT", "0") == "1"
    print("[demo] simulation works (criteria 1, 2, 4):", "PASS" if working else "FAIL")
    print("[demo] all criteria, with our limit for the final errors (3a, 3b):", "PASS" if passed else "FAIL")
    print("[demo] exit code covers:", "all criteria" if strict else "criteria 1, 2, 4 (STRICT=1 for all)")
    return 0 if (passed if strict else working) else 1


if __name__ == "__main__":
    sys.exit(main())
