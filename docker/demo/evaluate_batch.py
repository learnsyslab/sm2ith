"""Table of the extra scenarios of run_batch.py. usage: evaluate_batch.py <folder>"""
import json
import os
import sys

import numpy as np

from evaluate import common_metrics

EE_TARGET = {"banner": np.array([-0.009, -0.8, 0.8]), "cup": np.array([-0.009, -0.75, 0.8])}


def path_distance(xy, start, goal):
    d = (goal - start) / np.linalg.norm(goal - start)
    r = xy - start
    return np.abs(r[:, 0] * d[1] - r[:, 1] * d[0])


def ee_in_base(run):
    yaw = run["q"][:, 2]
    r = run["ee"] - np.column_stack([run["q"][:, :2], np.zeros(len(yaw))])
    return np.column_stack([np.cos(yaw) * r[:, 0] + np.sin(yaw) * r[:, 1],
                            -np.sin(yaw) * r[:, 0] + np.cos(yaw) * r[:, 1], r[:, 2]])


def metrics(folder):
    run = np.load(os.path.join(folder, "trajectory.npz"))
    with open(os.path.join(folder, "info.json"), encoding="utf-8") as handle:
        info = json.load(handle)
    parts = os.path.basename(folder).split("_")
    if info["error"] or not len(run["solve_s"]):
        return parts, None, info
    res = common_metrics(run)
    start = run["q"][0, :2]
    if parts[0] == "priority":
        goal = np.array([2.5, 0.0])
        err = np.linalg.norm(ee_in_base(run) - EE_TARGET[parts[1]], axis=1)
        res["ee_err_mean_m"], res["ee_err_max_m"] = float(err.mean()), float(err.max())
    else:
        goal = np.array([2.0, -0.5])
    res["path_dist_mean_m"] = float(path_distance(run["q"][:, :2], start, goal).mean())
    res["reached"] = info["end"] == "goal"
    return parts, res, info


def main():
    root = sys.argv[1]
    cells = {}
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        if not name.startswith(("priority_", "prediction_")) or not os.path.exists(os.path.join(folder, "info.json")):
            continue
        parts, res, info = metrics(folder)
        if res is None:
            print(f"{name}: FAILED {info['error']}")
            continue
        cells.setdefault("_".join(parts[:-1]), []).append(res)
        print(f"{name}: reached={res['reached']} t={res['sim_s']:.2f} path={res['path_dist_mean_m']:.4f} "
              f"ee_mean={res.get('ee_err_mean_m', np.nan):.4f} ee_max={res.get('ee_err_max_m', np.nan):.4f} "
              f"d_base={res['min_human_base_m']:.3f} d_arm={res['min_human_arm_m']:.3f} coll={res['collision']} "
              f"intimate={res['intimate_s']:.2f} mean_d={res['mean_human_base_m']:.2f} "
              f"status={res['status_counts']} ms={res['solve_ms_median']:.0f}/{res['solve_ms_p95']:.0f}")
    print("\ncell | runs | reached | collisions | time s | path dist m | EE mean m | EE max m | intimate s | hard failures")
    for cell, rows in cells.items():
        def mean(key, rows=rows):
            return float(np.mean([r.get(key, np.nan) for r in rows]))
        print(f"{cell} | {len(rows)} | {sum(r['reached'] for r in rows)} | {sum(r['collision'] for r in rows)} | "
              f"{mean('sim_s'):.2f} | {mean('path_dist_mean_m'):.4f} | {mean('ee_err_mean_m'):.4f} | "
              f"{mean('ee_err_max_m'):.4f} | {mean('intimate_s'):.2f} | {mean('hard_failure_ratio'):.3f}")


if __name__ == "__main__":
    main()
