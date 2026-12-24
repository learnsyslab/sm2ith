"""Extra scenarios, NOT from the authors: the experiments of the paper were made with real robots and people.

usage: run_batch.py priority|prediction|diagnosis --out <folder> [--seeds 5] [--humans-count 1 2 3]

priority    after Section V-A: tasks, weights and limits of the authors' config/controller/MPC_exp_banner_cup.yaml
            (banner: end effector first; cup: base first), HTMPC (SM2ITH) against WholeBody (weighted sum),
            robot commanded as in stretch_interface.py, with 1 to 3 simulated ORCA humans that meet the robot in the middle of a 5 m drive.
prediction  after Section V-B, only the comparison of the models: the shipped simulation with the prediction
            orca, cvmm or react, always against ORCA humans.
diagnosis   why the shipped simulation stops short of its goals: stationarity tolerance of the solver 1e-6
            instead of 1e-3, and the same tasks without a human.
Positions of the humans are ours (seeded). Existing runs are skipped, so an interrupted batch can continue.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import yaml

ROOT = os.path.join(os.environ["WORKSPACE"], "sm2ith_bmpc")
CONFIG_DIR = os.path.join(ROOT, "sm2ith_run", "config")
HERE = os.path.dirname(os.path.abspath(__file__))
START_X, DRIVE = -2.5, 5.0
HOME = [0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 0.08, 0.08, 0.08, 0.08, 0.0, 0.0, 0.0, 0.1, 0.1]  # config/robot/stretch.yaml
# walking directions after Fig. 3 of the paper, robot driving along +x
DIRECTIONS = np.array([[-3.0, -2.8], [-3.2, 2.8], [3.0, 3.0]])
EE_TARGET = {"banner": [-0.009, -0.8, 0.8], "cup": [-0.009, -0.75, 0.8]}


def include(path):
    return {"package": "sm2ith_run", "path": path}


def initial_ee(home):
    """simulations.py reads every EE target relative to the initial end-effector position, as MPC_sim.yaml needs it.
    The targets of the experiment config are in the base frame, so that position is subtracted here."""
    import pybullet as pyb
    from sm2ith_simulator.robot import SimulatedRobot
    with open(os.path.join(CONFIG_DIR, "robot", "stretch.yaml"), encoding="utf-8") as handle:
        robot = yaml.safe_load(handle)["simulation"]["robot"]
    pyb.connect(pyb.DIRECT)
    model = SimulatedRobot({"project_folder_path": ROOT, "robot": robot, "velocity_gain": 1.5})
    model.reset_joint_configuration(home)
    pos = model.link_pose()[0]
    pyb.disconnect()
    return pos


def human(name, start, goal):
    direction = (goal - start) / np.linalg.norm(goal - start)
    return {"name": name, "type": "dummyDynamicAgent", "xyz": start.tolist(), "vel": direction.tolist(),
            "goal": goal.tolist(), "radius": 0.25}


def priority_config(task, controller, n_humans, seed, ee0):
    rng = np.random.default_rng(1000 + seed)
    humans = []
    for i in range(n_humans):
        direction = DIRECTIONS[i] / np.linalg.norm(DIRECTIONS[i])
        side = np.array([-direction[1], direction[0]])
        shift = rng.uniform(-0.15, 0.15) * side
        humans.append(human(f"agent_{i + 1}", -direction * rng.uniform(8.5, 9.5) + shift, direction * 6.0 + shift))
    base = {"name": "Base To Target", "frame_id": "vicon/world", "planner_type": "BaseSingleWaypoint",
            "initial_pos": [0.0, 0.0], "target_pos": [DRIVE, 0.0], "cruise_speed": 0.3, "tracking_err_tol": 0.2}
    arm = {"name": "EEPosBaseFrame", "planner_type": "EESimplePlanner", "frame_id": "base_link",
           "target_pos": (np.array(EE_TARGET[task]) - ee0).tolist(), "hold_period": "inf", "tracking_err_tol": 0.4}
    return {
        "include": [include("config/robot/stretch.yaml"), include("config/controller/MPC_exp_banner_cup.yaml"),
                    include("config/sim/simulation.yaml"), include("config/scene/empty.yaml")],
        "controller": {
            "is_experiment": True, "draw_agent_trajectory": False, "type": controller,
            "planner": {"tasks": [arm, base] if task == "banner" else [base, arm]},
            "sicnav": {"n_agents": n_humans, "agent_model": "orca"},
            "acados": {"name": f"{task}_{controller}_{n_humans}"},
        },
        "simulation": {"duration": 60, "velocity_gain": 1.0, "robot": {"home": [START_X] + HOME[1:]}, "agents": {"items": humans}},
        "logging": {"log_dir": "results", "save_variables": True, "log_level": 20},
    }


def prediction_config(model, seed):
    rng = np.random.default_rng(2000 + seed)
    start = np.array([2.0, -0.8]) + (rng.uniform(-0.2, 0.2, 2) if seed else 0.0)
    goal = np.array([-2.0, start[1]])
    return {
        "include": [include("config/simulation_stretch.yaml")],
        "controller": {"sicnav": {"agent_model": model}, "acados": {"name": f"pred_{model}"}},
        "simulation": {"agents": {"items": [
            {"name": "agent_1", "type": "dummyDynamicAgent", "xyz": start.tolist(), "vel": [-0.1, 0.0],
             "goal": goal.tolist(), "radius": 0.25}]}},
    }


def diagnosis_config(case):
    config = {"include": [include("config/simulation_stretch.yaml")],
              "controller": {"acados": {"name": f"diag_{case}"}}}
    if case == "tolerance":
        config["controller"]["acados"]["ocp_solver_options"] = {"nlp_solver_tol_stat": 1.0e-06}
    else:
        config["controller"]["sicnav"] = {"enabled": False}
    return config


def run(command, log):
    with open(log, "w", encoding="utf-8") as handle:
        return subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode


def execute(config, folder, solver_ready, extra):
    os.makedirs(folder, exist_ok=True)
    if os.path.exists(os.path.join(folder, "info.json")):
        print("[batch] exists", folder)
        return
    # the authors' loader finds the packages from a path below sm2ith_bmpc
    path = os.path.join(CONFIG_DIR, "generated_" + os.path.basename(folder) + ".yaml")
    for target in (path, os.path.join(folder, "config.yaml")):
        with open(target, "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    name = config["controller"]["acados"]["name"]
    if name not in solver_ready:
        code = run([sys.executable, os.path.join(ROOT, "sm2ith_control", "scripts", "generate_acados_code.py"),
                    "-c", path], os.path.join(folder, "generate.log"))
        print(f"[batch] solver {name}: exit {code}")
        solver_ready.add(name)
    code = run([sys.executable, os.path.join(HERE, "run_sim.py"), "--config", path, "--out", folder,
                "--no-sleep", *extra], os.path.join(folder, "console.log"))
    print(f"[batch] {os.path.basename(folder)}: exit {code}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("priority", "prediction", "diagnosis"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--humans-count", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    ready = set()
    os.chdir(os.path.join(ROOT, "sm2ith_control", "scripts"))
    if args.study == "priority":
        ee0 = initial_ee([START_X] + HOME[1:])
        print("[batch] initial end-effector position", ee0.round(4))
        goal = ["--humans", "orca", "--robot-interface", "--stop-at-goal", str(START_X + DRIVE), "0.0", "0.2"]
        for n in args.humans_count:
            for task in ("banner", "cup"):
                for controller in ("HTMPC", "WholeBody"):
                    for seed in range(args.seeds):
                        config = priority_config(task, controller, n, seed, ee0)
                        name = f"priority_{task}_{controller}_h{n}_s{seed}"
                        execute(config, os.path.join(args.out, name), ready, goal)
    elif args.study == "diagnosis":
        for case in ("tolerance", "nohuman"):
            execute(diagnosis_config(case), os.path.join(args.out, f"diagnosis_{case}"), ready, [])
    else:
        goal = ["--humans", "orca", "--stop-at-goal", "2.0", "-0.5", "0.2"]
        for model in ("orca", "cvmm", "react"):
            for seed in range(args.seeds):
                name = f"prediction_{model}_s{seed}"
                execute(prediction_config(model, seed), os.path.join(args.out, name), ready, goal)


if __name__ == "__main__":
    main()
