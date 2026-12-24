"""Run the authors' simulations.py unchanged and record what happens in every step.

usage: run_sim.py --config <yaml under sm2ith_bmpc> --out <folder>
                  [--humans upstream|orca] [--robot-interface] [--stop-at-goal X Y TOL] [--no-sleep]

Three hooks are installed before simulations.py starts:
  * controller.control(): solver status of every task of the hierarchy and wall time;
  * BulletSimulation.step(): true robot and human states, distances, and the end of the run. The end is given as a
    KeyboardInterrupt because simulations.py writes its own logs when it receives one (Ctrl+C);
  * with --humans orca, Agent.command_velocity(): the simulated humans always move with the authors' ORCA class.
    Upstream ties the motion of the simulated human to the prediction model of the controller (constant velocity
    for "cvmm" and "react"), so the three models would otherwise face different humans.
With --robot-interface (for the experiment configs) the simulated robot is commanded like the real one in
stretch_interface.py, instead of integrating the first acceleration of the plan:
  * base velocities and joint positions are read from the planned states, the base stops on status 4;
  * the four telescopic joints move as one (one motor). The hard constraint "extendable_arm" (all four equal) of
    WholeBody and of the experiment configs cannot hold when the joints move one by one: every QP then fails.
"""
import argparse
import json
import os
import runpy
import sys
import time

import numpy as np
import pybullet as pyb

import sm2ith_control.HTMPC as HTMPC
import sm2ith_control.WholeBody as WholeBody
from sm2ith_simulator import simulation
from sm2ith_simulator.orca import ORCA

REC = {k: [] for k in ("t", "q", "v", "ee", "lift", "agents_q", "agents_v", "mesh_dist", "status", "solve_s", "u_cmd", "x_mpc")}
SIM = {}
PLAN_DT = 0.1  # controller.dt of every config


def hook_control(cls):
    original = cls.control

    def control(self, t, robot_states, planners, *args, **kwargs):
        t0 = time.perf_counter()
        out = original(self, t, robot_states, planners, *args, **kwargs)
        REC["solve_s"].append(time.perf_counter() - t0)
        REC["u_cmd"].append(np.array(out[0], dtype=np.float32))
        REC["x_mpc"].append(np.array(out[1], dtype=np.float32))
        solvers = self.stmpc_solvers
        idx = kwargs.get("planner_indices")
        if len(solvers) > 1 and idx is not None:
            solvers = solvers[idx[0]:idx[1]]
        status = [int(s.status) for s in solvers]
        REC["status"].append(status + [-1] * (2 - len(status)))
        return out

    cls.control = control


def hook_simulation(goal, humans, robot_interface):
    original_init = simulation.BulletSimulation.__init__
    original_step = simulation.BulletSimulation.step

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        SIM["sim"] = self
        if humans == "orca":
            SIM["orca"] = ORCA(self.robot, self.agents, time_step=self.timestep)

    def record(self, t):
        q, v = self.robot.joint_states()
        REC["t"].append(t)
        REC["q"].append(q)
        REC["v"].append(v)
        REC["ee"].append(self.robot.link_pose()[0])
        lift = self.robot.joints["joint_lift"][0]
        REC["lift"].append(np.array(pyb.getLinkState(self.robot.uid, lift, computeForwardKinematics=True)[4]))
        states = [a.joint_states() for a in self.agents]
        REC["agents_q"].append([s[0] for s in states])
        REC["agents_v"].append([s[1] for s in states])
        near = [min([p[8] for p in pyb.getClosestPoints(self.robot.uid, a.uid, 10.0)], default=np.nan)
                for a in self.agents]
        REC["mesh_dist"].append(near)
        return q

    def step(self, t, step_robot=True):
        if not REC["t"]:
            record(self, t)
        out = original_step(self, t, step_robot=step_robot)
        if robot_interface:
            arm = self.robot.robot_joint_indices[6:10]
            states = np.array([s[:2] for s in pyb.getJointStates(self.robot.uid, arm)]).mean(axis=0)
            for joint in arm:
                pyb.resetJointState(self.robot.uid, joint, states[0], states[1])
        q = record(self, out[0])
        reached = goal is not None and np.hypot(q[0] - goal[0], q[1] - goal[1]) < goal[2]
        if out[0] > self.duration or reached:
            SIM["end"] = "goal" if reached else "duration"
            raise KeyboardInterrupt
        return out

    simulation.BulletSimulation.__init__ = init
    simulation.BulletSimulation.step = step


def hook_robot():
    robot_class = simulation.SimulatedRobot
    original = robot_class.command_velocity

    def command_velocity(self, _cmd_vel, *args, **kwargs):
        dt = SIM["sim"].timestep
        plan = REC["x_mpc"][-1][:, :self.nx].astype(float)
        # planned state one simulation step ahead; the nodes of the plan are 0.1 s apart
        ahead = plan[0] + (plan[1] - plan[0]) * dt / PLAN_DT
        cmd = np.zeros(self.nv)
        if max(REC["status"][-1]) != 4:
            q, _ = self.joint_states()
            cmd[:2] = ahead[self.nq:self.nq + 2]
            cmd[2:] = (ahead[3:self.nq] - q[3:]) / dt
        return original(self, cmd, *args, **kwargs)

    robot_class.command_velocity = command_velocity


def hook_humans():
    agent_class = type_of_agents()
    original = agent_class.command_velocity

    def command_velocity(self, cmd_vel, *args, **kwargs):
        sim = SIM["sim"]
        if self is sim.agents[0]:
            SIM["cmd"] = SIM["orca"].predict(sim.robot, sim.agents)
        return original(self, SIM["cmd"][sim.agents.index(self)], *args, **kwargs)

    agent_class.command_velocity = command_velocity


def type_of_agents():
    return simulation.Agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--humans", choices=("upstream", "orca"), default="upstream")
    parser.add_argument("--stop-at-goal", nargs=3, type=float, default=None)
    parser.add_argument("--robot-interface", action="store_true")
    parser.add_argument("--no-sleep", action="store_true",
                        help="skip the time.sleep() of the loop; the simulation is in lock step, so only wall time changes")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    hook_control(HTMPC.HTMPCBase)
    hook_control(WholeBody.HTMPCBase)
    hook_simulation(args.stop_at_goal, args.humans, args.robot_interface)
    if args.robot_interface:
        hook_robot()
    if args.humans == "orca":
        hook_humans()
    if args.no_sleep:
        time.sleep = lambda _seconds: None

    scripts = os.path.join(os.environ["WORKSPACE"], "sm2ith_bmpc", "sm2ith_run", "scripts")
    os.chdir(scripts)
    sys.argv = ["simulations.py", "--config", args.config]
    start = time.time()
    error = ""
    try:
        runpy.run_path(os.path.join(scripts, "simulations.py"), run_name="__main__")
    except Exception as exc:  # recorded: a crash of the simulation is a result
        error = f"{type(exc).__name__}: {exc}"
        print("[run_sim] simulations.py failed:", error)
    np.savez_compressed(os.path.join(args.out, "trajectory.npz"), **{k: np.array(v) for k, v in REC.items()})
    info = {"config": args.config, "humans": args.humans, "end": SIM.get("end", "crash"), "error": error,
            "wall_s": round(time.time() - start, 1), "steps": len(REC["solve_s"])}
    with open(os.path.join(args.out, "info.json"), "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=1)
    print("[run_sim]", json.dumps(info))
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
