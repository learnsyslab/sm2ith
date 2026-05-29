import argparse
import datetime
import time
import os
from pathlib import Path

import numpy as np
from spatialmath.base import rotz

import sm2ith_control.HTMPC as HTMPC
import sm2ith_control.WholeBody as WholeBody
import sm2ith_plan.TaskManager as TaskManager
from sm2ith_simulator import simulation
from sm2ith_simulator.orca import ORCA
from sm2ith_utils import parsing


def planner_coord_transform(q, ree, planners):
    R_wb = rotz(q[2])
    for planner in planners:
        P = np.zeros(3)
        if planner.frame_id == "base":
            P = np.hstack((q[:2], 0))
        elif planner.frame_id == "EE":
            P = ree

        if planner.__class__.__name__ == "EESimplePlanner":
            planner.target_pos = R_wb @ planner.target_pos + P
        elif planner.__class__.__name__ == "EEPosTrajectoryCircle":
            planner.c = R_wb @ planner.c + P
            planner.plan["p"] = planner.plan["p"] @ R_wb.T + P

        elif planner.__class__.__name__ == "BaseSingleWaypoint":
            planner.target_pos = (R_wb @ np.hstack((planner.target_pos, 0)))[:2] + P[:2]
        elif planner.__class__.__name__ == "BasePosTrajectoryCircle":
            planner.c = R_wb[:2, :2] @ planner.c + P[:2]
            planner.plan["p"] = planner.plan["p"] @ R_wb[:2, :2].T + P[:2]
        elif planner.__class__.__name__ == "BasePosTrajectoryLine":
            planner.plan["p"] = planner.plan["p"] @ R_wb[:2, :2].T + P[:2]

def main():
    np.set_printoptions(precision=3, suppress=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to configuration file.")
    parser.add_argument(
        "--video",
        nargs="?",
        default=None,
        const="",
        help="Record video. Optionally specify prefix for video directory.",
    )
    parser.add_argument("--ctrl_config", type=str, default="default",
                        help="controller config. This overwrites the yaml settings in config if not set to default")
    parser.add_argument("--planner_config", type=str, default="default",
                        help="plannner config. This overwrites the yaml settings in config if not set to default")
    parser.add_argument("--logging_sub_folder", type=str, default="default",
                        help="save data in a sub folder of logging director")
    parser.add_argument("--GUI", action="store_true",
                        help="Pybullet GUI. This overwrites the yaml settings")
    args = parser.parse_args() 

    # load configuration and overwrite with args
    config = parsing.load_config(args.config)
    if args.ctrl_config != "default":
        ctrl_config = parsing.load_config(args.ctrl_config)
        config = parsing.recursive_dict_update(config, ctrl_config)
    if args.planner_config != "default":
        planner_config = parsing.load_config(args.planner_config)
        config = parsing.recursive_dict_update(config, planner_config)

    if args.logging_sub_folder != "default":
        config["logging"]["log_dir"] = os.path.join(config["logging"]["log_dir"], args.logging_sub_folder)

    if args.GUI:
        config["simulation"]["pybullet_connection"] = "GUI"

    # modify config (planner_config modified later)
    if not config["controller"]["sicnav"]["enabled"]: # don't spawn agents if sicnav is false
        config["simulation"]["agents"]["spawn"] = False
    # export name of the ROS2 package path
    project_folder_path = parsing.get_absolute_folder_path(args.config)
    config["controller"]["project_folder_path"] = project_folder_path
    config["simulation"]["project_folder_path"] = project_folder_path

    sim_config = config["simulation"]
    ctrl_config = config["controller"]
    planner_config = ctrl_config["planner"]

    # Simulator
    timestamp = datetime.datetime.now()
    sim = simulation.BulletSimulation(
        config=sim_config, timestamp=timestamp, cli_args=args
    )
    robot  = sim.robot
    agents = sim.agents

    # orca simulation
    orca = ORCA(robot, agents, time_step=sim_config["timestep"])

    # overwrite initial EE and base posiiton for planner
    ee_curr_pos,   _ = robot.link_pose()
    base_curr_pos, _ = robot.link_pose(-1)
    num_planners = len(planner_config["tasks"])
    for i, task in enumerate(planner_config["tasks"]):
        if "EE" in task["planner_type"]:
            planner_config["tasks"][i]["initial_pos"] = ee_curr_pos
            planner_config["tasks"][i]["target_pos"] += ee_curr_pos
        elif "Base" in task["planner_type"]:
            planner_config["tasks"][i]["initial_pos"] = base_curr_pos[:2]
            planner_config["tasks"][i]["target_pos"] += base_curr_pos[:2]
    planner_config["dt"] = ctrl_config["dt"]
    sicnav_enabled = config["controller"]["sicnav"]["enabled"]
    # overwrite initial robot configuration
    robot_states = robot.joint_states()
    ctrl_config["home"] = robot_states[0].copy()
    if sicnav_enabled:
        agents_states = [agents[i].joint_states() for i in range(sim.num_agents)]
        ctrl_config["x0_agents"] = agents_states
    # Stack of Tasks
    sot_class = getattr(TaskManager, planner_config["sot_type"])
    sot = sot_class(planner_config)

    # Controller
    control_class = getattr(HTMPC, ctrl_config["type"], None)
    if control_class is None:
        control_class = getattr(WholeBody, ctrl_config["type"], None)
    # initialize controller
    controller = control_class(ctrl_config)

    # initial time
    t = 0.0

    # data folder path
    log_dir = os.path.join(config["simulation"]["project_folder_path"], config["logging"]["log_dir"])
    timestamp = datetime.datetime.now()
    dir_name = ctrl_config["type"] + "_" + timestamp.strftime("%Y-%m-%d_%H-%M-%S") + "_sim"
    dir_path = Path(os.path.join(log_dir, dir_name))
    # generate folder to save data
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    # variables dimension
    nx = sim_config["robot"]["dims"]["x"]
    nu = sim_config["robot"]["dims"]["u"]

    # bools
    save_variables = config["logging"]["save_variables"]

    # initialize list of variables to save
    xr_log = []
    xa_log = []
    ur_log = []
    ua_log = []
    xr_mpc_log = []
    xa_mpc_log = []
    ur_mpc_log = []
    ua_mpc_log = []
    ee_log =   []
    ee_ref_log = []
    base_log =   []
    base_ref_log = []
    f_ctrl_log = []
    time_stamp_log = []
    intermediate_x_mpc_log = []

    agents_states = None
    agents_list = config["simulation"]["agents"]["items"]
    agent_model = config["controller"]["sicnav"]["agent_model"]
    u_robot = np.zeros(nu)

    try:
        while t <= sim.duration:
            # open-loop command
            robot_states = robot.joint_states()
            if sicnav_enabled:
                agents_states = [agents[i].joint_states() for i in range(sim.num_agents)]
            planners, planner_indices = sot.getPlanners(num_planners=num_planners)

            t0 = time.perf_counter()
            u_cmd, x_mpc, u_mpc, ee_mpc, base_mpc, status, intermediate_x_mpc_list = controller.control(
                t, 
                robot_states, 
                planners,
                agents_states=agents_states,
                planner_indices=planner_indices,
            )
            t1 = time.perf_counter()

            if sicnav_enabled:
                u_robot += u_cmd[:nu] * sim.timestep
            else:
                u_robot += u_cmd * sim.timestep

            # send command to robot
            robot.command_velocity(u_robot)
            # send agent commands for simulation
            if sicnav_enabled:
                ua_cmd = []
                if agent_model == "cvmm" or agent_model == "react":
                    for i, agent in enumerate(agents):
                        ua_cmd.append(agents_list[i]["vel"])
                elif agent_model == "orca":
                    ua_cmd = orca.predict(robot, agents)
                for i, agent in enumerate(agents):
                    agent.command_velocity(ua_cmd[i])
            # perform a step in the simulator
            t, _ = sim.step(t, step_robot=False)
            ee_curr_pos, ee_cur_orn = robot.link_pose()
            base_curr_pos, _ = robot.link_pose(-1)
            ee_states = (ee_curr_pos, ee_cur_orn)
            states = {"base": (robot_states[0][:3], robot_states[1][:3]), "EE": ee_states}

            sot.update(t, states)

            # draw trajectory for the agents
            if sicnav_enabled:
                for i, agent in enumerate(agents):
                    idx_a = robot.nx + i * agent.nx
                    agent_traj = x_mpc[:, idx_a:idx_a + 2]
                    if ctrl_config["draw_agent_trajectory"]:
                        sim.draw_trajectory(agent_traj)
            # log
            r_ew_wd = []
            r_bw_wd = []
            for planner in planners:
                if planner.type == "EE":
                    if planner.name == "PartialPlanner":
                        r_ew_wd, _ = planner.getTrackingPoint(t, robot_states)
                    else:
                        r_ew_wd, _ = planner.getTrackingPoint(t, robot_states)
                elif planner.type == "base":
                    if planner.name == "PartialPlanner":
                        r_bw_wd, _ = planner.getTrackingPoint(t, robot_states)
                    else:
                        r_bw_wd, _ = planner.getTrackingPoint(t, robot_states)

            # store data
            if save_variables:
                # time for compute control action
                f_ctrl_log.append(1/(t1 - t0))
                # save_timestamp
                time_stamp_log.append(t)
                # EE: log and reference
                ee_log.append(ee_mpc[0,:])
                ee_ref_log.append(r_ew_wd.copy())
                # Base: log and reference
                base_log.append(base_mpc[0])
                base_ref_log.append(r_bw_wd.copy())
                # (robot, agents) state and control inputs
                xr_log.append(np.hstack(robot_states)) 
                if sicnav_enabled: 
                    xa_log.append(np.hstack(agents_states).flatten())
                    ur_log.append(u_robot.copy())
                    xr_mpc_log.append(x_mpc[:, :nx].copy())
                    xa_mpc_log.append(x_mpc[:, nx:].copy())
                    ur_mpc_log.append(u_mpc[:, :nu].copy())
                    ua_mpc_log.append(u_mpc[:, nu:].copy())
                else:
                    ur_log.append(u_cmd.copy())
                    ur_mpc_log.append(u_robot.copy())
                    xr_mpc_log.append(x_mpc.copy())
                # save intermediate solutions from HTMPC 
                intermediate_x_mpc_log.append(intermediate_x_mpc_list)

            time.sleep(sim.timestep)

    # when SIGINT is received, save the data if enabled 
    except (KeyboardInterrupt, SystemExit):
        if config["logging"]["save_variables"]:
            dir_path.mkdir(parents=True)
            # dir_path = log_dir
            np.savez(os.path.join(dir_path, "xr_log.npz"), xr_log=xr_log)
            np.savez(os.path.join(dir_path, "xa_log.npz"), xa_log=xa_log)
            np.savez(os.path.join(dir_path, "ur_log.npz"), ur_log=ur_log)
            np.savez(os.path.join(dir_path, "ua_log.npz"), ua_log=ua_log)
            np.savez(os.path.join(dir_path, "xr_mpc_log.npz"), xr_mpc_log=xr_mpc_log)
            np.savez(os.path.join(dir_path, "xa_mpc_log.npz"), xa_mpc_log=xa_mpc_log)
            np.savez(os.path.join(dir_path, "ur_mpc_log.npz"), ur_mpc_log=ur_mpc_log)
            np.savez(os.path.join(dir_path, "ua_mpc_log.npz"), ua_mpc_log=ua_mpc_log)
            np.savez(os.path.join(dir_path, "ee_log.npz"),     ee_log=ee_log)
            np.savez(os.path.join(dir_path, "ee_ref_log.npz"), ee_ref_log=ee_ref_log)
            np.savez(os.path.join(dir_path, "base_log.npz"),     base_log=base_log)
            np.savez(os.path.join(dir_path, "base_ref_log.npz"), base_ref_log=base_ref_log)
            np.savez(os.path.join(dir_path, "f_ctrl_log.npz"), f_ctrl_log=f_ctrl_log)

if __name__ == "__main__":
    main()
