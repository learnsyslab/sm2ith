import os
from pathlib import Path
import argparse
import datetime
import time
import threading
import numpy as np
from spatialmath.base import rotz
# ros2 python
import rclpy
from rclpy.node import Node
# lookup transforms
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from rclpy.duration import Duration
# msgs from ROS2
from visualization_msgs.msg import Marker, MarkerArray
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import Point
from std_msgs.msg import Float32MultiArray
# other package imports
from stretch_interface.stretch_interface import StretchInterface
from stretch_interface.agent_vicon_interface import AgentViconInterface
import sm2ith_control.HTMPC as HTMPC
import sm2ith_control.WholeBody as WholeBody
import sm2ith_plan.TaskManager as TaskManager
from sm2ith_control.robot import MobileManipulator3D
from sm2ith_utils import parsing



class ControllerROSNode(Node):
    def __init__(self, name = "stretch_controller"):
        super().__init__(name)

        np.set_printoptions(precision=3, suppress=True)
        # argv = rclpy.myargv(argv=sys.argv)
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", required=True, help="Path to configuration file.")
        parser.add_argument("--ctrl_config", type=str, default="default",
                            help="controller config. This overwrites the yaml settings in config if not set to default")
        parser.add_argument("--planner_config", type=str, default="default",
                            help="plannner config. This overwrites the yaml settings in config if not set to default")
        parser.add_argument("--logging_sub_folder", type=str, default="default",
                            help="save data in a sub folder of logging director")
        # args = parser.parse_args(argv[1:])
        args = parser.parse_args()

        # load configuration and overwrite with args
        self.config = parsing.load_config(args.config)
        if args.ctrl_config != "default":
            ctrl_config = parsing.load_config(args.ctrl_config)
            self.config = parsing.recursive_dict_update(self.config, ctrl_config)
        if args.planner_config != "default":
            planner_config = parsing.load_config(args.planner_config)
            self.config = parsing.recursive_dict_update(self.config, planner_config)

        if args.logging_sub_folder != "default":
            self.config["logging"]["log_dir"] = os.path.join(self.config["logging"]["log_dir"], args.logging_sub_folder)

        # export name of the ROS2 package path
        project_folder_path = parsing.get_absolute_folder_path(args.config)
        self.config["controller"]["project_folder_path"] = project_folder_path
        self.config["simulation"]["project_folder_path"] = project_folder_path

        self.ctrl_config = self.config["controller"]
        self.planner_config = self.ctrl_config["planner"]

        self.ctrl_rate = self.ctrl_config["ctrl_rate"]
        self.dt = 1.0 / self.ctrl_rate

        # interface for communication with the robot
        self.joint_names = self.ctrl_config["robot"]["joint_names"]
        self.localization = self.ctrl_config["robot"]["localization"]
        self.tool_link_name = self.ctrl_config["robot"]["tool_link_name"]
        self.base_link_name = self.ctrl_config["robot"]["base_link_name"]
        q_init = self.config["simulation"]["robot"]["home"]
        self.robot_interface = StretchInterface(
            joint_names=self.joint_names, 
            ctrl_freq=self.ctrl_rate,
            interp_freq=self.ctrl_config["cmd_pub_rate"],
            localization=self.localization,
            initial_config=q_init,
        )
        # wait for meaningful measurements
        while self.robot_interface.getJointState() is None or np.any(np.isnan(self.robot_interface.getJointState()[0].astype(float))):
            self.get_logger().info("Waiting for robot interface to be ready...")
            time.sleep(0.1)
        self.ctrl_config["home"] = self.robot_interface.getJointState()[0].copy()  # overvrite current home position

        # Controller
        control_class = getattr(HTMPC, self.ctrl_config["type"], None)
        if control_class is None:
            control_class = getattr(WholeBody, self.ctrl_config["type"], None)
        # initialize controller
        self.controller = control_class(self.ctrl_config)

        self.sicnav_enabled = self.ctrl_config["sicnav"]["enabled"]
        self.is_trajectory_tracking = self.ctrl_config["robot"]["is_trajectory_tracking"]
        self.agents_states = None
        if self.sicnav_enabled:
            # agents settings
            self.n_agents = self.ctrl_config["sicnav"]["n_agents"]
            self.agent_model = self.ctrl_config["sicnav"]["agent_model"] # {react, cvmm, orca}
            self.agents_limits = {}
            self.agents_limits["pos_low"] = self.ctrl_config["sicnav"]["pos_limits"]["lower"]
            self.agents_limits["pos_upp"] = self.ctrl_config["sicnav"]["pos_limits"]["upper"]
            self.agents_limits["vel_low"] = self.ctrl_config["sicnav"]["vel_limits"]["lower"]
            self.agents_limits["vel_upp"] = self.ctrl_config["sicnav"]["vel_limits"]["upper"]    
            # agent interface
            self.agent_green_hat = AgentViconInterface(
                ctrl_freq=self.ctrl_rate,
                name="tum_green_hat"
            )
            self.agents = [self.agent_green_hat]
            # if more than one agent, add the green hat
            if self.n_agents > 1:
                self.agent_blue_hat = AgentViconInterface(
                    ctrl_freq=self.ctrl_rate, 
                    name="tum_blue_hat"
                )
                self.agents.append(self.agent_blue_hat)
            if self.n_agents > 2:
                self.agent_red_hat = AgentViconInterface(
                    ctrl_freq=self.ctrl_rate,
                    name="tum_red_hat"
                )
                self.agents.append(self.agent_red_hat)
            states = np.array([agent.get2dState() for agent in self.agents])
            # wait for meaningful measurements
            while states is None or np.any(np.isnan(states.astype(float))):
                self.get_logger().info("Waiting for agent interfaces to be ready...")
                time.sleep(0.1)
                states = np.array([agent.get2dState() for agent in self.agents])

        # data folder path
        self.save_variables = self.config["logging"]["save_variables"] # bool for saving variables
        log_dir = os.path.join(self.config["simulation"]["project_folder_path"], self.config["logging"]["log_dir"])
        timestamp = datetime.datetime.now()
        dir_name = self.ctrl_config["type"] + "_" + timestamp.strftime("%Y-%m-%d_%H-%M-%S")
        self.dir_path = Path(os.path.join(log_dir, dir_name))
        # generate folder to save data
        if not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        # variables dimension
        self.nqr = self.ctrl_config["robot"]["dims"]["q"]
        self.nvr = self.ctrl_config["robot"]["dims"]["v"]
        self.nxr = self.ctrl_config["robot"]["dims"]["x"]
        self.nur = self.ctrl_config["robot"]["dims"]["u"]

        self.nx = self.nxr + self.controller.agents.nx if self.sicnav_enabled else self.nxr
        self.nu = self.nur + self.controller.agents.nu if self.sicnav_enabled else self.nur
        self.N_hor = int(self.ctrl_config['prediction_horizon']/self.ctrl_config["dt"])

        # variables to save
        self.xr_log = []
        self.xa_log = []
        self.ur_log = []
        self.ua_log = []
        self.xr_mpc_log = []
        self.xa_mpc_log = []
        self.ur_mpc_log = []
        self.ua_mpc_log = []
        self.ee_log =   []
        self.ee_ref_log = []
        self.base_log =   []
        self.base_ref_log = []
        self.f_ctrl_log = []
        self.time_stamp_log = []
        self.intermediate_x_mpc_log = []

        # publisher for visualization
        self.marker_array_pub = self.create_publisher(MarkerArray, name + "/ref_and_traj_marker_array", 10)
        self.cmd_vis_pub  = self.create_publisher(Float32MultiArray, name + "/command_visualization", 10)
        self.conf_vis_pub = self.create_publisher(Float32MultiArray, name + "/configuration_visualization", 10)

        # Initialize with larger cache and proper QoS
        self.tf_buffer = Buffer() # tf requires to spin
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # spin in another thread
        threading.Thread(target=self._spin_node, daemon=True).start()
        self.threading_lock = threading.Lock()        
        self.run()



    def run(self):
        # initialize robot model
        self.robot = MobileManipulator3D(self.ctrl_config)

        # wait for meaningful measurements
        ee_curr_pos = self.robot_interface.getLinkTranslation(self.tool_link_name)
        while ee_curr_pos is None or np.any(np.isnan(ee_curr_pos.astype(float))):
            self.get_logger().info("Waiting for robot interface to be ready...")
            time.sleep(0.1)
            ee_curr_pos = self.robot_interface.getLinkTranslation(self.tool_link_name)
        base_curr_pos = self.robot_interface.getLinkTranslation(self.base_link_name)
        while base_curr_pos is None or np.any(np.isnan(base_curr_pos.astype(float))):
            self.get_logger().info("Waiting for robot interface to be ready...")
            time.sleep(0.1)
            base_curr_pos = self.robot_interface.getLinkTranslation(self.base_link_name)
        
        # check if there are vicon objects to track for sequential tasks
        grasping_object_frame_position  = None
        releasing_object_frame_position = None
        for task in self.planner_config["tasks"]:
            if "Grasping" in task["name"]:
                self.threading_lock.acquire()
                grasping_object_frame = task["object_frame_name"]
                grasping_object_frame_position = self.get_transform("vicon/world", grasping_object_frame)
                self.threading_lock.release()
                self.ctrl_config["static_constraints"]["objects"][0]["object_pos"] = grasping_object_frame_position # grasping position
            elif "Releasing" in task["name"]:
                self.threading_lock.acquire()
                releasing_object_frame = task["object_frame_name"]
                releasing_object_frame_position = self.get_transform("vicon/world", releasing_object_frame)
                self.threading_lock.release()
                self.ctrl_config["static_constraints"]["objects"][1]["object_pos"] = releasing_object_frame_position # releasing position
        const_offset_vert = np.array([0.0, 0.0, 0.2])  # constant offset for EE tasks
        # change current and target positions
        for i, task in enumerate(self.planner_config["tasks"]):
            if "EE" in task["planner_type"]:
                self.planner_config["tasks"][i]["initial_pos"] = ee_curr_pos
                # self.planner_config["tasks"][i]["target_pos"] += ee_curr_pos
                if "Grasping" in task["name"]:
                    # get target from transform lookup
                    self.planner_config["tasks"][i]["target_pos"] = grasping_object_frame_position + const_offset_vert
                elif "Releasing" in task["name"]:
                    self.planner_config["tasks"][i]["target_pos"] = releasing_object_frame_position + const_offset_vert
            elif "Base" in task["planner_type"]:
                self.planner_config["tasks"][i]["initial_pos"] = base_curr_pos[:2]
                Rz_base_init = rotz(-45*np.pi/180)[:2, :2]
                scale_base_init = 0.7
                # self.planner_config["tasks"][i]["target_pos"] += base_curr_pos[:2]
                if "Grasp" in task["name"] and grasping_object_frame_position is not None:
                    wPbo = grasping_object_frame_position[:2] - base_curr_pos[:2]                    
                    const_offset = Rz_base_init @ wPbo / np.linalg.norm(wPbo) * scale_base_init
                    self.planner_config["tasks"][i]["target_pos"] = grasping_object_frame_position[:2] - const_offset
                if "Release" in task["name"] and releasing_object_frame_position is not None:
                    wPbo = releasing_object_frame_position[:2] - base_curr_pos[:2]
                    const_offset = Rz_base_init @ wPbo / np.linalg.norm(wPbo) * scale_base_init
                    self.planner_config["tasks"][i]["target_pos"] = releasing_object_frame_position[:2] - const_offset

        # define task manager
        planner_class = getattr(TaskManager, self.planner_config["sot_type"])
        self.planner_config["dt"] = self.ctrl_config["dt"]
        self.sot = planner_class(self.planner_config)

        for planner in self.sot.planners:
            print("planner target:{}".format(planner.getTrackingPoint(0)))

        # parameter for sequential tasks
        keep_gripper_closed  = False

        t0 = self.get_clock().now().nanoseconds / 1e9
        try:
            while rclpy.ok():
                t = self.get_clock().now().nanoseconds / 1e9
                t_next = t + self.dt
                # if measurements are not available, continue
                robot_states = self.robot_interface.getJointState()
                if robot_states is None or np.any(np.isnan(robot_states[0].astype(float))):
                    self.get_logger().warn("Robot states not available, skipping control step.")
                    self.robot_interface.stopBase()
                    continue
                # open-loop command
                if self.sicnav_enabled:
                    # get agents states
                    agents_states = [agent.get2dState() for agent in self.agents]
                    agents_goals  = [agent.getEstGoal() for agent in self.agents]
                    # if measurements are not available, continue
                    if (agents_states is None or any(state is None for state in agents_states) or
                        agents_goals is None or any(goal is None for goal in agents_goals)):
                        self.get_logger().warn("Agents states or goals not available, skipping control step.")
                        continue
                    self.agents_states = np.array(agents_states).reshape(-1, 4)
                self.threading_lock.acquire()
                # Update Task Manager
                ee_states = [
                    self.robot_interface.getLinkTranslation(self.tool_link_name),
                    self.robot_interface.getLinkLinearVelocity(self.tool_link_name)
                ]
                states = {"base": (robot_states[0][:3], robot_states[1][:3]), "EE": ee_states}
                planners, planner_indices = self.sot.getPlanners(num_planners=2)

                # NOTE: if sequential tasks, recompute references for planners
                if len(self.planner_config["tasks"]) > 2:
                    keep_gripper_closed = self.change_reference_for_sequential_tasks(t, planners, ee_states, planner_indices, grasping_object_frame_position, releasing_object_frame_position, grasping_object_frame, const_offset_vert, keep_gripper_closed)

                self.threading_lock.release()
                tc1 = time.perf_counter()
                # get_reference
                x0 = np.hstack((robot_states[0], robot_states[1], np.array(self.agents_states).flatten())) if (self.agents_states is not None and any(state is None for state in self.agents_states)) else np.hstack(robot_states)
                # u_cmd are ACCELERATION commands to be integrted
                if self.is_trajectory_tracking:
                    u_cmd, x_mpc, u_mpc, ee_mpc, base_mpc, status, intermediate_x_mpc_list = self.controller.control(t-t0, robot_states, planners, agents_states=self.agents_states, agents_goals=agents_goals, planner_indices=planner_indices)
                else:
                    u_cmd, x_mpc, u_mpc, ee_mpc, base_mpc, status, intermediate_x_mpc_list = self.controller.control(0, robot_states, planners, agents_states=self.agents_states, agents_goals=agents_goals, planner_indices=planner_indices)
                tc2 = time.perf_counter()
                self.controller_log.log(5, "Controller Run Time: {}".format(tc2 - tc1))
                self.controller_log.log(5, "Controller Frequency: {}".format(1/(tc2 - tc1)))

                if len(self.planner_config["tasks"]) > 2:
                    if keep_gripper_closed:
                        x_mpc[:, self.nqr-1] = -0.5  # set gripper position to closed
                        x_mpc[:, self.nqr-2] = -0.5  # set gripper position to closed
                        x_mpc[:, -1] = 0.  # set gripper position to closed
                        x_mpc[:, -2] = 0.  # set gripper position to closed
                    else:
                        x_mpc[:, self.nqr-1] = 0.5  # set gripper position to closed
                        x_mpc[:, self.nqr-2] = 0.5  # set gripper position to closed
                        x_mpc[:, -1] = 0.  # set gripper position to closed
                        x_mpc[:, -2] = 0.  # set gripper position to closed
                
                if status == 4: # if all STMPC failed, stop the robot
                    self.robot_interface.stopBase()
                else:
                    self.robot_interface.setMpcSolution(x_mpc, t, 1/self.ctrl_rate)

                # publish markers for rviz
                if len(self.planner_config["tasks"]) > 2:
                    self._publish_trajectory_data(x_mpc, planners, x0, t, grasping_object_frame, [grasping_object_frame_position, releasing_object_frame_position]) if self.is_trajectory_tracking \
                        else self._publish_trajectory_data(x_mpc, planners, x0, 0.0, grasping_object_frame, [grasping_object_frame_position, releasing_object_frame_position])
                else:
                    self._publish_trajectory_data(x_mpc, planners, x0, t) if self.is_trajectory_tracking \
                        else self._publish_trajectory_data(x_mpc, planners, x0, 0.0)

                # check if some task is finished
                self.threading_lock.acquire()
                self.sot.update(t, states)
                self.threading_lock.release()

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
                if self.save_variables:
                    # time for compute control action
                    self.f_ctrl_log.append(1/(tc2 - tc1))
                    # save_timestamp
                    self.time_stamp_log.append(t)
                    # EE: log and reference
                    self.ee_log.append(self.robot_interface.getLinkTranslation(self.tool_link_name))
                    self.ee_ref_log.append(r_ew_wd.copy())
                    # Base: log and reference
                    self.base_log.append(self.robot_interface.getLinkTranslation(self.base_link_name))
                    self.base_ref_log.append(r_bw_wd.copy())
                    # (robot, agents) state and control inputs
                    self.xr_log.append(np.hstack(robot_states)) 
                    if self.sicnav_enabled: 
                        self.xa_log.append(np.hstack(self.agents_states).flatten())
                        self.ur_log.append(u_cmd[:self.nur])
                        self.xr_mpc_log.append(x_mpc[:, :self.nxr].copy())
                        self.xa_mpc_log.append(x_mpc[:, self.nxr:].copy())
                        self.ur_mpc_log.append(u_mpc[:, :self.nur].copy())
                        self.ua_mpc_log.append(u_mpc[:, self.nur:].copy())
                    else:
                        self.ur_log.append(u_cmd.copy())
                        self.ur_mpc_log.append(u_cmd * self.dt)
                        self.xr_mpc_log.append(x_mpc.copy())
                    # save intermediate solutions from HTMPC 
                    self.intermediate_x_mpc_log.append(intermediate_x_mpc_list)

                self.get_logger().info(f"Controller run time: {tc2 - tc1} s")

                while self.get_clock().now().nanoseconds / 1e9 < t_next:
                    pass

        except KeyboardInterrupt:
            self.shutdown()
        return
    

    def prepareControlDictionary(self, q_next, dq_next):
        """Prepare control dictionary for the robot interface."""
        # u_cmd is an acceleration command
        # stretch accepts velocity commands for the base and position commands for the joints
        dim = len(self.joint_names)
        nq = len(q_next)
        u_base = dq_next[:2]
        u_dict = {}
        for i, name in enumerate(self.joint_names):
            u_dict[name] = q_next[nq-dim+i]       
        return u_base, u_dict


    def _make_marker(self, marker_type, id, rgba, scale, frame_id='vicon/world'):
        # make a visualization marker array for the occupancy grid
        m = Marker()
        m.header.frame_id = frame_id
        curr_time = self.get_clock().now().nanoseconds
        m.header.stamp = Time(sec=curr_time // 10**9, nanosec=curr_time % 10**9)
        m.id = id
        m.type = marker_type
        m.action = Marker.ADD
        m.scale.x = float(scale[0])
        m.scale.y = float(scale[1])
        m.scale.z = float(scale[2])
        m.color.r = float(rgba[0])
        m.color.g = float(rgba[1])
        m.color.b = float(rgba[2])
        m.color.a = float(rgba[3])
        lifetime_msg = Duration()
        lifetime_msg.sec = int(1 / self.ctrl_rate)
        lifetime_msg.nanosec = int((1 / self.ctrl_rate - lifetime_msg.sec) * 1e9)
        m.lifetime = lifetime_msg
        m.pose.orientation.w = float(1)
        return m


    def _publish_trajectory_data(self, x_mpc, planners, x0, t, grasping_object_frame=None, static_obstacles_list=None):
        dim = 2 # base + ee
        traj_color_robot = [0.12, 0.56, 1.0]
        colors = [traj_color_robot, traj_color_robot] + [[0, 1, 0], [0, 0, 1], [1, 0, 0]] # base + ee + agents (max3)
        if self.sicnav_enabled:
            dim += self.n_agents # base + ee + agents pos
            colors = colors[:dim+self.n_agents]  # only use colors for agents
        robot  = self.controller.robot  # controller object
        nxa = self.controller.agents.list[0].ssSymMdl["nx"]
        msg_sec  = int(1)
        msg_nsec = int(0)

        # create marker array
        marker_array = MarkerArray()
        id_counter = 0

        # static obstacle avoidance
        if static_obstacles_list is not None:
            static_color = [1.0, 1.0, 1.0]
            for i, obs in enumerate(static_obstacles_list):
                dim_obs = 2 * self.ctrl_config["static_constraints"]["objects"][i]["cylinder_rad"]
                marker = self._make_marker(Marker.CYLINDER, id_counter, rgba=static_color + [0.5], scale=[dim_obs, dim_obs, 0.8])
                id_counter += 1
                marker.pose.position = Point(x=float(obs[0]), y=float(obs[1]), z=float(0.4))
                lifetime_msg = Duration(sec=msg_sec, nanosec=msg_nsec)
                marker.lifetime = lifetime_msg
                marker_array.markers.append(marker)

        # grasping object
        if grasping_object_frame is not None:
            grasp_obj_pos = self.get_transform("vicon/world", grasping_object_frame)
            marker = self._make_marker(Marker.SPHERE, id_counter, rgba=[1, 0, 0, 1], scale=[0.22, 0.22, 0.22])
            id_counter += 1
            marker.pose.position = Point(x=float(grasp_obj_pos[0]), y=float(grasp_obj_pos[1]), z=float(grasp_obj_pos[2]))
            lifetime_msg = Duration(sec=msg_sec, nanosec=msg_nsec)
            marker.lifetime = lifetime_msg
            marker_array.markers.append(marker)

        # trajectories
        for idx in range(dim):
            marker = self._make_marker(Marker.SPHERE_LIST, id_counter, rgba=colors[idx] + [0.7], scale=[0.1, 0.1, 0.1])
            id_counter += 1
            marker.pose.position = Point(x=0.0, y=0.0, z=0.0)
            if idx == 0: # robot base
                base = [robot.kinSymMdls[self.base_link_name](xk[:self.nqr])[0] for xk in x_mpc]
                marker.points = [Point(x=float(pt[0]), y=float(pt[1]), z=0.0) for pt in base]
            elif idx == 1: # robot ee
                ee = [robot.kinSymMdls[self.tool_link_name](xk[:self.nqr])[0] for xk in x_mpc]
                for pt in ee:
                    marker.points.append(Point(x=float(pt[0]), y=float(pt[1]), z=float(pt[2])))
            else: # agents
                # visualize i-thagent
                dim_a = 2 * self.ctrl_config["sicnav"]["agents_radius"]
                marker_agent = self._make_marker(Marker.CYLINDER, id_counter, rgba=colors[idx] + [0.5], scale=[dim_a, dim_a, 1.8])
                id_counter += 1
                ag_i = self.nxr+(idx-2)*nxa
                pos_a = x_mpc[0, ag_i:ag_i+2] # its initial position
                marker_agent.pose.position = Point(
                    x=float(pos_a[0]), 
                    y=float(pos_a[1]), 
                    z=0.9
                )
                lifetime_msg = Duration(sec=msg_sec, nanosec=msg_nsec)
                marker_agent.lifetime = lifetime_msg
                marker_array.markers.append(marker_agent)
                # set agent position
                pos_a = [xk[ag_i:ag_i+2] for xk in x_mpc]
                for pt in pos_a:
                    marker.points.append(Point(x=float(pt[0]), y=float(pt[1]), z=0.0))
            
            # visualize trajectory
            lifetime_msg = Duration(sec=msg_sec, nanosec=msg_nsec)
            marker.lifetime = lifetime_msg
            marker_array.markers.append(marker)

        # list of ref for each task
        ref_list, _, _, frame_id_list = self.controller.get_reference(planners, x0, t)
        color = [0.5, 0.5, 0]
        for i, ref in enumerate(ref_list):
            marker = self._make_marker(Marker.SPHERE_LIST, id_counter, rgba=color + [1], scale=[0.05, 0.05, 0.05])
            id_counter += 1
            marker.pose.position = Point(x=0.0, y=0.0, z=0.0)
            if any("Base" in key and not "EE" in key for key in ref.keys()):  # robot base
                pos_key = next(key for key in ref.keys() if "Pos" in key)
                base = ref[pos_key]
                marker.points = [Point(x=float(pt[0]), y=float(pt[1]), z=0.0) for pt in base]
            elif any("EE" in key for key in ref.keys()):  # robot end-effector
                pos_key = next(key for key in ref.keys() if "Pos" in key)
                ee = []
                if frame_id_list[i] == "base_link":
                    for i in range(self.N_hor):
                        wpb_poo, wRb = self.robot.kinSymMdls[self.base_link_name](x_mpc[i, :self.nqr])
                        wpb = np.array([wpb_poo[0].toarray().item(), wpb_poo[1].toarray().item(), 0.0])
                        wRb = rotz(wRb.toarray().item())
                        bp_ee = ref[pos_key][i]
                        ee.append((wRb @ bp_ee) + wpb)
                else:
                    ee = ref[pos_key]
                marker.points = [Point(x=float(pt[0]), y=float(pt[1]), z=float(pt[2])) for pt in ee]
            # visualize trajectory
            lifetime_msg = Duration(sec=msg_sec, nanosec=msg_nsec)
            marker.lifetime = lifetime_msg
            marker_array.markers.append(marker)
        self.marker_array_pub.publish(marker_array)
        return
    
    def _publish_cmd_data(self, q_mpc):
        cmd_msg = Float32MultiArray()
        cmd_msg.data = list(q_mpc.flatten())
        self.cmd_vis_pub.publish(cmd_msg)

    def _publish_configuration_data(self, q):
        conf_msg = Float32MultiArray()
        conf_msg.data = list(q.flatten())
        self.conf_vis_pub.publish(conf_msg)

    def change_reference_for_sequential_tasks(self, t, planners, ee_states, planner_indices, grasping_object_frame_position, releasing_object_frame_position, grasping_object_frame, const_offset_vert, keep_gripper_closed):
        # (NOTE: hardcoded) replanning constantly the base reference point when we are more than 1 meter away
        rob_ref_replan = ee_states[0]
        scale_base_init = 0.7
        keep_base_ref_stat_at = 1.5
        Rz_base_init = rotz(-45*np.pi/180)[:2, :2]
        assert "Base" in self.planner_config["tasks"][0]["name"], "task 0 is base for sequential task for this function"
        assert "EE" in self.planner_config["tasks"][1]["name"] and "Base" not in self.planner_config["tasks"][1]["name"], "task 1 is EE for sequential task for this function"
        assert "Base" in self.planner_config["tasks"][2]["name"], "task 2 is base for sequential task for this function"
        if planner_indices[0] == 0: # base to grasp
            wPbo = grasping_object_frame_position[:2] - rob_ref_replan[:2]
            const_offset = Rz_base_init @ wPbo / np.linalg.norm(wPbo) * scale_base_init
            if np.linalg.norm(wPbo) > keep_base_ref_stat_at:
                planners[0].target_pos = grasping_object_frame_position[:2] - const_offset
        elif planner_indices[0] == 1: # ee grasping
            wPbo = releasing_object_frame_position[:2] - rob_ref_replan[:2]
            const_offset = Rz_base_init @ wPbo / np.linalg.norm(wPbo) * scale_base_init
            if np.linalg.norm(wPbo) > keep_base_ref_stat_at:
                planners[1].target_pos = releasing_object_frame_position[:2] - const_offset
            # change EE target
            new_ee_target = self.get_transform("vicon/world", grasping_object_frame)
            wPeo = new_ee_target - rob_ref_replan
            ee_const_offset = wPeo / np.linalg.norm(wPeo) * 0.0
            if np.linalg.norm(wPeo) > 0.25:
                planners[0].target_pos = new_ee_target + ee_const_offset + const_offset_vert
        elif planner_indices[0] == 2: # base to release
            wPbo = releasing_object_frame_position[:2] - rob_ref_replan[:2]
            const_offset = Rz_base_init @ wPbo / np.linalg.norm(wPbo) * scale_base_init
            if np.linalg.norm(wPbo) > keep_base_ref_stat_at:
                planners[0].target_pos = releasing_object_frame_position[:2] - const_offset
        # open and close the gripper for grasping tasks
        if "EE" in planners[0].name and "Base" not in planners[0].name:
            # change target for releasing task
            if "Grasping" in planners[0].name and planners[0].t_reached_target is not None and t - planners[0].t_reached_target >= 1.:
                keep_gripper_closed = True
                new_ee_target = self.get_transform("vicon/world", grasping_object_frame)
                new_ee_target[2] -= 0.02                        
                self.grasp_object(new_ee_target, planners[0])
            elif "Releasing" in planners[0].name and planners[0].t_reached_target is not None and t - planners[0].t_reached_target >= 1.:
                keep_gripper_closed = False
        return keep_gripper_closed

    def grasp_object(self, object_pos, planner):
        self.robot_interface.stop_publishing_interp = True
        ee_pos = self.robot_interface.getLinkTranslation(self.tool_link_name)
        while ee_pos is None:
            print("Waiting for ee state...")
            ee_pos = self.robot_interface.getLinkTranslation(self.tool_link_name)

        err_z =  ee_pos[2] - object_pos[2] 
        while err_z > 1e-3:
            print(f"While err_z is high {err_z}")
            qv = self.robot_interface.getJointState()
            ee_pos = self.robot_interface.getLinkTranslation(self.tool_link_name)
            if qv is None or ee_pos is None:
                print("Waiting for joint state...")
                continue
            q, v = qv
            err_z =  ee_pos[2] - object_pos[2] 
            if q[self.nqr-4] < -45*np.pi/180:  # gripper is already closed
                q[5] -= err_z # set lift height
            else:
                q[self.nqr-4] = -45*np.pi/180  # set pitch angle
            u_base, u_dict = self.prepareControlDictionary(q, np.zeros_like(v))
            self.robot_interface.sendJointCommands(u_dict)
            self.robot_interface.sendBaseCommands(u_base[0], u_base[1])
            time.sleep(0.5)

        qv = self.robot_interface.getJointState()
        while qv is None:
            print("Waiting for joint state...")
            qv = self.robot_interface.getJointState()
        q, v = qv
        while q[self.nqr-1] > -0.15:
            print("While gripper is open")
            qv = self.robot_interface.getJointState()
            if qv is None:
                print("Waiting for joint state...")
                continue
            q, v = qv
            q[self.nqr-1] = -0.5    # set gripper position to closed
            q[self.nqr-2] = -0.5    # set gripper position to closed
            u_base, u_dict = self.prepareControlDictionary(q, np.zeros_like(v))
            self.robot_interface.sendJointCommands(u_dict)
            self.robot_interface.sendBaseCommands(u_base[0], u_base[1])
            time.sleep(1.5)  # wait for gripper to close
        planner.externally_triggered_finished = True
        self.robot_interface.stop_publishing_interp = False
        return
     

    def shutdown(self):
        # save log data
        self.dir_path.mkdir(parents=True)
        np.savez(os.path.join(self.dir_path, "xr_log.npz"), xr_log=self.xr_log)
        np.savez(os.path.join(self.dir_path, "xa_log.npz"), xa_log=self.xa_log)
        np.savez(os.path.join(self.dir_path, "ur_log.npz"), ur_log=self.ur_log)
        np.savez(os.path.join(self.dir_path, "ua_log.npz"), ua_log=self.ua_log)
        np.savez(os.path.join(self.dir_path, "xr_mpc_log.npz"), xr_mpc_log=self.xr_mpc_log)
        np.savez(os.path.join(self.dir_path, "xa_mpc_log.npz"), xa_mpc_log=self.xa_mpc_log)
        np.savez(os.path.join(self.dir_path, "ur_mpc_log.npz"), ur_mpc_log=self.ur_mpc_log)
        np.savez(os.path.join(self.dir_path, "ua_mpc_log.npz"), ua_mpc_log=self.ua_mpc_log)
        np.savez(os.path.join(self.dir_path, "ee_log.npz"),     ee_log=self.ee_log)
        np.savez(os.path.join(self.dir_path, "ee_ref_log.npz"), ee_ref_log=self.ee_ref_log)
        np.savez(os.path.join(self.dir_path, "base_log.npz"),     base_log=self.base_log)
        np.savez(os.path.join(self.dir_path, "base_ref_log.npz"), base_ref_log=self.base_ref_log)
        np.savez(os.path.join(self.dir_path, "f_ctrl_log.npz"), f_ctrl_log=self.f_ctrl_log)
        np.savez(os.path.join(self.dir_path, "time_stamp_log.npz"), time_stamp_log=self.time_stamp_log)
        np.savez(os.path.join(self.dir_path, "intermediate_x_mpc_log.npz"), intermediate_x_mpc_log=self.intermediate_x_mpc_log)
        # save self.config into a yaml file
        parsing.save_config_to_yaml(self.config, os.path.join(self.dir_path, "config.yaml"))
        # deactivate streaming position for stretch
        self.robot_interface.deactivateStreamingPosition()
        # destroy node
        super().destroy_node()
        return
    

    def _spin_node(self):
        # Spin the node in a separate thread to handle transforms
        if not rclpy.ok():
            rclpy.init()
        executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
        executor.add_node(self)
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.1)


    def get_transform(self, target_frame, source_frame):
        try:
            # Get the latest available transform
            transform = self.tf_buffer.lookup_transform(
                target_frame,  # target frame
                source_frame,  # source frame
                rclpy.time.Time(),  # get latest available
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
            
            # Access transform components
            return np.array([
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z
            ])
            
        except TransformException as ex:
            self.get_logger().warn(
                f'Could not transform from {source_frame} to {target_frame}: {ex}')
            return None


if __name__ == "__main__":
    rclpy.init()
    node = ControllerROSNode()
    try:
        node.run()
    except:
        node.robot_interface.stopBase()
