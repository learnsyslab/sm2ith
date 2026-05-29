import copy
import numpy as np
import threading
import rclpy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseArray, Pose
from spatialmath.base import rotz
from tf_transformations import quaternion_from_euler

from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_plan.src.sm2ith_plan.PlanBaseClass import Planner, TrajectoryPlanner
from sm2ith_utils.parsing import parse_number
from sm2ith_utils.math import wrap_pi_scalar
from sm2ith_utils.trajectory_generation import sqaure_wave

class BaseSingleWaypoint(Planner):

    def __init__(self, planner_params):
        super().__init__(name=planner_params["name"],
                         type="base",
                         ref_type="waypoint",
                         ref_data_type="Vec2",
                         frame_id=planner_params["frame_id"])

        self.target_pos = np.array(planner_params["target_pos"])
        self.tracking_err_tol = np.array(planner_params["tracking_err_tol"])
        self.intermidiate_target_pos = self.target_pos.copy()
        if "repeat_indefinitely" in planner_params.keys():
            self.repeat_indefinitely = planner_params["repeat_indefinitely"]
        else:
            self.repeat_indefinitely = False
        self.finished = False
        return



    def getTrackingPoint(self, t, robot_states=None):
        if robot_states is not None:
            self.regeneratePlanCurrentState(robot_states[0][:2])
        return self.intermidiate_target_pos, np.zeros(2)

    def checkFinished(self, t, states):
        if self.repeat_indefinitely:
            return False
        base_curr_pos = states[0][:2]
        err = np.linalg.norm(self.target_pos - base_curr_pos)
        if err < self.tracking_err_tol and not self.finished:
            self.py_logger.info(self.name + " planner finished.")
            self.finished = True
        return self.finished

    def reset(self):
        self.finished = False
        self.py_logger.info(self.name + " planner reset.")
        return


    def regeneratePlanCurrentState(self, state):
        """Generate target positions depending on the final target position and the current state of the robot."""
        initial_pos = state[:2]
        cruise_speed = 0.5
        dt = 0.1
        time_instant = 1. # sec
        target_pos = self.target_pos
        T = np.linalg.norm(initial_pos - target_pos) / cruise_speed

        # Generate time steps
        ts = np.linspace(0, T, int(T/dt)).reshape((-1, 1))
        if ts.shape[0] == 0:
            self.intermediate_target_pos = self.target_pos.copy()
        else:
            idx = np.argmin(np.abs(ts - time_instant)) if T >= time_instant else -1 # sample the trajectory at specific time instant
            n = (target_pos - initial_pos) / np.linalg.norm(initial_pos - target_pos)
            self.intermidiate_target_pos = n * ts[idx] * cruise_speed + initial_pos
        return

    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "Base Position"
        config["planner_type"] = "BaseSingleWaypoint"
        config["frame_id"] = "base"
        config["target_pos"] = [0, 0]
        config["tracking_err_tol"] = 0.02
        return config



class BaseCyclicWaypoint(Planner):
    def __init__(self, planner_params):
        super().__init__(
            name=planner_params["name"],
            type="base",
            ref_type="waypoint",
            ref_data_type="Vec2",
            frame_id=planner_params["frame_id"]
        )
        # NOTE: hardcoded parameters in the regeneratePlanCurrentState function
        self.target_pos = np.array(planner_params["target_pos"])
        self.tracking_err_tol = np.array(planner_params["tracking_err_tol"])
        self.intermidiate_target_pos = self.target_pos.copy()
        self.cyclic_task_axis = planner_params["cyclic_task_axis"]
        assert self.cyclic_task_axis in ["x", "y"], "Invalid cyclic task axis"
        self.finished = False
        return


    def getTrackingPoint(self, t, robot_states=None):
        if robot_states is not None:
            self.regeneratePlanCurrentState(robot_states[0][:2])
        return self.intermidiate_target_pos, np.zeros(2)


    def checkFinished(self, t, states, x_target=3, y_target=1.5):
        base_curr_pos = states[0][:2]
        err = np.linalg.norm(self.target_pos - base_curr_pos)
        if err < self.tracking_err_tol and not self.finished:
            if self.cyclic_task_axis == "x":
                self.target_pos[0] = -np.sign(self.target_pos[0]) * x_target
            elif self.cyclic_task_axis == "y":
                self.target_pos[1] = -np.sign(self.target_pos[1]) * y_target
            else:
                raise ValueError("Invalid cyclic task axis")
        # NEVER finish, you are a cyclic queen
        return False

    def reset(self):
        self.finished = False
        self.py_logger.info(self.name + " planner reset.")

    def regeneratePlanCurrentState(self, initial_pos):
        """Generate target positions depending on the final target position and the current state of the robot."""
        dt = 0.1
        cruise_speed = 0.5
        time_instant = 1. # sec
        target_pos = self.target_pos
        T = np.linalg.norm(initial_pos - target_pos) / cruise_speed

        # Generate time steps
        ts = np.linspace(0, T, int(T/dt)).reshape((-1, 1))
        if ts.shape[0] == 0:
            self.intermediate_target_pos = self.target_pos.copy()
        else:
            idx = np.argmin(np.abs(ts - time_instant)) if T >= time_instant else -1 # sample the trajectory at specific time instant
            n = (target_pos - initial_pos) / np.linalg.norm(initial_pos - target_pos)
            self.intermidiate_target_pos = n * ts[idx] * cruise_speed + initial_pos
        return

    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "Base Position"
        config["planner_type"] = "BaseSingleWaypoint"
        config["frame_id"] = "base"
        config["target_pos"] = [0, 0]
        config["tracking_err_tol"] = 0.02
        return config
    

class BaseSingleWaypointPose(Planner):

    def __init__(self, planner_params):
        super().__init__(name=planner_params["name"],
                         type="base",
                         ref_type="waypoint",
                         ref_data_type="SE2",
                         frame_id=planner_params["frame_id"])

        self.target_pose = np.array(planner_params["target_pose"])
        self.tracking_err_tol = np.array(planner_params["tracking_err_tol"])

        self.finished = False
        return

    def getTrackingPoint(self, t, robot_states=None):
        return self.target_pose, np.zeros(3)

    def checkFinished(self, t, states):
        base_curr_pos = states[0]
        err = np.linalg.norm(self.target_pose - base_curr_pos)
        if err < self.tracking_err_tol and not self.finished:
            self.py_logger.info(self.name + " planner finished.")
            self.finished = True
        return self.finished

    def reset(self):
        self.finished = False
        self.py_logger.info(self.name + " planner reset.")
        return

    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "Base Pose"
        config["planner_type"] = "BaseSingleWaypointPose"
        config["frame_id"] = "base"
        config["target_pos"] = [0, 0, 0]
        config["tracking_err_tol"] = 0.02
        return config

class BasePosTrajectoryCircle(TrajectoryPlanner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                        type="base",
                        ref_type="trajectory",
                        ref_data_type="Vec2",
                        frame_id=config["frame_id"])

        self.tracking_err_tol = config["tracking_err_tol"]

        self.finished = False
        self.started = False
        self.start_time = 0

        self.T = config["period"]
        self.omega = np.pi * 2 / self.T
        self.c = np.array(config["center"])
        self.r = config["radius"]
        self.phi = parse_number(config["angular_offset"])
        self.round = int(config["round"])

        self.dt = config["dt"]
        self.N = int(self.T * self.round / self.dt)
        self.plan = self._generatePlan()
        return

    def _generatePlan(self):
        plan_pos = np.repeat([self.c], self.N, axis=0)

        ts = np.linspace(0, self.T * self.round, self.N)
        ptx = self.r * np.cos(self.omega * ts + self.phi)
        pty = self.r * np.sin(self.omega * ts + self.phi)

        plan_pos[:, 0] += ptx
        plan_pos[:, 1] += pty

        plan_vel = np.zeros_like(plan_pos)
        vx = -self.r * np.sin(self.omega * ts + self.phi) * self.omega
        vy = self.r * np.cos(self.omega * ts + self.phi) * self.omega
        plan_vel[:, 0] = vx
        plan_vel[:, 1] = vy
        return {"t": ts, "p": plan_pos, "v": plan_vel}

    def getTrackingPoint(self, t, robot_states=None):

        if self.started and self.start_time == 0:
            self.start_time = t
        te = t - self.start_time
        p, v = self._interpolate(te, self.plan)
        return p, v

    def checkFinished(self, t, states):
        base_curr_pos = states[0][:2]

        if t - self.start_time > self.T * (self.round - 1):
            if np.linalg.norm(base_curr_pos - self.plan[0]) < self.tracking_err_tol:
                self.finished = True
                self.py_logger.info(self.name + " Planner Finished")
        return self.finished

    def reset(self):
        self.finished = False
        self.started = False
        self.py_logger.info(self.name + " planner reset.")
        return

class BasePosTrajectoryLine(TrajectoryPlanner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                        type="base",
                        ref_type="trajectory",
                        ref_data_type="Vec2",
                        frame_id=config["frame_id"])

        self.tracking_err_tol = config["tracking_err_tol"]
        self.end_stop = config.get("end_stop", False)

        self.finished = False
        self.started = False
        self.start_time = 0

        self.initial_pos = np.array(config["initial_pos"])
        self.target_pos = np.array(config["target_pos"])
        self.cruise_speed = config["cruise_speed"]

        self.dt = config["dt"]
        self.plan = self._generatePlan()
        return
    
    def regeneratePlan(self):
        self.plan = self._generatePlan()
        self.start_time = 0
        return

    def _generatePlan(self):
        self.T = np.linalg.norm(self.initial_pos - self.target_pos) / self.cruise_speed

        ts = np.linspace(0, self.T, int(self.T/self.dt)).reshape((-1, 1))
        n = (self.target_pos - self.initial_pos) / np.linalg.norm(self.initial_pos - self.target_pos)
        plan_pos = n * ts * self.cruise_speed + self.initial_pos

        plan_vel = np.tile(n * self.cruise_speed, (int(self.T/self.dt), 1))
        return {'t': ts, 'p': plan_pos, 'v': plan_vel}

    def regeneratePlanCurrentState(self, state):
        initial_pos = state[:2]
        target_pos = self.target_pos
        self.T = np.linalg.norm(initial_pos - target_pos) / self.cruise_speed

        ts = np.linspace(0, self.T, int(self.T/self.dt)).reshape((-1, 1))
        n = (target_pos - initial_pos) / np.linalg.norm(initial_pos - target_pos)
        plan_pos = n * ts * self.cruise_speed + initial_pos

        plan_vel = np.tile(n * self.cruise_speed, (int(self.T/self.dt), 1))

        self.plan = {'t': ts, 'p': plan_pos, 'v': plan_vel}
        self.start_time = 0
        return self.plan
    
    def regeneratePlanFromEE(self, ee_plan):
        ee_p = ee_plan['p'][:,:2] # take only the x and y coordinates

        pos_diffs = np.diff(ee_p, axis=0)
        # normalize the differences, but if the norm is zero, use the previous value
        pos_diffs_norm = np.linalg.norm(pos_diffs, axis=1)
        # grab the indices where the norm is zero and use the previous value in the list 
        zero_norm_indices = np.where(pos_diffs_norm == 0)[0]
        for idx in zero_norm_indices:
            if idx > 0:
                pos_diffs[idx] = pos_diffs[idx - 1]
            else:
                pos_diffs[idx] = np.array([1, 0])
        # normalize the differences
        pos_diffs_norm = np.linalg.norm(pos_diffs, axis=1)
        pos_diffs_normmed = pos_diffs / pos_diffs_norm[:, np.newaxis]
        # rotate the pos_diffs_normed by pi/2 (opposite wrt EEPlanner) 
        pos_diffs_normmed_rotated = (rotz(np.pi/2)[:2,:2] @ pos_diffs_normmed.T).T

        # repeat the final value of pos_diffs_normmed_rotated to match the length of base_p
        if len(pos_diffs_normmed_rotated) < len(ee_p):
            pos_diffs_normmed_rotated = np.vstack((
                pos_diffs_normmed_rotated, 
                np.tile(
                    pos_diffs_normmed_rotated[-1],
                    (len(ee_p) - len(pos_diffs_normmed_rotated), 1)
                )
            ))

        # compute the new EE positions
        plan_pos = ee_p[:, :2] + pos_diffs_normmed_rotated * 0.75

        # also add a zero zero at the end of pos_diffs
        if len(pos_diffs) < len(ee_p):
            pos_diffs = np.vstack((pos_diffs, np.zeros((len(ee_p) - len(pos_diffs), 2))))

        # build the vel
        plan_vel = ee_plan['v'][:, :2]
        self.plan = {'p': plan_pos, 'v': plan_vel, 't': ee_plan['t']}
        return
    
    def getTrackingPoint(self, t, robot_states=None):

        if self.started and self.start_time == 0:
            self.start_time = t
        te = t - self.start_time
        p, v = self._interpolate(te, self.plan)
        return p, v

    def checkFinished(self, t, states):
        base_curr_pos = states[0][:2]
        base_curr_vel = states[1][:2]
        pos_cond = np.linalg.norm(base_curr_pos - self.plan['p'][-1]) < self.tracking_err_tol
        vel_cond = np.linalg.norm(base_curr_vel) < self.tracking_err_tol # 1e-2
        if (not self.end_stop and pos_cond) or (self.end_stop and pos_cond and vel_cond):
            self.finished = True
            self.py_logger.info(self.name + " Planner Finished Position error {}".format(np.linalg.norm(base_curr_pos - self.plan['p'][-1])))
        return self.finished

    def reset(self):
        self.finished = False
        self.start_time = 0
        self.py_logger.info(self.name + " planner reset.")
        return

    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "Base Position"
        config["planner_type"] = "BasePosTrajectoryLine"
        config["frame_id"] = "base"
        config["initial_pos"] = [0, 0]
        config["target_pos"] = [0, 0]
        config["cruise_speed"] = 0.5
        config["tracking_err_tol"] = 0.02
        return config

class BasePoseTrajectoryLine(TrajectoryPlanner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                        type="base",
                        ref_type="trajectory",
                        ref_data_type="SE2",
                        frame_id=config["frame_id"])
        self.tracking_err_tol = config["tracking_err_tol"]
        self.end_stop = config.get("end_stop", False)

        self.finished = False
        self.started = False
        self.start_time = 0

        self.initial_pose = np.array(config["initial_pose"])
        self.target_pose = np.array(config["target_pose"])
        self.cruise_speed = config["cruise_speed"]
        self.yaw_speed = config["yaw_speed"]

        self.dt = config["dt"]
        self.plan = self._generatePlan()
        return

    def regeneratePlan(self):
        self.plan = self._generatePlan()
        self.start_time = 0
        return

    def _generatePlan(self):
        initial_pos = self.initial_pose[:2]
        target_pos = self.target_pose[:2]
        initial_heading = wrap_pi_scalar(self.initial_pose[2])
        target_heading = wrap_pi_scalar(self.target_pose[2])
        T_pos = np.linalg.norm(initial_pos - target_pos) / self.cruise_speed
        ts = np.linspace(0, T_pos, int(T_pos/self.dt)).reshape((-1, 1))
        n = (target_pos - initial_pos) / np.linalg.norm(initial_pos - target_pos)
        plan_pos = n * ts * self.cruise_speed + initial_pos
        plan_vel = np.tile(n * self.cruise_speed, (int(T_pos/self.dt), 1))
        heading_diff = target_heading - initial_heading

        print("target_heading: {}, initial_heading: {}".format(target_heading, initial_heading))

        omega = np.sign(heading_diff) * self.yaw_speed
        if omega != 0:
            T_heading = heading_diff / omega
        else:
            T_heading = T_pos
        ts_heading = np.linspace(0, T_heading, int(T_heading/self.dt)).reshape((-1, 1))
        plan_heading = omega * ts_heading + initial_heading
        plan_omega = np.ones_like(plan_heading) * omega
        d = plan_pos.shape[0] - plan_heading.shape[0]
        if d > 0:
            padding = np.ones((d, 1)) * plan_heading[-1]
            plan_heading = np.vstack((plan_heading, padding))
            plan_omega = np.vstack((plan_omega, np.zeros((d, 1))))
            t = ts
        else:
            d = -d
            padding = np.ones((d, 2)) * plan_pos[-1]
            plan_pos = np.vstack((plan_pos, padding))
            plan_vel = np.vstack((plan_vel, np.zeros((d, 2))))
            t = ts_heading
        p = np.hstack((plan_pos, plan_heading))
        v = np.hstack((plan_vel, plan_omega))
        return {'t': t, 'p': p, 'v': v}
    
    def regeneratePlanCurrentState(self, state):
        initial_pos = state[:2]
        target_pos = self.target_pose[:2]
        initial_heading = wrap_pi_scalar(self.initial_pose[2])
        target_heading = wrap_pi_scalar(self.target_pose[2])
        T_pos = np.linalg.norm(initial_pos - target_pos) / self.cruise_speed
        ts = np.linspace(0, T_pos, int(T_pos/self.dt)).reshape((-1, 1))
        n = (target_pos - initial_pos) / np.linalg.norm(initial_pos - target_pos)
        plan_pos = n * ts * self.cruise_speed + initial_pos
        plan_vel = np.tile(n * self.cruise_speed, (int(T_pos/self.dt), 1))
        heading_diff = target_heading - initial_heading

        print("target_heading: {}, initial_heading: {}".format(target_heading, initial_heading))

        omega = np.sign(heading_diff) * self.yaw_speed
        if omega != 0:
            T_heading = heading_diff / omega
        else:
            T_heading = T_pos
        ts_heading = np.linspace(0, T_heading, int(T_heading/self.dt)).reshape((-1, 1))
        plan_heading = omega * ts_heading + initial_heading
        plan_omega = np.ones_like(plan_heading) * omega

        d = plan_pos.shape[0] - plan_heading.shape[0]
        if d > 0:
            padding = np.ones((d, 1)) * plan_heading[-1]
            plan_heading = np.vstack((plan_heading, padding))
            plan_omega = np.vstack((plan_omega, np.zeros((d, 1))))
            t = ts
        else:
            d = -d
            padding = np.ones((d, 2)) * plan_pos[-1]
            plan_pos = np.vstack((plan_pos, padding))
            plan_vel = np.vstack((plan_vel, np.zeros((d, 2))))
            t = ts_heading
        p = np.hstack((plan_pos, plan_heading))
        v = np.hstack((plan_vel, plan_omega))
        return {'t': t, 'p': p, 'v': v}


    def getTrackingPoint(self, t, robot_states=None):

        if self.started and self.start_time == 0:
            self.start_time = t
        te = t - self.start_time
        p, v = self._interpolate(te, self.plan)
        return p, v

    def checkFinished(self, t, states):
        base_curr_pose = states[0]
        base_curr_vel = states[1]
        pos_cond = np.linalg.norm(base_curr_pose - self.plan['p'][-1]) < self.tracking_err_tol
        vel_cond = np.linalg.norm(base_curr_vel) < 1e-2
        if (not self.end_stop and pos_cond) or (self.end_stop and pos_cond and vel_cond):
            self.finished = True
            self.py_logger.info(self.name + " Planner Finished Pose error {}".format(np.linalg.norm(base_curr_pose - self.plan['p'][-1])))
        return self.finished

    def reset(self):
        self.finished = False
        self.start_time = 0
        self.py_logger.info(self.name + " planner reset.")
        return

    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "Base Pose"
        config["planner_type"] = "BasePoseTrajectoryLine"
        config["frame_id"] = "base"
        config["initial_pose"] = [0, 0, 0]
        config["target_pose"] = [0, 0, 0]
        config["cruise_speed"] = 0.5
        config["yaw_speed"] = 0.5
        config["tracking_err_tol"] = 0.02
        return config
    
class BasePosTrajectorySqaureWave(TrajectoryPlanner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                        type="base",
                        ref_type="trajectory",
                        ref_data_type="Vec2",
                        frame_id=config["frame_id"])
        self.tracking_err_tol = config["tracking_err_tol"]

        self.finished = False
        self.started = False
        self.start_time = 0

        self.dt = config["dt"]
        self.plan = sqaure_wave(config["peak_pos"], config["valley_pos"], config["period"], config["round"], self.dt)
        return

    def getTrackingPoint(self, t, robot_states=None):
        if self.started and self.start_time == 0:
            self.start_time = t
        te = t - self.start_time
        p, v = self._interpolate(te, self.plan)
        return p, v

    def checkFinished(self, t, states):
        base_curr_pos = states[0][:2]

        if np.linalg.norm(base_curr_pos - self.plan['p'][-1]) < self.tracking_err_tol:
            self.finished = True
            self.py_logger.info(self.name + " Planner Finished")
        return self.finished

    def reset(self):
        self.finished = False
        self.started = False
        self.start_time = 0
        return

    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "Base Position"
        config["planner_type"] = "BasePosTrajectorySqaureWave"
        config["frame_id"] = "base"
        config["peak_pos"] = [0, 0]
        config["valley_pos"] = [0, 0]
        config["period"] = 10
        config["round"] = 1
        config["tracking_err_tol"] = 0.02
        return config
    
class ROSTrajectoryPlanner(TrajectoryPlanner):
    def __init__(self, config, name_space=""):
        super().__init__(name=config["name"],
                        type="base",
                        ref_type="path",
                        ref_data_type="SE2",
                        frame_id=config["frame_id"],)
        
        self.tracking_err_tol = config["tracking_err_tol"]
        self.end_stop = config.get("end_stop", False)

        self.finished = False
        self.started = False
        self.start_time = -1
        self.plan_available = False

        self.cruise_speed = config["cruise_speed"]
        self.yaw_speed = config["yaw_speed"]
        self.yaw_accel = config["yaw_accel"]

        self.ref_traj_duration = config["ref_traj_duration"]
        self.dt = config["dt"]
        self.traj_length = int(self.ref_traj_duration / self.dt)
        self.plan = {'t': np.zeros(1),
                     's': np.zeros(1),
                     'p': np.zeros((1, 3)),
                     'v': np.zeros((1, 3))}
        self.lock = threading.Lock()
        self.name_space = name_space
        topic_name = "/".join([name_space, "planned_global_path"])
        self.path_sub = rclpy.Subscriber(topic_name, Path, self._path_callback, queue_size=1)
        return

    def _generatePlan(self, start_time, raw_points, raw_headings):
        # given a set of path points and heading, generate a plan based on cruise speed
        # Compute cumulative distances along the path
        self.start_time = start_time

        # find the closest point on the path and truncate the path
        if self.robot_states is not None:
            base_curr_pos = self.robot_states[0][:2]
            dists_to_robot = np.linalg.norm(raw_points - base_curr_pos, axis=1)
            min_idx = np.argmin(dists_to_robot)
            #print('min dist to robot: ', np.min(dists_to_robot))
            if len(raw_points) - min_idx < 2:
                min_idx = max(0, len(raw_points) - 2)
                
            raw_points = raw_points[min_idx:, :]
            raw_headings = raw_headings[min_idx:]

        distances = np.linalg.norm(np.diff(raw_points, axis=0), axis=1)
        cumulative_distances = np.insert(np.cumsum(distances), 0, 0)

        # Total distance of the path
        total_distance = cumulative_distances[-1]

        # Resample the path based on constant velocity and dt
        time = np.arange(0, total_distance / self.cruise_speed, self.dt)
        if len(time) == 0:
            time = np.array([0])

        if len(time) < self.traj_length:
            # pad time by extrapolating with self.dt from last time
            time = np.append(time, np.arange(time[-1] + self.dt, self.ref_traj_duration, self.dt))
            # also pad raw_points and raw_headings with the last value
            raw_points = np.vstack((raw_points, np.tile(raw_points[-1], (self.traj_length - len(raw_points), 1))))
            raw_headings = np.append(raw_headings, np.tile(raw_headings[-1], (self.traj_length - len(raw_headings), 1)))
            # pad distances with 0
            distances = np.append(distances, np.zeros(self.traj_length - len(distances)))
            # pad cumulative_distances with the last value
            cumulative_distances = np.append(cumulative_distances, np.tile(cumulative_distances[-1], (self.traj_length - len(cumulative_distances))))

        time = time[:self.traj_length]
        points = raw_points[:self.traj_length, :]
        headings = raw_headings[:self.traj_length]

        new_x = np.interp(time * self.cruise_speed, cumulative_distances, points[:self.traj_length, 0]).reshape(-1, 1)
        new_y = np.interp(time * self.cruise_speed, cumulative_distances, points[:self.traj_length, 1]).reshape(-1, 1)

        # Interpolate the headings based on the new time samples
        new_desired_headings = np.interp(time * self.cruise_speed, cumulative_distances, headings).reshape(-1, 1)
        velocities = np.zeros((self.traj_length, 3))

        if self.robot_states is not None: # smooth the heading transition
            # Calculate actual headings by capping yaw change per time step
            current_yaw = self.robot_states[0][2]
            current_yaw_speed = self.robot_states[1][2]
            for i in range(self.traj_length-1):
                yaw_diff = wrap_pi_scalar(new_desired_headings[i] - current_yaw)

                # Compute the desired yaw speed
                desired_yaw_speed = yaw_diff / self.dt
                
                # Limit the yaw speed to the maximum allowed yaw speed
                if abs(desired_yaw_speed) > self.yaw_speed:
                    desired_yaw_speed = np.sign(desired_yaw_speed) * self.yaw_speed
        
                # Compute the required yaw acceleration to reach the desired yaw speed
                yaw_acc = (desired_yaw_speed - current_yaw_speed) / self.dt

                # Limit the yaw acceleration to the maximum allowed angular acceleration
                if abs(yaw_acc) > self.yaw_accel:
                    yaw_acc = np.sign(yaw_acc) * self.yaw_accel

                current_yaw_speed += yaw_acc * self.dt

                # Limit the yaw speed again (in case acceleration limit was applied)
                if abs(current_yaw_speed) > self.yaw_speed:
                    current_yaw_speed = np.sign(current_yaw_speed) * self.yaw_speed

                current_yaw += current_yaw_speed * self.dt
                current_yaw = wrap_pi_scalar(current_yaw)  # Keep heading in [-pi, pi]
                new_desired_headings[i] = current_yaw

                velocities[i,0] = (new_x[i+1] - new_x[i]) / self.dt
                velocities[i,1] = (new_y[i+1] - new_y[i]) / self.dt
                velocities[i,2] = current_yaw_speed

        poses = np.hstack((new_x, new_y, new_desired_headings))

        self.close_to_finish = self.robot_states and (poses[-1,:] == poses[-2,:]).all() and np.linalg.norm(self.robot_states[0][:2] - poses[-1,:2]) < 0.1 and np.abs(wrap_pi_scalar(self.robot_states[0][2] - poses[-1,2])) < 0.1

        return {'t': time,'s': time * self.cruise_speed, 'p': poses, 'v': velocities}

    def _path_callback(self, msg):
        time = msg.header.stamp.to_sec() # this is ros time in seconds
        path = np.array([[pose.pose.position.x, pose.pose.position.y] for pose in msg.poses]).reshape(-1, 2)
        heading = np.array([np.arctan2(2.0 * (pose.pose.orientation.w * pose.pose.orientation.z), 1.0 - 2.0 * (pose.pose.orientation.z * pose.pose.orientation.z)) for pose in msg.poses]) 

        plan = self._generatePlan(time, path, heading)

        self.lock.acquire()
        self.plan = copy.deepcopy(plan)
        self.lock.release()
        self.plan_available = True
        return

    def getTrackingPoint(self, t, robot_states):
        ps, vs = self.getTrackingPointArray(robot_states, 2, 0.1)
        return ps[0], vs[0]
    
    def getTrackingPointArray(self, robot_states, num_pts, dt, time_offset=0):
        base_curr_pos = robot_states[0][:2]
        # search for the closest point on the path
        min_dist = np.inf
        min_idx = 0
        self.lock.acquire()
        plan = copy.deepcopy(self.plan)
        self.lock.release()

        for i in range(len(plan['p'])):
            dist = np.linalg.norm(base_curr_pos - plan['p'][i][:2])
            if dist < min_dist:
                min_dist = dist
                min_idx = i

        s0 = plan['s'][min_idx]
        s = s0 + (time_offset + np.arange(num_pts) * dt) * self.cruise_speed
        pos = [np.interp(s, plan['s'], plan['p'][:,i]) for i in range(3)]
        vel = [np.interp(s, plan['s'], plan['v'][:,i]) for i in range(3)]

        pos = np.array(pos).T
        vel = np.array(vel).T
        return pos, vel

    def getTrackingPointByTime(self, t):
        te = t - self.start_time
        p, v = self._interpolate(te, self.plan)
        return p, v
    
    def getTrackingPointByStates(self, states):
        base_curr_pos = states[0][:2]
        # search for the closest point on the path
        min_dist = np.inf
        min_idx = 0
        for i in range(len(self.plan['p'])):
            dist = np.linalg.norm(base_curr_pos - self.plan['p'][i][:2])
            if dist < min_dist:
                min_dist = dist
                min_idx = i

        return self.plan['p'][min_idx], None

    def checkFinished(self, t, states):
        base_curr_pos = states[0]

        if np.linalg.norm(base_curr_pos - self.plan['p'][-1]) < self.tracking_err_tol:
            self.finished = True
        return self.finished

    def ready(self):
        return self.plan_available


    def reset(self):
        self.finished = False
        self.started = False
        self.start_time = -1
        self.plan_available = False

        self.plan = {'t': np.zeros(1),
                     's': np.zeros(1),
                     'p': np.zeros((1, 3)),
                     'v': np.zeros((1, 3))}
        return
    
class ROSTrajectoryPlannerOnDemand(ROSTrajectoryPlanner):
    def __init__(self, config):
        super().__init__(config)
        self.intermediate_waypoints = config["intermediate_waypoints"]
        self.num_seq = len(self.intermediate_waypoints)
        self.curr_waypoint_idx = self.num_seq-1

        self.wpts_pub = rclpy.Publisher("/target_waypoints_global_path", PoseArray, queue_size=1)
        self.rate = rclpy.Rate(10)
        self.regeneratePlan()
        return
    
    def publish_intermediate_waypoints(self):
        msg = PoseArray()
        waypoints = self.intermediate_waypoints[self.curr_waypoint_idx]
        for (i, wpt) in enumerate(waypoints):
            pose_msg = Pose()
            pose_msg.position.x = wpt[0]
            pose_msg.position.y = wpt[1]
            quat = quaternion_from_euler(0, 0, wpt[2])
            pose_msg.orientation.x = quat[0]
            pose_msg.orientation.y = quat[1]
            pose_msg.orientation.z = quat[2]
            pose_msg.orientation.w = quat[3]

            msg.poses.append(pose_msg)
        
        msg.header.frame_id = "my_world"
        msg.header.stamp = rclpy.Time()
        print("Publishing")
        self.wpts_pub.publish(msg)
        return
    
    def regeneratePlan(self, states=None):
        # if initializing, wait until publish
        if not self.ready():
            self.py_logger.info("Force Planner to wait before publishing.")

            for i in range(5):
                self.rate.sleep()
        
        self.curr_waypoint_idx += 1
        self.curr_waypoint_idx %= self.num_seq
        self.reset()

        while not self.ready():
            self.publish_intermediate_waypoints()
            self.rate.sleep()
        return

    def checkFinished(self, t, states):
        base_curr_pos = states[0]
        position_error = np.linalg.norm(base_curr_pos[:2] - self.intermediate_waypoints[self.curr_waypoint_idx][-1][:2])
        print("Position error: ", position_error)
        if position_error < self.tracking_err_tol:
            print("Finished waypoint {} with error {} at base pose {}".format(self.intermediate_waypoints[self.curr_waypoint_idx][-1], 
                                                                              position_error,
                                                                              base_curr_pos))
            self.finished = True
        return self.finished

    def getTrackingPointArray(self, robot_states, num_pts, dt, time_offset=0):
        pos, vel = super().getTrackingPointArray(robot_states, num_pts, dt, time_offset)
        # if called by controller
        if time_offset == 0:
            return pos, vel
        
        # if called by EELookahead
        end_point = self.plan['p'][-1]
        diff = np.linalg.norm(pos - end_point, axis=-1)
        end_point_idx = np.where(diff < 1e-3)[0]
        if end_point_idx.size > 0:
            waypoints = np.array(self.intermediate_waypoints[self.curr_waypoint_idx])
            dist = np.linalg.norm(waypoints[:, :2] - end_point[:2], axis=-1)
            curr_waypoint_idx = np.where(dist< 1e-1)[0]
            if curr_waypoint_idx.size == 1:
                next_waypoint_idx = min(curr_waypoint_idx+1, len(waypoints)-1)
                pos[end_point_idx] = waypoints[next_waypoint_idx]
                vel[end_point_idx] = np.zeros(3)
            else:
                self.py_logger.warning(
                    "Did not find end point {} in list #{} with dist {}".format(self.plan['p'][-1],
                    self.curr_waypoint_idx,
                    dist
                ))
        return pos, vel