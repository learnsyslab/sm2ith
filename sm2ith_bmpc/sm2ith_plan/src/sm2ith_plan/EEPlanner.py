import numpy as np
from spatialmath.base import rotz, rpy2r, tr2rpy

from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_plan.src.sm2ith_plan.PlanBaseClass import Planner, TrajectoryPlanner
from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_plan.src.sm2ith_plan.BasePlanner import ROSTrajectoryPlannerOnDemand
from sm2ith_utils.parsing import parse_number

from spatialmath.base import rotz


class EESimplePlanner(Planner):
    def __init__(self, planner_params):
        super().__init__(
            name=planner_params["name"],
            type="EE",
            ref_type="waypoint",
            ref_data_type="Vec3",
            frame_id=planner_params["frame_id"]
        )
        self.target_pos = np.array(planner_params["target_pos"])
        self.started = False
        self.finished = False
        self.reached_target = False
        self.t_reached_target = None
        self.hold_period = planner_params["hold_period"]
        self.never_finish = True if self.hold_period == "inf" else False
        self.tracking_err_tol = planner_params["tracking_err_tol"]
        return


    def getTrackingPoint(self, t, robot_states=None):
        return self.target_pos, np.zeros(3)
    

    def checkFinished(self, t, ee_states):
        if self.never_finish:
            return False
        ee_curr_pos = ee_states[0]
        if np.linalg.norm(ee_curr_pos - self.target_pos) > self.tracking_err_tol:
            if self.reached_target:
                self.reset()
            return self.finished
        if not self.reached_target:
            self.reached_target = True
            self.t_reached_target=t
            self.py_logger.info(self.name + " Planner Reached Target.")
            return self.finished
        if t - self.t_reached_target > self.hold_period:
            self.finished = True
            self.py_logger.info(self.name + " Planner Finished.")
        return self.finished


    def reset(self):
        self.reached_target = False
        self.t_reached_target = None
        self.finished = False
        self.started = False
        self.py_logger.info(self.name + " Planner Reset.")


    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "EE Position"
        config["planner_type"] = "EESimplePlanner"
        config["frame_id"] = "EE"
        config["target_pos"] = [0, 0, 0]
        config["hold_period"] = 3.
        config["tracking_err_tol"] = 0.02

        return config

class EESimpleGraspPlanner(Planner):
    def __init__(self, planner_params):
        super().__init__(
            name=planner_params["name"],
            type="EE",
            ref_type="waypoint",
            ref_data_type="Vec3",
            frame_id=planner_params["frame_id"]
        )
        self.target_pos = np.array(planner_params["target_pos"])
        self.started = False
        self.finished = False
        self.externally_triggered_finished = False
        self.reached_target = False
        self.t_reached_target = None
        self.hold_period = planner_params["hold_period"]
        self.never_finish = True if self.hold_period == "inf" else False
        self.tracking_err_tol = planner_params["tracking_err_tol"]
        return


    def getTrackingPoint(self, t, robot_states=None):
        return self.target_pos, np.zeros(3)
    

    def checkFinished(self, t, ee_states):
        if self.never_finish:
            return False
        ee_curr_pos = ee_states[0]
        err_norm = np.linalg.norm(ee_curr_pos[:2] - self.target_pos[:2])
        print(f"{self.name} Planner Tracking Error: {err_norm:.4f}")
        print(f"{self.name} Planner Tracking Tol  : {self.tracking_err_tol:.4f}")
        if err_norm > self.tracking_err_tol and not self.externally_triggered_finished:
            if self.reached_target:
                self.reset()
            return False
        if err_norm < self.tracking_err_tol and not self.reached_target:
            self.reached_target = True
            self.t_reached_target=t
            self.py_logger.error(self.name + " Planner Reached Target.")
            return self.finished
        self.py_logger.warning(f"{self.name} Planner Reached Target at t={t:.2f}.")
        if t - self.t_reached_target > self.hold_period:
            self.finished = True
            self.py_logger.info(self.name + " Planner Finished.")
        return self.finished


    def reset(self):
        self.reached_target = False
        self.t_reached_target = None
        self.finished = False
        self.started = False
        self.py_logger.info(self.name + " Planner Reset.")


    @staticmethod
    def getDefaultParams():
        config = {}
        config["name"] = "EE Position"
        config["planner_type"] = "EESimplePlanner"
        config["frame_id"] = "EE"
        config["target_pos"] = [0, 0, 0]
        config["hold_period"] = 3.
        config["tracking_err_tol"] = 0.02
        return config


class EEPosTrajectoryCircle(Planner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                         type="EE", 
                         ref_type="trajectory", 
                         ref_data_type="Vec3",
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
        self.plane_id = config["plane_id"]

        self.dt = config["dt"]
        self.N = int(self.T * self.round / self.dt)
        self.plan = self._generatePlan()
        return


    def _generatePlan(self):
        ts = np.linspace(0, self.T * self.round, self.N)
        pt1 = self.r * np.cos(self.omega * ts + self.phi)
        pt2 = self.r * np.sin(self.omega * ts + self.phi)
        pt = [pt1, pt2]
        plan_pos = np.repeat([self.c], self.N, axis=0)

        for i, pid in enumerate(self.plane_id):
            plan_pos[:, pid] += pt[i]

        v1 = -self.r * np.sin(self.omega * ts + self.phi) * self.omega
        v2 = self.r * np.cos(self.omega * ts + self.phi) * self.omega
        v = np.array([v1, v2])
        plan_vel = np.zeros_like(plan_pos)

        for i, pid in enumerate(self.plane_id):
            plan_vel[:, pid] += v[i]
        return {"p": plan_pos, "v": plan_vel}

    def _interpolate(self, t, plan, dt):
        plan_len = len(plan["p"])
        indx = int(t / dt)
        if indx > plan_len-2:
            return plan['p'][-1], np.zeros_like(plan['p'][-1])
        elif indx < 0:
            return plan['p'][0], np.zeros_like(plan['p'][0])

        p0 = plan["p"][indx]
        p1 = plan["p"][indx + 1]
        p = (p1 - p0) / dt * (t - indx * dt) + p0

        v0 = plan["v"][indx]
        v1 = plan["v"][indx + 1]
        v = (v1 - v0) / dt * (t - indx * dt) + v0
        return p, v

    def getTrackingPoint(self, t, robot_states=None):
        if self.started and self.start_time == 0:
            self.start_time = t
        te = t - self.start_time
        p, v = self._interpolate(te, self.plan, self.dt)
        return p, v

    def checkFinished(self, t, ee_states):
        ee_curr_pos = ee_states[0]
        if t - self.start_time > self.T * (self.round - 1):
            if np.linalg.norm(ee_curr_pos - self.plan[0]) < self.tracking_err_tol:
                self.finished = True
                self.py_logger.info(self.name + " Planner Finished")
        return self.finished

    def reset(self):
        self.finished = False
        return


class EEPosTrajectoryLine(TrajectoryPlanner):
    def __init__(self, config):
        super().__init__(
            name=config["name"],
            type="EE", 
            ref_type="trajectory", 
            ref_data_type="Vec3",
            frame_id=config["frame_id"]
        )
        self.tracking_err_tol = config["tracking_err_tol"]
        self.end_stop = config.get("end_stop", False)

        self.finished = False
        self.started = False
        self.start_time = 0
        self.reached_target = False

        self.initial_pos = np.array(config["initial_pos"])
        self.target_pos = np.array(config["target_pos"])
        self.cruise_speed = config["cruise_speed"]

        self.dt = config["dt"]
        self.plan = self._generatePlan()
        return


    def regeneratePlan(self):
        self.plan = self._generatePlan()
        self.start_time = 0

    def _generatePlan(self):
        self.T = np.linalg.norm(self.initial_pos - self.target_pos) / self.cruise_speed

        ts = np.linspace(0, self.T, int(self.T/self.dt)).reshape((-1, 1))
        n = (self.target_pos - self.initial_pos) / np.linalg.norm(self.initial_pos - self.target_pos)
        plan_pos = n * ts * self.cruise_speed + self.initial_pos
        plan_vel = np.tile(n * self.cruise_speed, (int(self.T/self.dt), 1))
        return {'t': ts, 'p': plan_pos, 'v': plan_vel}
    
    def regeneratePlanCurrentState(self, ee_pos):
        initial_pos = ee_pos
        target_pos = self.target_pos
        self.T = np.linalg.norm(initial_pos - target_pos) / self.cruise_speed

        ts = np.linspace(0, self.T, int(self.T/self.dt)).reshape((-1, 1))
        n = (target_pos - initial_pos) / np.linalg.norm(initial_pos - target_pos)
        plan_pos = n * ts * self.cruise_speed + initial_pos

        plan_vel = np.tile(n * self.cruise_speed, (int(self.T/self.dt), 1))
        self.plan = {'t': ts, 'p': plan_pos, 'v': plan_vel}
        self.start_time = 0
        return self.plan
    
    def regeneratePlanFromBase(self, base_plan):
        base_p = base_plan['p']

        pos_diffs = np.diff(base_p, axis=0)
        # normalize the differences, but if the norm is zero, use the previous value
        pos_diffs_norm = np.linalg.norm(pos_diffs, axis=1)
        # grab the indices where the norm is zero and use the previous value in the list 
        zero_norm_indices = np.where(pos_diffs_norm == 0)[0]
        for idx in zero_norm_indices:
            if idx > 0:
                pos_diffs[idx] = pos_diffs[idx - 1]
            else:
                pos_diffs[idx] = np.array([1, 0, 0])
        # normalize the differences
        pos_diffs_norm = np.linalg.norm(pos_diffs, axis=1)
        pos_diffs_normmed = pos_diffs / pos_diffs_norm[:, np.newaxis]
        # rotate the pos_diffs_normed by -pi/2 
        pos_diffs_normmed_rotated = (rotz(-np.pi/2)[:2,:2] @ pos_diffs_normmed.T).T

        # repeat the final value of pos_diffs_normmed_rotated to match the length of base_p
        if len(pos_diffs_normmed_rotated) < len(base_p):
            pos_diffs_normmed_rotated = np.vstack((
                pos_diffs_normmed_rotated, 
                np.tile(
                    pos_diffs_normmed_rotated[-1], 
                    (len(base_p) - len(pos_diffs_normmed_rotated), 1)
                )
            ))
        
        # compute the new EE positions
        plan_pos = base_p[:, :2] + pos_diffs_normmed_rotated * 0.75
        plan_pos = np.hstack((plan_pos, 0.7*np.ones((len(plan_pos), 1))))  # add a zero z coordinate

        # also add a zero zero at the end of pos_diffs
        if len(pos_diffs) < len(base_p):
            pos_diffs = np.vstack((pos_diffs, np.zeros((len(base_p) - len(pos_diffs), 2))))

        # build the vel 
        plan_vel = base_plan['v']
        plan_vel = np.hstack((plan_vel, np.zeros((len(plan_vel), 1))))  # add a zero z coordinate

        self.plan = {'p': plan_pos, 'v': plan_vel, 't': base_plan['t']}
        return



    def getTrackingPoint(self, t, robot_states=None):
        if self.started and self.start_time == 0:
            self.start_time = t
        te = t - self.start_time
        p, v = self._interpolate(te, self.plan)
        return p, v

    def checkFinished(self, t, ee_states):
        ee_curr_pos = ee_states[0]
        if np.linalg.norm(ee_curr_pos - self.target_pos) < self.tracking_err_tol:
            return True
        else:
            return False

    def reset(self):
        self.reached_target = False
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


class EEPoseSE3Waypoint(Planner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                         type="EE", 
                         ref_type="waypoint", 
                         ref_data_type="SE3",
                         frame_id=config["frame_id"])
        self.finished = False
        self.reached_target = False
        self.stamp = 0
        self.hold_period = config["hold_period"]
        self.target_pose = np.array(config["target_pose"])
        self.tracking_err_tol = config["tracking_err_tol"]
        return

        
    def getTrackingPoint(self, t, robot_states=None):
        return self.target_pose, np.zeros(6)
    
    def checkFinished(self, t, ee_states):
        ee_curr_pos = ee_states[0]
        self.target_pos = self.target_pose[:3]
        if np.linalg.norm(ee_curr_pos - self.target_pos) > self.tracking_err_tol:
            if self.reached_target:
                self.reset()
            return self.finished

        if not self.reached_target:
            self.reached_target = True
            self.t_reached_target=t
            self.py_logger.info(self.name + " Planner Reached Target.")
            return self.finished

        if t - self.t_reached_target > self.hold_period:
            self.finished = True
            self.py_logger.info(self.name + " Planner Finished.")

        return self.finished
    
    def reset(self):
        self.reached_target = False
        self.stamp = 0
        self.finished = False
        return


class EEPos3WaypointOnDemand(EESimplePlanner):

    def __init__(self, config):
        self.target_waypoints = np.array(config["target_waypoints"])
        self.num_waypoint = len(self.target_waypoints)
        self.curr_waypoint_idx = self.num_waypoint-1

        config["target_pos"] = self.target_waypoints[0]
        super().__init__(config)
        return
    
    def regeneratePlan(self, states):
        self.curr_waypoint_idx += 1
        self.curr_waypoint_idx %= self.num_waypoint

        self.target_pos = self.target_waypoints[self.curr_waypoint_idx]
        self.reset()
        return


class EEPoseSE3WaypointOnDemand(EEPoseSE3Waypoint):

    def __init__(self, config):
        self.target_waypoints = np.array(config["target_waypoints"])
        self.num_waypoint = len(self.target_waypoints)
        self.curr_waypoint_idx = self.num_waypoint-1

        config["target_pose"] = self.target_waypoints[0]
        super().__init__(config)
        return
    
    def regeneratePlan(self, states):
        self.curr_waypoint_idx += 1
        self.curr_waypoint_idx %= self.num_waypoint

        self.target_pose = self.target_waypoints[self.curr_waypoint_idx]
        self.reset()
        return


class EELookAhead(Planner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                         type="EE", 
                         ref_type="path", 
                         ref_data_type="SE3",
                         frame_id=config["frame_id"])
        self.default_pose = np.array(config["default_pose"])
        self.default_rot = rpy2r(self.default_pose[3:])
        self.look_ahead_time = config["look_ahead_time"]
        self.max_angle = config["max_angle"]
        self.base_planner = None
        return

    def set_base_planner(self, base_planner: ROSTrajectoryPlannerOnDemand):
        self.base_planner = base_planner
        return

    def getTrackingPointArray(self, robot_states, num_pts, dt):
        # Get Base Ref Path Current
        curr_base_poses, _ = self.base_planner.getTrackingPointArray(robot_states, num_pts, dt)
        # Get Base Ref Path Future
        future_base_poses, _ = self.base_planner.getTrackingPointArray(robot_states, num_pts, dt, self.look_ahead_time)
        # Compute Angle Difference and new EE rpy
        new_poses = []

        for i in range(num_pts):
            r_bf_bc_w = future_base_poses[i, :2] - curr_base_poses[i, :2]

            Rw_bc = rotz(curr_base_poses[i, 2])
            r_bf_bc_bc = Rw_bc.T @ np.hstack((r_bf_bc_w,1))
            r_bf_eec_bc = r_bf_bc_bc[:2] - self.default_pose[:2]
            phi = np.arctan2(r_bf_eec_bc[1], r_bf_eec_bc[0])
            phi = min(phi, self.max_angle)
            phi = max(phi, -self.max_angle)
            new_rot = rotz(phi) @ self.default_rot
            new_rpy = tr2rpy(new_rot)

            new_poses.append(np.hstack((self.default_pose[:3], new_rpy)))
        return np.array(new_poses), np.zeros(6)
    
    def getTrackingPoint(self, t, robot_states=None):
        poses, _ = self.getTrackingPointArray(robot_states, 2, 0.1)
        return poses[0], np.zeros(6)
    
    def checkFinished(self, t, ee_states):

        return False
    
    def reset(self):
        pass


class EELookAheadWorld(Planner):
    def __init__(self, config):
        super().__init__(name=config["name"],
                         type="EE", 
                         ref_type="path", 
                         ref_data_type="SE3",
                         frame_id=config["frame_id"])
        self.default_pose = np.array(config["default_pose"])
        self.default_rot = rpy2r(self.default_pose[3:])
        self.look_ahead_time = config["look_ahead_time"]
        self.max_angle = config["max_angle"]
        self.base_planner = None
        return

    def set_base_planner(self, base_planner: ROSTrajectoryPlannerOnDemand):
        self.base_planner = base_planner
        return

    def getTrackingPointArray(self, robot_states, num_pts, dt):
        # Get Base Ref Path Current
        curr_base_poses, _ = self.base_planner.getTrackingPointArray(robot_states, num_pts, dt)
        # Get Base Ref Path Future
        future_base_poses, _ = self.base_planner.getTrackingPointArray(robot_states, num_pts, dt, self.look_ahead_time)
        # Compute Angle Difference and new EE rpy
        new_poses = []

        for i in range(num_pts):
            r_bf_bc_w = future_base_poses[i, :2] - curr_base_poses[i, :2]

            Rw_bc = rotz(curr_base_poses[i, 2])
            r_bf_bc_bc = Rw_bc.T @ np.hstack((r_bf_bc_w,1))

            r_bf_eec_bc = r_bf_bc_bc[:2] - self.default_pose[:2]
            phi = np.arctan2(r_bf_bc_bc[1], r_bf_bc_bc[0])
            phi = min(phi, self.max_angle)
            phi = max(phi, -self.max_angle)

            Rbc_eec_new = rotz(phi) @ self.default_rot

            Rw_eec_new = Rw_bc @ Rbc_eec_new
            r_eec_w_new = np.hstack((curr_base_poses[i, :2], 0)) + Rw_bc @ self.default_pose[:3]
            new_rpy = tr2rpy(Rw_eec_new)

            new_poses.append(np.hstack((r_eec_w_new, new_rpy)))
        return np.array(new_poses), np.zeros(6)
    
    def getTrackingPoint(self, t, robot_states=None):
        poses, _ = self.getTrackingPointArray(robot_states, 2, 0.1)
        return poses[0], np.zeros(6)
    
    def checkFinished(self, t, ee_states):
        return False
    
    def reset(self):
        pass