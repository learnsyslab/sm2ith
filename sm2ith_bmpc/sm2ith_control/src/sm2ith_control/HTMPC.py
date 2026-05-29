import time
import numpy as np

from typing import List, Tuple, Union
from numpy.typing import NDArray
from scipy.interpolate import interp1d

from sm2ith_plan.PlanBaseClass import Planner,TrajectoryPlanner
from sm2ith_utils.math import wrap_pi_array
from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.MPCConstraints import HierarchicalTrackingConstraint

from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.MPC import MPC, INF

class HTMPCBase(MPC):

    def _construct(self, stmpc_cost_fcns, stmpc_constraints, num_planners=2):

        name = self.params["acados"].get("name", "MM")
        stmpc_names = ["_".join([name, cost_fcns[0].name]) for cost_fcns in stmpc_cost_fcns]
        num_stmpcs = len(stmpc_names)

        self.verbose = self.params["verbose"]

        self.used_warmstart_as_sol_counter = 0

        stmpcs = []
        stmpc_solvers = []
        stmpc_p_structs = []
        for i in range(num_stmpcs):
            ocp, ocp_solver, p_struct = super()._construct(stmpc_cost_fcns[i], stmpc_constraints[i % num_planners], 1, stmpc_names[i])
            stmpcs.append(ocp)
            stmpc_solvers.append(ocp_solver)
            stmpc_p_structs.append(p_struct)
        
        return stmpcs, stmpc_solvers, stmpc_p_structs

    def control(
            self, 
            t: float, 
            robot_states: Tuple[NDArray[np.float64], NDArray[np.float64]], 
            planners: List[Union[Planner, TrajectoryPlanner]],
            agents_states,
            solve_iter_num=1,
            agents_goals=None,
            planner_indices=None
        ):
        
        # current state initialization
        task_num = len(planners)
        q, v     = robot_states
        if agents_states is None or any(state is None for state in agents_states):
            x_agent = [] 
        else:
            x_agent = np.array(agents_states).flatten()
        if agents_goals is not None:
            self.agents_goal_est = agents_goals
            
        q[2:5] = wrap_pi_array(q[2:5]) # theta of the base + head
        q[10:13] = wrap_pi_array(q[10:13]) # spherical wrist
        x0 = np.hstack((q, v, x_agent))

        # Get warm start point 
        if self.t_bar is not None:
            self.u_t = interp1d(
                self.t_bar, 
                self.u_bar, 
                axis=0, 
                bounds_error=False, 
                fill_value="extrapolate"
            )
            t_bar_new = t + np.arange(self.N)* self.dt
            self.u_bar = self.u_t(t_bar_new)
            self.x_bar = self._predictTrajectories(x0, self.u_bar)
        else:
            self.x_bar = self._predictTrajectories(x0, self.u_bar)

        # SICNav warm start
        if self.agents.sicnav_enabled and self.agents.agent_model == "orca":
            self.x_bar, self.u_bar, _ = self.unrolling_human_state_inputs_orca(self.warm_start_orca_fcn, self.orca_stat_fcn, self.x_bar, self.get_orca_params(self.x_bar))
        t2 = time.perf_counter()

        x_bar_initial = self.x_bar.copy()
        u_bar_initial = self.u_bar.copy()

        # set up references 
        r_bar_maps, self.ree_bar, self.rbase_bar, _ = self.get_reference(planners, x0, t)

        # set parameters of the HTMPC problem 
        e_p_bar_map = {}
        curr_p_map_bars = [None] * task_num

        # take stmpcs elements depending on the current planners in the stack
        if planner_indices is None:
            curr_stmpcs          = self.stmpcs
            curr_stmpc_solvers   = self.stmpc_solvers
            curr_p_structs       = self.stmpc_p_structs
            curr_stmpc_cost_fcns = self.stmpc_cost_fcns
        else:
            curr_stmpcs          = self.stmpcs         [planner_indices[0]:planner_indices[1]]
            curr_stmpc_solvers   = self.stmpc_solvers  [planner_indices[0]:planner_indices[1]]
            curr_p_structs       = self.stmpc_p_structs[planner_indices[0]:planner_indices[1]]
            curr_stmpc_cost_fcns = self.stmpc_cost_fcns[planner_indices[0]:planner_indices[1]]

        intermediate_x_mpc_list = [] # store the intermediate solutions in HTMPC 

        # for each STMPC in HTMPC
        for task_id, (stmpc, stmpc_solver, p_struct, stmpc_cost_fcns) in enumerate(zip(curr_stmpcs, curr_stmpc_solvers, curr_p_structs, curr_stmpc_cost_fcns)):
            tracking_cost_fcn = stmpc_cost_fcns[0]
            tracking_cost_fcn_name = tracking_cost_fcn.name
            r_bar_map = r_bar_maps[task_id]

            # for eah STMPC
            for solver_iter in range(solve_iter_num):
                curr_p_map_bar = []

                # ORCA agent goals
                if self.agents.agent_model == "orca":
                    orca_data = self.get_orca_params(self.x_bar)
                    orca_v_max_pref = self.params["sicnav"]["v_max_pref"]
                    orca_a_max_pref = self.params["sicnav"]["a_max_pref"]
                
                # along the horizon
                t1 = time.perf_counter()
                for k in range(self.N+1):
                    curr_p_map = p_struct(0)

                    # set regularization
                    if "eps_Regularization" in curr_p_map.keys():
                        curr_p_map["eps_Regularization"] = self.params["cost_params"]["Regularization"]["eps"]

                    # set initial guess
                    stmpc_solver.set(k, 'x', x_bar_initial[k])
                    if k < self.N:
                        stmpc_solver.set(k, 'u', u_bar_initial[k])

                    # set parameters for cost function
                    p_keys = p_struct.keys()
                    scale_secondary_task_cost = self.params["cost_params"]["scale_secondary_task_cost"] 
                    for (name, r_bar) in r_bar_map.items():
                        p_name_r = "_".join(["r", name])
                        p_name_W = "_".join(["W", name])
                        nr = r_bar[0].shape[0]

                        if p_name_r in p_keys:
                            # set reference
                            curr_p_map[p_name_r] = r_bar[k]
                            # set low value for the parameters of the secondary task
                            P_param  = self.params["cost_params"][name]["P"]  if task_id == 0 else self.params["cost_params"][name]["P"]  * scale_secondary_task_cost
                            Qk_param = self.params["cost_params"][name]["Qk"] if task_id == 0 else self.params["cost_params"][name]["Qk"] * scale_secondary_task_cost
                            # set weight matricies, assuming identity matrices with identical diagonal terms
                            if "EEPos3" in name:
                                scaled_ones = np.ones(nr)
                                if "z_scale" in self.params["cost_params"][name]:
                                    z_scale = self.params["cost_params"][name]["z_scale"]
                                    scaled_ones[2] *= z_scale
                                if k == self.N:
                                    curr_p_map[p_name_W] = np.diag(P_param*scaled_ones)
                                else:
                                    curr_p_map[p_name_W] = np.diag(Qk_param*scaled_ones)
                            else:
                                if k == self.N:
                                    curr_p_map[p_name_W] = np.diag(P_param*np.ones(nr))
                                else:
                                    curr_p_map[p_name_W] = np.diag(Qk_param*np.ones(nr))
                        else:
                            self.py_logger.warning(f"unknown p_name {p_name_r}")
                    
                    # set parameters for lexicographic optimality constraints
                    if task_id == 0:
                        # if first task set the value to infinity
                        # depending on the order of the task the stmpc_constraints will be different.
                        #   order defined in HTMPC
                        if "Base" in self.stmpc_cost_fcns[0][0].name and "EE" not in self.stmpc_cost_fcns[0][0].name:
                            base_lex_idx = 0
                            ee_lex_idx = 1
                        elif "EE" in self.stmpc_cost_fcns[0][0].name:
                            base_lex_idx = 1
                            ee_lex_idx = 0
                        else:
                            raise ValueError(f"Unknown task order in HTMPC: {self.stmpc_cost_fcns[0][0].name}")
                        # take the lexicographic constraint for the current task
                        if "EE" in tracking_cost_fcn_name:
                            lex_const_curr_task = self.stmpc_constraints[ee_lex_idx][0] # lex constraint is the first in the list. Hardcoded
                        elif "Base" in tracking_cost_fcn_name and "EE" not in tracking_cost_fcn_name:
                            lex_const_curr_task = self.stmpc_constraints[base_lex_idx][0]
                        else:
                            raise ValueError(f"Unknown task order in HTMPC: {tracking_cost_fcn_name}")
                        name = lex_const_curr_task.name.split("_")[0] 
                        p_name_e_p = "_".join(["e_p", name, "Lex"])
                        p_name_r = "_".join(["r", name])
                        curr_p_map[p_name_e_p] = 9e4 * np.ones(lex_const_curr_task.p_dict["e_p"].shape[0])
                    else:
                        for p in range(task_id):
                            # set parameters for lexicographic optimality constraints
                            name = curr_stmpc_cost_fcns[p][0].name
                            p_name_e_p = "_".join(["e_p", name, "Lex"])
                            curr_p_map[p_name_e_p] = e_p_bar_map[name][k]

                            p_name_r = "_".join(["r", name])
                            r_k = r_bar_maps[p][name][k]
                            # set reference
                            curr_p_map[p_name_r] = r_k

                        
                    # set parameters for the control effort cost
                    curr_p_map["Qq_ControlEffort"] = self.params["cost_params"]["Effort"]["Qq"] # config

                    curr_p_map["Qvb_tan_ControlEffort"]   = self.params["cost_params"]["Effort"]["Qvb_tan"] # velocity
                    curr_p_map["Qvb_ang_ControlEffort"]   = self.params["cost_params"]["Effort"]["Qvb_ang"]
                    curr_p_map["Qvh_cam_ControlEffort"]   = self.params["cost_params"]["Effort"]["Qvh_cam"]
                    curr_p_map["Qva_lift_ControlEffort"]  = self.params["cost_params"]["Effort"]["Qva_lift"]
                    curr_p_map["Qva_horz_ControlEffort"]  = self.params["cost_params"]["Effort"]["Qva_horz"]
                    curr_p_map["Qvw_yaw_ControlEffort"]   = self.params["cost_params"]["Effort"]["Qvw_yaw"]
                    curr_p_map["Qvw_pitch_ControlEffort"] = self.params["cost_params"]["Effort"]["Qvw_pitch"]
                    curr_p_map["Qvw_roll_ControlEffort"]  = self.params["cost_params"]["Effort"]["Qvw_roll"]
                    curr_p_map["Qva_grip_ControlEffort"]  = self.params["cost_params"]["Effort"]["Qva_grip"]

                    curr_p_map["Qub_tan_ControlEffort"]   = self.params["cost_params"]["Effort"]["Qub_tan"] # acceleration (input)
                    curr_p_map["Qub_ang_ControlEffort"]   = self.params["cost_params"]["Effort"]["Qub_ang"]
                    curr_p_map["Quh_cam_ControlEffort"]   = self.params["cost_params"]["Effort"]["Quh_cam"]
                    curr_p_map["Qua_lift_ControlEffort"]  = self.params["cost_params"]["Effort"]["Qua_lift"]
                    curr_p_map["Qua_horz_ControlEffort"]  = self.params["cost_params"]["Effort"]["Qua_horz"]
                    curr_p_map["Quw_yaw_ControlEffort"]   = self.params["cost_params"]["Effort"]["Quw_yaw"]
                    curr_p_map["Quw_pitch_ControlEffort"] = self.params["cost_params"]["Effort"]["Quw_pitch"]
                    curr_p_map["Quw_roll_ControlEffort"]  = self.params["cost_params"]["Effort"]["Quw_roll"]
                    curr_p_map["Qua_grip_ControlEffort"]  = self.params["cost_params"]["Effort"]["Qua_grip"]

                    # static obstacle parameters
                    if "static_constraints" in self.params and self.params["static_constraints"]["enabled"]:
                        curr_p_map['object_pos_'+self.static_obst_grasping_csts.name]       = self.params["static_constraints"]["objects"][0]["object_pos"]
                        curr_p_map['cylinder_rad_'+self.static_obst_grasping_csts.name]     = self.params["static_constraints"]["objects"][0]["cylinder_rad"]
                        curr_p_map['robot_radii_'+self.static_obst_grasping_csts.name]      = self.params["static_constraints"]["objects"][0]["robot_radii"]
                        curr_p_map['gamma_static_cbf_'+self.static_obst_grasping_csts.name] = self.params["static_constraints"]["objects"][0]["gamma_static_cbf"]

                        curr_p_map['object_pos_'+self.static_obst_releasing_csts.name]       = self.params["static_constraints"]["objects"][1]["object_pos"]
                        curr_p_map['cylinder_rad_'+self.static_obst_releasing_csts.name]     = self.params["static_constraints"]["objects"][1]["cylinder_rad"]
                        curr_p_map['robot_radii_'+self.static_obst_releasing_csts.name]      = self.params["static_constraints"]["objects"][1]["robot_radii"]
                        curr_p_map['gamma_static_cbf_'+self.static_obst_releasing_csts.name] = self.params["static_constraints"]["objects"][1]["gamma_static_cbf"]

                    # set parameters for navigation problem
                    if self.agents.sicnav_enabled:
                        # agent avoidance constraints parameters
                        curr_p_map["clearance_"+self.agent_avoidance_csts.name]     = self.params["sicnav"]["clearance"]
                        curr_p_map["agents_radius_"+self.agent_avoidance_csts.name] = self.params["sicnav"]["agents_radius"]

                        if self.params["sicnav"]["cbf"]["enabled"]:
                            if self.params["sicnav"]["cbf"]["ct_cbf"]: # set CT-CBF parameters
                                curr_p_map["gamma_ct_cbf_"+self.agent_avoidance_csts.name] = self.params["sicnav"]["cbf"]["gamma_ct_cbf"]
                            else: # set DT-CBF parameters
                                curr_p_map["gamma_dt_cbf_"+self.agent_avoidance_csts.name] = self.params["sicnav"]["cbf"]["gamma_dt_cbf"]
                        # set parameters for ORCA agents model
                        if self.agents.agent_model == "orca":
                            # take the vector of params for orca
                            curr_p_map["v_max_pref_"   +self.orca_prediction_cst.name] = orca_v_max_pref
                            curr_p_map["a_max_pref_"   +self.orca_prediction_cst.name] = orca_a_max_pref
                            curr_p_map["agents_radius_"+self.orca_prediction_cst.name] = self.params["sicnav"]["agents_radius"]
                            curr_p_map["time_coll_hor_"+self.orca_prediction_cst.name] = self.params["sicnav"]["time_coll_hor"]
                            for i in range(self.agents.n_agents + 1):
                                curr_p_map[f"goal_{i}_"+self.orca_prediction_cst.name] = orca_data[2*i:2*(i+1)]
                            

                    # set STMPC parameters along the horizon
                    stmpc_solver.set(k, 'p', curr_p_map.cat.full().flatten())
                    curr_p_map_bar.append(curr_p_map)

                # time for setting STMPC parameters
                t2 = time.perf_counter()
                
                # solve STMPC problem
                t1 = time.perf_counter()
                stmpc_solver.solve_for_x0(x0, fail_on_nonzero_status=False, print_stats_on_failure=False)
                t2 = time.perf_counter()

                # get solution
                x_bar_tmp = np.zeros_like(x_bar_initial)
                u_bar_tmp = np.zeros_like(u_bar_initial)
                for i in range(self.N):
                    x_bar_tmp[i,:] = stmpc_solver.get(i, "x")
                    u_bar_tmp[i,:] = stmpc_solver.get(i, "u")
                x_bar_tmp[self.N,:] = stmpc_solver.get(self.N, "x")
                if solver_iter == solve_iter_num - 1:
                    intermediate_x_mpc_list.append(x_bar_tmp.copy())

                # print why acados fails
                t1 = time.perf_counter()
                if stmpc_solver.status !=0:
                    if stmpc_solver.status == 1:
                        print(f"\033[93m{stmpc_solver.name} status {stmpc_solver.status}: Failed\033[0m")
                    elif stmpc_solver.status == 2:
                        print(f"\033[93m{stmpc_solver.name} status {stmpc_solver.status}: Max_iteration reached\033[0m")
                    elif stmpc_solver.status == 3:
                        print(f"\033[93m{stmpc_solver.name} status {stmpc_solver.status}: Min_step_size in QP reached\033[0m")
                    elif stmpc_solver.status == 4:
                        print(f"\033[93m{stmpc_solver.name} status {stmpc_solver.status}: QP Failed\033[0m")
                        print(f"hpipm status errors:\n  1 - MAX_ITER, 2 - MIN_STEP, 3 - NAN_SOL, 4 - INCONS_EQ")
                    
                    if self.verbose:
                        print(f"x0: {x0}")
                        for i in range(self.N):
                            print(f"stage {i}: x: {stmpc_solver.get(i, 'x')}") 
                        for i in range(self.N):
                            print(f"stage {i}: u: {stmpc_solver.get(i, 'u')}")
                        for i in range(self.N):
                            print(f"stage {i}: lam: {stmpc_solver.get(i, 'lam')}")
                        for i in range(self.N):
                            print(f"stage {i}: pi: {stmpc_solver.get(i, 'pi')}")
                        for i in range(self.N):
                            print(f"stage {i}: sl: {stmpc_solver.get(i, 'sl')}")
                        for i in range(self.N):
                            print(f"stage {i}: su: {stmpc_solver.get(i, 'su')}")
                            
                    stmpc_solver.print_statistics()

                    if self.params["acados"]["raise_exception_on_failure"]:
                        raise Exception(f'acados acados_ocp_solver returned status {self.solver_status}')

                # get STMPC solution
                for i in range(self.N):
                    x_bar_initial[i,:] = stmpc_solver.get(i, "x")
                    u_bar_initial[i,:] = stmpc_solver.get(i, "u")
                x_bar_initial[self.N,:] = stmpc_solver.get(self.N, "x")

                # get e_p_bar for the hierarchy constraints
                e_p_bar = []
                for k in range(self.N+1):
                    # Relaxed Lex Constraints |e_k| \leq |e^*_k| + eps
                    rhs = np.abs(tracking_cost_fcn.get_e(x_bar_initial[k], [], r_bar_map[tracking_cost_fcn_name][k]))
                    rhs += np.array(self.params["hierarchy_const_tol"][tracking_cost_fcn_name])
                    e_p_bar.append(rhs)
                
                e_p_bar_map[tracking_cost_fcn_name] = np.array(e_p_bar)
                self.py_logger.debug(f"cost {tracking_cost_fcn_name}: {stmpc_solver.get_cost()}")

                curr_p_map_bars[task_id] = curr_p_map_bar

        self.t_bar = t + np.arange(self.N) * self.dt
        self.u_prev = self.u_bar[0].copy()
        self.x_bar = x_bar_initial.copy()
        self.u_bar = u_bar_initial.copy()
        self.ee_bar, self.base_bar = self._getEEBaseTrajectories(self.x_bar)
        return self.u_bar[0,:], self.x_bar, self.u_bar, self.ee_bar, self.base_bar, stmpc_solver.status, intermediate_x_mpc_list
    

    def get_reference(self, planners, x0, t):
        r_bar_maps = []
        rbase_bar = []
        ree_bar = []
        frame_id_list = []
        for planner in planners:
            # take frame_id
            frame_id_list.append(planner.frame_id)
            # get tracking points from planner, tracking points are tuples of desired position and velocity (p, v) 
            # for planners without velocity reference, none should be given (p, None) 
            r_bar_map = {}
            if planner.ref_type == "path":
                p_bar, v_bar = planner.getTrackingPointArray((x0[:self.DoF], x0[self.DoF:]), self.N+1, self.dt)
            elif planner.ref_type == "waypoint":
                r_bar = [planner.getTrackingPoint(self.dt, (x0[:self.DoF], x0[self.DoF:]))
                            for _ in range(self.N + 1)]
                p_bar = [r[0] for r in r_bar]
                v_bar = [r[1] for r in r_bar]
            else:
                r_bar = [planner.getTrackingPoint(t + k * self.dt, (self.x_bar[k, :self.DoF], self.x_bar[k, self.DoF:]))
                            for k in range(self.N + 1)]
                p_bar = [r[0] for r in r_bar]
                v_bar = [r[1] for r in r_bar]
            contains_none = any(item is None for item in v_bar)
            velocity_ref_available = not contains_none
            
            acceptable_ref = True
            if planner.type == "EE":
                if planner.ref_data_type == "Vec3":
                    r_bar_map["EEPos3"] = p_bar
                    if planner.frame_id != "base_link" and velocity_ref_available:
                        r_bar_map["EEVel3"] = v_bar
                elif planner.ref_data_type == "SE3":
                    r_bar_map["EEPose"] = p_bar
                else:
                    acceptable_ref = False
                ree_bar = p_bar
            elif planner.type == "base":
                ref_keys = {
                    "Vec2": ("BasePos2", "BaseVel2"),
                    "Vec3": ("BasePos3", "BaseVel3"),
                    "SE2":  ("BasePoseSE2", "BaseVel3"),
                }
                if planner.ref_data_type in ref_keys:
                    pos_key, vel_key = ref_keys[planner.ref_data_type]
                    r_bar_map[pos_key] = p_bar
                    if velocity_ref_available:
                        r_bar_map[vel_key] = v_bar
                else:
                    acceptable_ref = False
                rbase_bar = p_bar
            else:
                acceptable_ref = False
                    
            if not acceptable_ref:
                self.py_logger.warning(f"unknown cost type {planner.ref_data_type}, planner {planner.name}")
            
            r_bar_maps.append(r_bar_map)
        return r_bar_maps, ree_bar, rbase_bar, frame_id_list
    
    
    def reset(self):
        super().reset()
        for solver in self.stmpc_solvers:
            solver.reset()
        return


class HTMPC(HTMPCBase):
    def __init__(self, config):
        super().__init__(config)

        self.EEPos3LexConstraint          = HierarchicalTrackingConstraint(self.EEPos3Cost,          "_".join([self.EEPos3Cost.name, "Lex"]))
        self.EEPos3BaseFrameLexConstraint = HierarchicalTrackingConstraint(self.EEPos3CostBaseFrame, "_".join([self.EEPos3CostBaseFrame.name, "Lex"]))
        self.BasePos2LexConstraint        = HierarchicalTrackingConstraint(self.BasePos2Cost,        "_".join([self.BasePos2Cost.name, "Lex"]))

        common_cost_fcns = []
        self.stmpc_cost_fcns = []
        # organize the tasks order in the config
        for i, task in enumerate(config["planner"]["tasks"]):
            if "EE" in task["planner_type"]:
                if i > 0: # asserting alternation between EE and Base tasks in the stack
                    assert "Base" in config["planner"]["tasks"][i-1]["planner_type"] and "EE" not in config["planner"]["tasks"][i-1]["planner_type"], f"EE task {task['planner_type']} should be preceded by a Base task"
                if task["frame_id"] == "base_link":
                    self.stmpc_cost_fcns.append([self.EEPos3CostBaseFrame, self.CtrlEffCost] + common_cost_fcns)
                else:
                    self.stmpc_cost_fcns.append([self.EEPos3Cost, self.EEVel3Cost, self.CtrlEffCost] + common_cost_fcns)
            elif "Base" in task["planner_type"] and "EE" not in task["planner_type"]:
                if i > 0: # asserting alternation between EE and Base tasks in the stack 
                    assert "EE" in config["planner"]["tasks"][i-1]["planner_type"], f"Base task {task['planner_type']} should be preceded by an EE task"
                self.stmpc_cost_fcns.append([self.BasePos2Cost, self.BaseVel2Cost, self.CtrlEffCost] + common_cost_fcns)

        # define constraints common for all STMPCs
        if "is_experiment" in config.keys():
            common_csts = [self.wheel_csts, self.extendable_arm_csts]
        else:
            common_csts = [self.wheel_csts]
        if "static_constraints" in config and config["static_constraints"]["enabled"]:
            common_csts += [self.static_obst_grasping_csts, self.static_obst_releasing_csts]
        if config["sicnav"]["enabled"]:
            common_csts += [self.agent_avoidance_csts]
            if config["sicnav"]["agent_model"] == "orca":
                common_csts += [self.orca_prediction_cst]
        # set of constraints are a lex constr + common costr for each task
        #   in the HTMPC.control() lex for first task is not considered setting the optimal value to an high value
        self.stmpc_constraints = []
        if "EE" in config["planner"]["tasks"][0]["planner_type"]:
            self.stmpc_constraints = [[self.BasePos2LexConstraint] + common_csts]
            # append lexicographic constraints for next task
            self.stmpc_constraints.append([self.EEPos3LexConstraint] + common_csts) if config["planner"]["tasks"][0]["frame_id"] != "base_link" else self.stmpc_constraints.append([self.EEPos3BaseFrameLexConstraint] + common_csts)
        elif "Base" in config["planner"]["tasks"][0]["planner_type"]:
            self.stmpc_constraints = [[self.EEPos3LexConstraint] + common_csts] if config["planner"]["tasks"][0]["frame_id"] != "base_link" else [[self.EEPos3BaseFrameLexConstraint] + common_csts]
            # append lexicographic constraints for next task
            self.stmpc_constraints.append([self.BasePos2LexConstraint] + common_csts)

        # construct acados model for the stmpcs
        # num_planners=2 for the multiple instances of the same base and EE tasks in the HTMPC
        self.stmpcs, self.stmpc_solvers, self.stmpc_p_structs = self._construct(self.stmpc_cost_fcns, self.stmpc_constraints, num_planners=2) 
        return
    

if __name__ == "__main__":
    # robot mdl
    from sm2ith_utils import parsing
    path_to_config = parsing.parse_ros_path({"package": "sm2ith_run",
                                             "path":"config/simulation_stretch.yaml"})
    config = parsing.load_config(path_to_config)

    HTMPC(config["controller"])
