import os
import time
import logging
from pathlib import Path
from abc import abstractmethod
from numpy.typing import NDArray
from typing import List, Tuple, Union

import numpy as np
import casadi as cs
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.robot import MobileManipulator3D as MM
from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.robot import CasadiModelInterface as ModelInterface
from sm2ith_plan.PlanBaseClass import Planner, TrajectoryPlanner
from sm2ith_utils.casadi_struct import casadi_sym_struct

import sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.MPCConstraints   as Constraints
import sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.MPCCostFunctions as CostFunctions

INF = 1e5

class MPC():
    def __init__(self, config):
        # define robot and agents related variables
        self.model_interface = ModelInterface(config)
        self.robot      = self.model_interface.robot
        self.ssSymMdl   = self.robot.ssSymMdl
        self.kinSymMdl  = self.robot.kinSymMdls
        self.agents     = self.model_interface.agents
        self.dyn        = self.model_interface.dyn
        self.model_type = config["robot"]["model_type"]
        self.DoF        = self.robot.DoF
        self.nx         = self.ssSymMdl["nx"]
        self.nu         = self.ssSymMdl["nu"]

        self.params  = config
        self.dt      = self.params["dt"]
        self.tf      = self.params['prediction_horizon']
        self.N       = int(self.tf / self.dt)
        self.verbose = self.params["verbose"]
        self.home    = self.params["home"]
        assert self.dt == self.params["robot"]["time_discretization_dt"], "Mismatch between MPC dt and robot time discretization dt. Please check your configuration."
        
        if self.agents.sicnav_enabled:
            self.DoF += self.agents.nx
            self.nx  += self.agents.nx
            self.nu  += self.agents.nu
            nqa = int(self.agents.list[0].ssSymMdl["nx"]/2)
            self.x0_agents = config.get("x0_agents", [[np.zeros(nqa)]*2]*self.agents.n_agents)
            if len(self.home) != self.DoF:
                self.home = np.pad(self.home, (0, self.DoF - len(self.home)), 'constant')

        self.QPsize = self.nx * (self.N + 1) + self.nu * self.N

        self.cost = []

        # generate function for evaluate constraints and cost
        self.stage_con_fcn = []
        self.stage_con_fcn_jacobian = []
        self.ext_cost_fcn_jacobian = []

        # initialize variables
        self.x_bar = np.zeros((self.N + 1, self.nx)) # current best guess x0,...,xN
        self.u_bar = np.zeros((self.N, self.nu))     # current best guess u0,...,uN-1
        self.x_bar[:, :self.DoF] = self.home
        # initialize agents' initial states/control
        if self.agents.sicnav_enabled:
            self.x_bar[:, -self.agents.nx:] = np.concatenate(self.x0_agents).flatten()
            if self.agents.agent_model == "cvmm" or self.agents.agent_model == "react":
                self.u_bar[:, -self.agents.nu:] = np.hstack([self.x0_agents[i][1] for i in range(self.agents.n_agents)])
            elif self.agents.agent_model == "orca":
                u_agents = [np.array([self.x0_agents[i][1], np.zeros(self.agents.list[0].ssSymMdl["nu"]-2)], dtype=object) for i in range(self.agents.n_agents)]
                self.u_bar[:, -self.agents.nu:] = np.concatenate([subarray for array in u_agents for subarray in array])
            else:
                raise ValueError("Unknown agent model. Supported models are 'cvmm' and 'orca'.")
        
        self.zopt   = np.zeros(self.QPsize)  # current lineaization point
        self.u_prev = np.zeros(self.nu)
        self.v_cmd  = np.zeros(self.nx - self.DoF)
        self.xu_bar_init = False
        self.agents_goal_est = None

        self.py_logger = logging.getLogger("Controller")

        self.t_bar        = None
        self.lam_bar      = None 
        self.ree_bar      = None
        self.rbase_bar    = None
        self.ee_bar       = None
        self.base_bar     = None
        self.sdf_bar      = {"EE":None, "base": None}
        self.sdf_grad_bar = {"EE":None, "base": None}

        self.EEPos3Cost             = CostFunctions.EEPos3CostFunction(self.robot)
        self.EEVel3Cost             = CostFunctions.EEVel3CostFunction(self.robot)
        self.EEPos3CostBaseFrame    = CostFunctions.EEPos3CostFunction(self.robot, base_frame=True)
        self.EEPoseSE3Cost          = CostFunctions.EEPoseSE3CostFunction(self.robot)
        self.EEPos3BaseFrameCost    = CostFunctions.EEPos3BaseFrameCostFunction(self.robot)
        self.EEPoseBaseFrameSE3Cost = CostFunctions.EEPoseSE3BaseFrameCostFunction(self.robot)
        self.BasePos2Cost           = CostFunctions.BasePos2CostFunction(self.robot)
        self.BaseVel2Cost           = CostFunctions.BaseVel2CostFunction(self.robot)
        self.BasePos3Cost           = CostFunctions.BasePos3CostFunction(self.robot)
        self.BasePoseSE2Cost        = CostFunctions.BasePoseSE2CostFunction(self.robot)
        self.BaseVel3Cost           = CostFunctions.BaseVel3CostFunction(self.robot)
        self.CtrlEffCost            = CostFunctions.ControlEffortCostFunction(self.robot, self.agents)
        self.RegularizationCost     = CostFunctions.RegularizationCostFunction(self.robot)
        self.AgentsCtrlEffCost      = CostFunctions.AgentsEffortCostFunction(self.agents)
        
        self.collision_link_names = ["self"] if self.params["self_collision_avoidance_enabled"] else []
        self.collision_link_names += self.model_interface.scene.collision_link_names["static_obstacles"] \
            if self.params["static_obstacles_collision_avoidance_enabled"] else []
        self.collision_link_names += ["sdf"] if self.params["sdf_collision_avoidance_enabled"] else []

        self.collisionCsts = {}
        for name in self.collision_link_names:
            sd_fcn = self.model_interface.getSignedDistanceSymMdls(name)
            if name in self.model_interface.scene.collision_link_names["static_obstacles"]:
                collision_cst_type = getattr(Constraints, self.params["collision_constraint_type"]["static_obstacles"])
                sd_cst = collision_cst_type(self.robot, sd_fcn,
                                            self.params["collision_safety_margin"]["static_obstacles"], name)
            else:
                collision_cst_type = getattr(Constraints, self.params["collision_constraint_type"][name])

                sd_cst = collision_cst_type(self.robot, sd_fcn,
                                            self.params["collision_safety_margin"][name], name)
            self.collisionCsts[name] = sd_cst
            
        self.collisionSoftCsts = {}
        for name,sd_cst in self.collisionCsts.items():
            expand = True if name !="sdf" else False
            if name in self.model_interface.scene.collision_link_names["static_obstacles"]:
                self.collisionSoftCsts[name] = CostFunctions.SoftConstraintsRBFCostFunction(
                    self.params["collision_soft"]["static_obstacles"]["mu"],
                    self.params["collision_soft"]["static_obstacles"]["zeta"],
                    sd_cst, name+"CollisionSoftCst",
                    expand=expand
                )
            else:
                self.collisionSoftCsts[name] = CostFunctions.SoftConstraintsRBFCostFunction(
                    self.params["collision_soft"][name]["mu"],
                    self.params["collision_soft"][name]["zeta"],
                    sd_cst, name+"CollisionSoftCst",
                    expand=expand
                )

        # impose wheel constraints to limit forward and angular velocity
        self.wheel_csts = Constraints.WheelBoxConstraints(self.robot)
        # arm constraints
        self.extendable_arm_csts = Constraints.ExtendableArmConstraint(self.robot)
        # fixed obstacle
        self.static_obst_grasping_csts  = Constraints.StaticCapsuleCollisionConstraintsDTCBF(self.robot, "grasping_position_static_collision")
        self.static_obst_releasing_csts = Constraints.StaticCapsuleCollisionConstraintsDTCBF(self.robot, "releasing_position_static_collision")
        # agent avoidance constraint
        if self.agents.sicnav_enabled:
            if not config["sicnav"]["cbf"]["enabled"]:
                # simple agent avoidance constraints
                self.agent_avoidance_csts = Constraints.AgentAvoidanceConstraints(self.robot, self.agents, config["sicnav"])
            else:
                if config["sicnav"]["cbf"]["ct_cbf"]:
                    # CBF agent avoidance constraints
                    self.agent_avoidance_csts = Constraints.AgentAvoidanceConstraintsCBF(self.robot, self.agents, config["sicnav"])
                else:
                    # DTCBF agent avoidance constraints
                    self.agent_avoidance_csts = Constraints.AgentAvoidanceConstraintsDTCBF(self.robot, self.agents, config["sicnav"])
            # orca predition constraints
            if self.agents.agent_model == "orca":
                config["sicnav"]["time_step"] = config["robot"]["time_discretization_dt"]
                self.orca_prediction_cst = Constraints.ORCAPredConstraints(self.robot, self.agents, config["sicnav"], name="orca_agent_prediction")
                self.warm_start_orca_fcn, self.orca_stat_fcn = self.warm_start_agents_orca_function(self.orca_prediction_cst)
                self.x_bar, self.u_bar, stationarity_orca = self.unrolling_human_state_inputs_orca(self.warm_start_orca_fcn, self.orca_stat_fcn, self.x_bar, self.get_orca_params(self.x_bar))
                # change optimization parameters for ORCA
                self.params["acados"]["ocp_solver_options"]["qp_solver_iter_max"]  = self.params["acados"]["ocp_solver_options"]["orca"]["qp_solver_iter_max"]
                self.params["acados"]["ocp_solver_options"]["nlp_solver_max_iter"] = self.params["acados"]["ocp_solver_options"]["orca"]["nlp_solver_max_iter"]

        self.output_dir = Path(os.path.join(config["project_folder_path"], "sm2ith_control/acados_outputs"))
        if not self.output_dir.exists():
            self.output_dir.mkdir()
        return  

    @abstractmethod
    def control(
        self, 
        t: float, 
        robot_states: Tuple[NDArray[np.float64], NDArray[np.float64]], 
        planners: List[Union[Planner, TrajectoryPlanner]], 
        map=None
    ):
        """
        :param t: current control time
        :param robot_states: (q, v) generalized coordinates and velocities
        :param planners: a list of planner instances
        :return: u, currently the best control inputs, aka, u_bar[0]
        """
        pass

    def _predictTrajectories(self, x0, u_bar):
        return MM.ssIntegrate(self.dt, x0, u_bar, self.dyn, self.model_type)
    
    def _getEEBaseTrajectories(self, x_bar):
        ee_bar = np.zeros((self.N + 1, 3))
        base_bar = np.zeros((self.N + 1, 3))
        for k in range(self.N+1):
            base_bar[k] = x_bar[k, :3]
            fee_fcn = self.kinSymMdl[self.robot.tool_link_name]
            ee_pos, ee_orn = fee_fcn(x_bar[k, :self.robot.nq])
            ee_bar[k] = ee_pos.toarray().flatten()
        return ee_bar, base_bar

    def reset(self):
        self.x_bar = np.zeros((self.N + 1, self.nx))  # current best guess x0,...,xN
        self.u_bar = np.zeros((self.N, self.nu))  # current best guess u0,...,uN-1
        self.t_bar = None
        self.lam_bar = None
        self.zopt = np.zeros(self.QPsize)  # current lineaization point
        self.xu_bar_init = False
        self.v_cmd = np.zeros(self.nx - self.DoF)
        return



    def _construct(self, costs, constraints, num_terminal_cost, name="MM"):
        # Construct AcadosModel
        model = AcadosModel()
        model.x = cs.MX.sym('x', self.nx)
        model.u = cs.MX.sym('u', self.nu)
        model.xdot = cs.MX.sym('xdot', self.nx)

        model.f_impl_expr = model.xdot - self.dyn(model.x, model.u)
        model.f_expl_expr = self.dyn(model.x, model.u)
        model.disc_dyn_expr = self.dyn(model.x, model.u)
        model.name = name

        # get params from constraints
        p_dict = {}
        for cost in costs:
            p_dict.update(cost.get_p_dict())
        for cst in constraints:
            p_dict.update(cst.get_p_dict())
        p_struct = casadi_sym_struct(p_dict)
        p_map = p_struct(0)
        model.p = p_struct.cat

        # Construct AcadosOCP
        ocp = AcadosOcp()
        ocp.model = model
        # ocp.dims.N = self.N
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf = self.tf
        ocp.code_export_directory = str(self.output_dir / "c_generated_code")
        ocp.solver_options.ext_fun_compile_flags = '-O3'

        ocp.cost.cost_type = 'EXTERNAL'
        cost_expr = []
        for cost in costs:
            if cost.name == "ControlEffort":
                Ji = cost.J_fcn(model.x, model.u, cost.p_sym)
            else:
                Ji = cost.J_fcn(model.x[:self.ssSymMdl["nx"]], model.u[:self.ssSymMdl["nu"]], cost.p_sym)
            cost_expr.append(Ji)
        ocp.model.cost_expr_ext_cost = sum(cost_expr)

        # NOTE: the hessian is H = diag(Hu, Hx) 
        if self.params["acados"]["use_custom_hess"]:
            custom_hess_expr = []
            for cost in costs:
                H_fcn = cost.get_custom_H_fcn()
                if cost.name != "ControlEffort":
                    H_expr_i = H_fcn(model.x[:self.ssSymMdl["nx"]], model.u[:self.ssSymMdl["nu"]], cost.p_sym)
                    if self.agents.sicnav_enabled:
                        # enhance the hessian with sicnav variables
                        top_u = H_expr_i[:self.ssSymMdl["nu"], :self.ssSymMdl["nu"]]
                        top_x = H_expr_i[self.ssSymMdl["nu"]:, self.ssSymMdl["nu"]:]
                        bot_u = cs.MX.zeros(self.agents.nu, self.agents.nu)
                        bot_x = cs.MX.zeros(self.agents.nx, self.agents.nx)
                        H_expr_i = cs.diagcat(top_u, bot_u, top_x, bot_x)
                else:
                    H_expr_i = H_fcn(model.x, model.u, cost.p_sym)
                custom_hess_expr.append(H_expr_i)
            ocp.model.cost_expr_ext_cost_custom_hess = sum(custom_hess_expr)

        if self.params["acados"]["use_terminal_cost"]:
            ocp.cost.cost_type_e = 'EXTERNAL'
            cost_expr_e = sum(cost_expr)
            cost_expr_e = cs.substitute(cost_expr_e, model.u, [])
            model.cost_expr_ext_cost_e = cost_expr_e
            if self.params["acados"]["use_custom_hess"]:
                cost_hess_expr_e = sum(custom_hess_expr)[self.nu:, self.nu:]
                cost_hess_expr_e = cs.substitute(cost_hess_expr_e, model.u, [])
                model.cost_expr_ext_cost_custom_hess_e = cost_hess_expr_e

        # control input constraints
        ocp.constraints.lbu   = np.array(self.ssSymMdl["lb_u"])
        ocp.constraints.ubu   = np.array(self.ssSymMdl["ub_u"])
        ocp.constraints.idxbu = np.arange(self.nu)

        if self.params["acados"]["slack_enabled"]["u"]:
            ocp.constraints.idxsbu = np.arange(self.nu)
            ocp.constraints.lsbu   = np.zeros(self.nu)
            ocp.constraints.usbu   = np.zeros(self.nu)
            nsu = self.nu
        else:
            nsu = 0

        # state constraints
        ocp.constraints.lbx   = np.array(self.ssSymMdl["lb_x"])
        ocp.constraints.ubx   = np.array(self.ssSymMdl["ub_x"])
        ocp.constraints.idxbx = np.arange(self.nx)

        if self.params["acados"]["slack_enabled"]["x"]:
            ocp.constraints.idxsbx = np.arange(self.nx)
            ocp.constraints.lsbx   = np.zeros(self.nx)
            ocp.constraints.usbx   = np.zeros(self.nx)
            nsx = self.nx
        else:
            nsx = 0

        # terminal state constraints
        ocp.constraints.lbx_e   = np.array(self.ssSymMdl["lb_x"])
        ocp.constraints.ubx_e   = np.array(self.ssSymMdl["ub_x"])
        ocp.constraints.idxbx_e = np.arange(self.nx)

        if self.params["acados"]["slack_enabled"]["x_e"]:
            ocp.constraints.idxsbx_e = np.arange(self.nx)
            ocp.constraints.lsbx_e   = np.zeros(self.nx)
            ocp.constraints.usbx_e   = np.zeros(self.nx)
            nsx_e = self.nx
        else:
            nsx_e = 0

        # enhance the contraint with sicnav variables
        if self.agents.sicnav_enabled:
            ocp.constraints.lbu   = np.concatenate((ocp.constraints.lbu,   self.agents.u_lb))
            ocp.constraints.ubu   = np.concatenate((ocp.constraints.ubu,   self.agents.u_ub))
            ocp.constraints.lbx   = np.concatenate((ocp.constraints.lbx,   self.agents.x_lb))
            ocp.constraints.ubx   = np.concatenate((ocp.constraints.ubx,   self.agents.x_ub))
            ocp.constraints.lbx_e = np.concatenate((ocp.constraints.lbx_e, self.agents.x_lb))
            ocp.constraints.ubx_e = np.concatenate((ocp.constraints.ubx_e, self.agents.x_ub))

        # nonlinear inequality constraints
        h_expr_list_0 = []
        h_expr_list_0_names = []
        h_expr_list   = []
        h_expr_list_names   = []
        h_expr_list_e = []
        h_expr_list_e_names = []
        idxsh_0 = []
        idxsh   = []
        idxsh_e = []
        h_idx = 0
        slack_enabled_cfg = self.params["acados"]["slack_enabled"]
        use_arm_cstr = False
        for cst in constraints:
            # Determine input slices based on constraint name
            x = model.x if "agent" in cst.name else model.x[:self.ssSymMdl["nx"]]
            u = model.u if "agent" in cst.name else model.u[:self.ssSymMdl["nu"]]
            # Append constraint expression
            h_expr_list_0.append(cst.g_fcn(x, u, cst.p_sym))
            h_expr_list_0_names.extend([f"{cst.name}_r{i}" for i in range(cst.ng)])
            h_expr_list.append(cst.g_fcn(x, u, cst.p_sym))
            h_expr_list_names.extend([f"{cst.name}_r{i}" for i in range(cst.ng)])
            # save index of constraint for ORCA KKT equality constraint
            if "orca" in cst.name:
                orca_idx_i = h_idx + cst.n_kkt_ineq # skip KKT ineq
                orca_idx_e = h_idx + cst.ng
            elif "extendable" in cst.name:
                extendable_idx_i = h_idx
                extendable_idx_e = h_idx + cst.ng
                use_arm_cstr = True
                h_expr_list_e.append(cst.g_fcn(x, u, cst.p_sym))
                h_expr_list_e_names.extend([f"{cst.name}_r{i}" for i in range(cst.ng)])
            else:
                h_expr_list_e.append(cst.g_fcn(x, u, cst.p_sym))
                h_expr_list_e_names.extend([f"{cst.name}_r{i}" for i in range(cst.ng)])
            # Handle slack index if enabled
            if cst.slack_enabled and (slack_enabled_cfg["h"] or slack_enabled_cfg["h_0"] or slack_enabled_cfg["h_e"]):
                idxsh.extend(range(h_idx, h_idx + cst.ng))
                idxsh_0.extend(range(h_idx, h_idx + cst.ng))
                if "orca" not in cst.name:
                    idxsh_e.extend(range(h_idx, h_idx + cst.ng))
            h_idx += cst.ng


        nsh_0 = len(idxsh_0) if self.params["acados"]["slack_enabled"]["h_0"] else 0
        nsh   = len(idxsh)   if self.params["acados"]["slack_enabled"]["h"] else 0
        nsh_e = len(idxsh_e) if self.params["acados"]["slack_enabled"]["h_e"] else 0
        if len(h_expr_list) > 0:
            h_expr_0 = cs.vertcat(*h_expr_list_0)
            h_expr   = cs.vertcat(*h_expr_list)
            h_expr_e = cs.vertcat(*h_expr_list_e)
            h_expr_0_num = h_expr_0.shape[0]
            h_expr_num   = h_expr.shape[0]
            h_expr_e_num = h_expr_e.shape[0]

            model.con_h_expr_0   = h_expr_0
            ocp.constraints.uh_0 = np.zeros(h_expr_0_num)
            ocp.constraints.lh_0 = -INF*np.ones(h_expr_0_num)

            model.con_h_expr   = h_expr
            ocp.constraints.uh = np.zeros(h_expr_num)
            ocp.constraints.lh = -INF*np.ones(h_expr_num)

            model.con_h_expr_e   = cs.substitute(h_expr_e, model.u, [])
            ocp.constraints.uh_e = np.zeros(h_expr_e_num)
            ocp.constraints.lh_e = -INF*np.ones(h_expr_e_num)

            # set equality constraint for arm variables
            if use_arm_cstr:
                ocp.constraints.lh_0[extendable_idx_i:extendable_idx_e] = np.zeros(extendable_idx_e - extendable_idx_i)
                ocp.constraints.lh  [extendable_idx_i:extendable_idx_e] = np.zeros(extendable_idx_e - extendable_idx_i)
                ocp.constraints.lh_e[extendable_idx_i:extendable_idx_e] = np.zeros(extendable_idx_e - extendable_idx_i)

            # set lower bound for ORCA KKT eq to zero
            if self.agents.sicnav_enabled and self.agents.agent_model == "orca":
                ocp.constraints.lh_0[orca_idx_i:orca_idx_e] = np.zeros(orca_idx_e - orca_idx_i)
                ocp.constraints.lh  [orca_idx_i:orca_idx_e] = np.zeros(orca_idx_e - orca_idx_i)
            
        else:
            h_expr_num = 0

        # generate function for the constraints
        self.stage_con_fcn.append(cs.Function("stage_con_fcn", [model.x, model.u, model.p], [model.con_h_expr], {"post_expand": True}))
        self.stage_con_fcn_jacobian.append(cs.Function(
            "stage_con_fun_jacobian",
            [model.x, model.u, model.p],
            [cs.jacobian(model.con_h_expr, model.x)],
            {"post_expand": True}
        ))
        # generate cost function
        self.ext_cost_fcn_jacobian.append(cs.Function(
            "cost_expr_ext_cost_fcn", 
            [model.x, model.u, model.p], 
            [cs.jacobian(model.cost_expr_ext_cost, model.x)],
            {"post_expand": True}
        ))

        if h_expr_num > 0: 
            if nsh_0 > 0:
                ocp.constraints.idxsh_0 = np.array(idxsh_0)
                ocp.constraints.lsh_0   = np.zeros(nsh_0)
                ocp.constraints.ush_0   = np.zeros(nsh_0)
            if nsh > 0:
                ocp.constraints.idxsh = np.array(idxsh)
                ocp.constraints.lsh   = np.zeros(nsh)
                ocp.constraints.ush   = np.zeros(nsh)
            if nsh_e > 0:
                ocp.constraints.idxsh_e = np.array(idxsh_e)
                ocp.constraints.lsh_e   = np.zeros(nsh_e)
                ocp.constraints.ush_e   = np.zeros(nsh_e)

        # slack variables
        ns = nsx + nsu + nsh
        z = self.params["cost_params"]["slack"]["z"]
        Z = self.params["cost_params"]["slack"]["Z"]

        if ns > 0:
            ocp.cost.Zl = np.ones(ns) * Z
            ocp.cost.Zu = np.ones(ns) * Z
            ocp.cost.zl = np.ones(ns) * z
            ocp.cost.zu = np.ones(ns) * z

        ns_e = nsx_e + nsh_e
        if ns_e > 0:
            ocp.cost.Zl_e = np.ones(ns_e) * Z
            ocp.cost.Zu_e = np.ones(ns_e) * Z
            ocp.cost.zl_e = np.ones(ns_e) * z
            ocp.cost.zu_e = np.ones(ns_e) * z
            
        ns_0 = nsh_0 + nsu
        if ns_0 > 0:
            ocp.cost.Zl_0 = np.ones(ns_0) * Z
            ocp.cost.Zu_0 = np.ones(ns_0) * Z
            ocp.cost.zl_0 = np.ones(ns_0) * z
            ocp.cost.zu_0 = np.ones(ns_0) * z

        # initial condition
        ocp.constraints.x0 = self.x_bar[0]

        ocp.parameter_values = p_map.cat.full().flatten()

        # set options from config
        for key, val in self.params["acados"]["ocp_solver_options"].items():
            property = getattr(ocp.solver_options, key, None)
            if property is not None:
                setattr(ocp.solver_options, key, val)
            else:
                self.py_logger.warning(f"{key} not found in Acados solver options. Parameter is ignored.")
                
        # Construct AcadosOCPSolver
        json_file_name = str(self.output_dir/f"acados_ocp_{name}.json")
        if self.params["acados"]["cython"]["enabled"]:
            if self.params["acados"]["cython"]["action"] == "generate":
                AcadosOcpSolver.generate(ocp, json_file=json_file_name)
                AcadosOcpSolver.build(ocp.code_export_directory, with_cython=True)
                ocp_solver = AcadosOcpSolver.create_cython_solver(json_file_name)
            elif self.params["acados"]["cython"]["action"] == "load":
                # ctypes
                ## Note: skip generate and build assuming this is done before (in cython run)
                ocp_solver = AcadosOcpSolver(ocp, json_file=json_file_name, build=False, generate=False)
        else: 
            ocp_solver = AcadosOcpSolver(ocp, json_file = json_file_name, build=True)
        return ocp, ocp_solver, p_struct


    def get_orca_params(self, x_bar):
        """ Get the goal positions for the ORCA agents projecting the 
            current state of each human and robot forward in time using a CVMM
        """
        nxr = self.ssSymMdl["nx"]
        nqr = nxr - self.ssSymMdl["nu"]
        nxa = self.agents.list[0].ssSymMdl["nx"]
        na = self.agents.n_agents
        n_ra = 1 + na  # robot + agents
        time_coll_hor = self.params["sicnav"]["time_coll_hor"]
        x0 = x_bar[0, :]
        
        params = []
        for i in range(n_ra):
            if i == 0: # unused
                fk_base  = np.hstack(np.array(self.robot.kinSymMdls[self.robot.base_link_name](x0[:nqr])[0][:2]))
                fk_ee    = np.hstack(np.array(self.robot.kinSymMdls[self.robot.tool_link_name](x0[:nqr])[0][:2]))
                dfk_base = np.hstack(np.array(self.robot.diffKinSymMdls[self.robot.base_link_name](x0[:nxr])[0][:2]))
                dfk_ee   = np.hstack(np.array(self.robot.diffKinSymMdls[self.robot.tool_link_name](x0[:nxr])[0][:2]))
                goal_state = (fk_base + fk_ee)/2 + (dfk_base + dfk_ee)/2 * time_coll_hor
            else: # project the state of the agent with a CVMM
                pos_a = x0[nxr+(i-1)*nxa:nxr+i*nxa][:2]
                vel_a = x0[nxr+(i-1)*nxa:nxr+i*nxa][2:]

                if self.agents_goal_est is not None and any(goal_est is not None for goal_est in self.agents_goal_est):
                    # use the estimated goal state from the KF
                    goal_state = self.agents_goal_est[i-1]
                else:
                    if np.linalg.norm(vel_a) < 1e-6:
                        vel_a = 1e-6
                    goal_state = pos_a + vel_a * 3.0
            params.append(goal_state)
        params.append(self.params["sicnav"]["v_max_pref"])
        params.append(self.params["sicnav"]["a_max_pref"])
        params.append(self.params["sicnav"]["time_coll_hor"])
        params.append(self.params["sicnav"]["agents_radius"])
        return np.hstack(params)
    
    def warm_start_agents_orca_function(self, sicnav: Constraints.ORCAPredConstraints):
        hums_orca_consts_list = sicnav.hums_orca_consts_list
        assert len(hums_orca_consts_list) > 0
        hums_max_vel_consts = sicnav.hums_max_vel_consts
        assert len(hums_max_vel_consts) > 0
        hums_max_acc_consts = sicnav.hums_max_acc_consts
        assert len(hums_max_acc_consts) > 0
        hums_zeta_vel_consts = sicnav.hums_zeta_vel_consts
        assert len(hums_zeta_vel_consts) > 0
        hums_zeta_acc_consts = sicnav.hums_zeta_acc_consts
        assert len(hums_zeta_acc_consts) > 0

        # get dimensions 
        na      = sicnav.na
        nur     = sicnav.nur # number of robot control inputs
        nua     = sicnav.nua # (vx, vy, zeta, lambda_1, lambda_2, ..., lambda_n) for each agent
        nua_tot = self.agents.nu
        n_ra    = 1 + na # robot + agents
        # get symbolic casadi variables
        x_sym = sicnav.x_sym
        u_sym = sicnav.u_sym
        p_sym = sicnav.p_sym
        # initialize next control inputs for humans
        next_U_hums_orca = cs.MX.zeros((nua_tot, 1))

        for humA_idx in range(1, n_ra): # jump the robot at index 0
            # the cost based on v_pref
            cost_l = sicnav.cost_fcn[humA_idx-1](x_sym, u_sym, p_sym) \
                   + sicnav.zeta_vel_penal_fcn[humA_idx-1](x_sym, u_sym, p_sym) \
                   + sicnav.zeta_acc_penal_fcn[humA_idx-1](x_sym, u_sym, p_sym)
            # orca constraints NOTE: only dynamic humans
            orca_con_list = hums_orca_consts_list[humA_idx-1]
            # v_max constraint
            v_max_con = hums_max_vel_consts[humA_idx-1]
            # a_max constraint
            a_max_con = hums_max_acc_consts[humA_idx-1]
            # zeta_vel >= 0 constraint
            zeta_vel_con = hums_zeta_vel_consts[humA_idx-1]
            # zeta_acc >= 0 constraint
            zeta_acc_con = hums_zeta_acc_consts[humA_idx-1]
            # define set of constraints
            const_g = cs.vertcat(*(
                [orca(x_sym, u_sym, p_sym) for orca in orca_con_list] + 
                [v_max_con(x_sym, u_sym, p_sym)] +
                [a_max_con(x_sym, u_sym, p_sym)] +
                [zeta_vel_con(x_sym, u_sym, p_sym)]) +
                [zeta_acc_con(x_sym, u_sym, p_sym)]
            )

            # define the problem. NOTE: decision variables are (vx, vy, zeta) for each human
            prob = {'f': cost_l, 'x': u_sym, 'g': const_g, 'p': cs.vertcat(*(x_sym, p_sym))}
            # create directory for nlpsol output, overwriting if it exists
            nlpsol_output_dir = "../nlpsol_outputs"
            import shutil
            if os.path.exists(nlpsol_output_dir):
                shutil.rmtree(nlpsol_output_dir)
            os.makedirs(nlpsol_output_dir)
            # options for the solver
            opts = {
                # Output and Verbosity
                "print_time": False,
                "print_iteration": False,
                "print_header": False,
                "print_status": False,
                # Derivatives and Regularization
                "calc_lam_p": True,
                "calc_lam_x": True,
                "regularity_check": True,
                # Code Generation and Performance
                "expand": True,
                "jit": True,
                "compiler": "shell",
                "jit_options": {
                    "verbose": False,
                    "flags": ["-O3", "-ffast-math", "-mfma", "-mavx"],
                    "name": nlpsol_output_dir + f"/ws_solver_hum{humA_idx}"
                },
                # NLP Solver Control
                "max_iter": 10,
                # QP Solver Options
                "qpsol_options": {
                    "printLevel": "none",
                    "enableRegularisation": True
                }
            }
            # define the solver
            solver = cs.nlpsol(f'ws_solver_hum{humA_idx}', 'sqpmethod', prob, opts)
            # symbolic initial values
            zeta_vel_init = cs.MX(0.0)
            zeta_acc_init = cs.MX(0.0)
            x_init = cs.MX(u_sym)
            x_init[nur+(humA_idx-1)*na+2] = zeta_vel_init # set zeta_vel = 0 as initial condition
            x_init[nur+(humA_idx-1)*na+3] = zeta_acc_init # set zeta_acc = 0 as initial condition
            params = cs.vertcat(*(x_sym, p_sym))
            # store symbolic solution
            sol_return = solver(x0=x_init, ubg=0, p=params)
            sol_ans    = sol_return['x']
            _, v_next_opt, zeta_vel_opt, zeta_acc_opt, _ = sicnav.get_vars_humA(humA_idx, sol_ans)
            fin_cost   = sol_return['f']
            fin_consts = sol_return['g']
            fin_dual = sol_return['lam_g']
            # define casadi function
            humA_solver_func = cs.Function(f'ws_hum{humA_idx}_vnext', [x_sym, u_sym, p_sym], [v_next_opt, zeta_vel_opt, zeta_acc_opt, fin_cost, fin_consts, fin_dual], ['x', 'u', 'p'], ['v_next', 'zeta_vel_opt', 'zeta_acc_opt', 'fin_cost', 'fin_consts', 'fin_dual'])

            # use the solver to get the next_U_hums
            v_next, zeta_vel, zeta_acc, cost, consts, lambdas = humA_solver_func(x_sym, u_sym, p_sym)
            # store solution for humA
            next_U_hums_orca[(humA_idx-1)*nua : (humA_idx)*nua] = cs.vertcat(*(v_next, zeta_vel, zeta_acc, lambdas))
            next_U_hums_orca_fcn = cs.Function('next_U_hums_orca_fcn', [x_sym, u_sym, p_sym], [next_U_hums_orca], ['x', 'u', 'p'], ['next_U_hums_orca'])

            # compute the primal feasibility
            lam_g = cs.MX.sym('lam', consts.shape[0])
            Lagr = cost_l + lam_g.T @ const_g
            Lagr_grad_full = cs.jacobian(Lagr, u_sym)
            Lagr_grad = Lagr_grad_full[nur+(humA_idx-1)*nua : nur+(humA_idx-1)*nua+4] # extract (vx, vy, zeta_vel, zeta_acc) vars
            Lagr_grad_sym_fcn = cs.Function(f'Lagr_grad_hum{humA_idx}', [x_sym, u_sym, p_sym, lam_g], [Lagr_grad], ['x', 'u', 'p', 'lam_g'], ['Lagr_grad'])
            Lagr_grad_fin = Lagr_grad_sym_fcn(x_sym, u_sym, p_sym, lambdas)
            Lagr_grad_fcn = cs.Function(f'Lagr_grad_fcn_hum{humA_idx}', [x_sym, u_sym, p_sym], [Lagr_grad_fin], ['x', 'u', 'p'], ['Lagr_grad_fcn'])
        return next_U_hums_orca_fcn, Lagr_grad_fcn
    
    def unrolling_human_state_inputs_orca(self, next_u_orca : cs.Function, stationarity_fcn : cs.Function, x_bar, p_bar):
        """unrolling_human_state_inputs_orca
        Compute the state and variables of each human along the prediction horizon for wormstarting orca KKT condition.
        :param next_u_orca: casadi function to get next control inputs for humans
        :param x_bar: initial state
        :param u_bar: initial control inputs + human variables
        :param p_bar: parameter for casadi functions
        :return: unrolled control inputs for humans
        """
        # ua = (vx, vy, zeta, lambda_1, lambda_2, ..., lambda_n) for each agent
        nur = self.ssSymMdl["nu"] 
        x_orca = np.zeros([self.N + 1, self.nx])
        u_orca = np.zeros([self.N, self.nu])
        x_orca[0, :] = x_bar[0, :].copy()
        stationarity_orca = []
        for k in range(self.N):
            x_k = x_orca[k, :].copy()
            u_k = u_orca[k, :].copy()
            # get the next control inputs for humans
            u_k[nur:] = np.array(next_u_orca(x_k, u_k, p_bar)).flatten()
            u_orca[k, :]   = u_k.copy()
            x_orca[k+1, :] = np.array(self.dyn(x_k, u_k)).flatten()
            stationarity_orca.append(np.array(stationarity_fcn(x_k, u_k, p_bar)).flatten())
        return x_orca, u_orca, stationarity_orca