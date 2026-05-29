from abc import ABC, abstractmethod

import numpy as np
import casadi as cs
from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.MPCCostFunctions import TrajectoryTrackingCostFunction
from sm2ith_utils.casadi_struct import casadi_sym_struct

class Constraint(ABC):
    def __init__(self, nx, nu, name):
        """ MPC cost functions base class

        :param dt: discretization time step
        :param nx: state dim
        :param nu: control dim
        :param N:  prediction window
        :param name: name to identify the constraint
        """

        self.nx = nx
        self.nu = nu
        self.name = name

        self.x_sym = cs.MX.sym('x', nx)
        self.u_sym = cs.MX.sym('u', nu)

        self.p_dict = None
        self.p_stuct = None
        self.p_sym = None

        self.name = name
        self.slack_enabled = False
        super().__init__()
        return

    @abstractmethod
    def check(self, x, u, p):
        pass

    def get_p_dict(self, sym=True):
        if self.p_dict is None:
            return None
        else:
            if sym:
                return {key +f"_{self.name}":val for (key, val) in self.p_dict.items()}
            else:
                return {key +f"_{self.name}":cs.DM.zeros(val.shape) for (key, val) in self.p_dict.items()}
    
    def get_p_dict_default(self, stage_e=False):
        p_dict = self.get_p_dict(False)
        return p_dict
    
    def set_p_dict(self, p_dict):
        self.p_dict = p_dict
        self.p_struct = casadi_sym_struct(p_dict)
        self.p_sym = self.p_struct.cat
        return

class NonlinearConstraint(Constraint):
    def __init__(self, nx, nu, ng, g_fcn, p_dict, constraint_name):
        """ nonlinear inequality constraint
                            g(x, u, p) < 0

        :param nx: state dim
        :param nu: control dim
        :param ng: constraint dim
        :param N:  prediction window
        :param g_fcn: g_fcn(x_bar_sym, u_bar_sym,*params_sym) casadi.Function
        :param constraint_name: name to identify the constraint
        """
        super().__init__(nx, nu, constraint_name)
        self.ng = ng

        self.set_p_dict(p_dict)
        
        self.g_fcn = g_fcn
        if self.g_fcn is not None:
            self.g_eqn = g_fcn(self.x_sym, self.u_sym, self.p_sym)
            assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        else:
            self.g_eqn = None
        return
    
    def check(self, x, u, p):
        g = self.g_fcn(x, u, p)
        return g

class HierarchicalTrackingConstraint(NonlinearConstraint):
    def __init__(self, cost_fcn_obj: TrajectoryTrackingCostFunction, name="Hierarchy"):
        """ Hierarchical Tracking constraint |e(x, u, r)| < |e_bar_p|

        :param cost_fcn_obj: an instance of class ctrl.MPCCostFunctions.TrackingCostFunction
        :param name: name to identify the constraint
        """

        nx = cost_fcn_obj.nx
        nu = cost_fcn_obj.nu
        ng = cost_fcn_obj.e_eqn.shape[0]*2
        p_dict = cost_fcn_obj.get_p_dict()
        p_dict["e_p"] = cs.MX.sym("e_p_"+name, cost_fcn_obj.e_eqn.shape[0])
        super().__init__(nx, nu, ng, None, p_dict, name)
        self.cost_fcn_obj = cost_fcn_obj

        e_eqn = cost_fcn_obj.e_fcn(self.x_sym, self.u_sym, self.p_struct["r_"+cost_fcn_obj.name])  
        e_p_abs_eqn = cs.fabs(self.p_struct["e_p"])

        self.g_eqn = cs.vertcat(e_eqn, -e_eqn) - cs.vertcat(e_p_abs_eqn, e_p_abs_eqn)
        self.g_fcn = cs.Function("g_"+self.name, [self.x_sym, self.u_sym, self.p_struct.cat], [self.g_eqn])
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"

        self.g_grad_eqn = cs.jacobian(self.g_eqn, cs.veccat(self.u_sym, self.x_sym))
        self.g_grad_fcn = cs.Function("g_grad", [self.x_sym, self.u_sym, self.p_sym], [self.g_grad_eqn])
        return

    def get_p_dict(self, sym=True):
        if self.p_dict is None:
            return None
        else:
            p_dict = {}
            for (key, val) in self.p_dict.items():
                if key == "e_p":
                    p_dict[key+f"_{self.name}"] = val if sym else cs.DM.zeros(val.shape)
                else:
                    p_dict[key] = val if sym else cs.DM.zeros(val.shape)
            return p_dict
    
    def get_p_dict_default(self, stage_e=False):
        p_dict = self.get_p_dict(False)
        if p_dict is not None:
            p_cost = self.cost_fcn_obj.get_p_dict_default(stage_e)
            p_dict.update(p_cost)
        return p_dict
    
class SignedDistanceConstraint(NonlinearConstraint):
    def __init__(self, robot_mdl, signed_distance_fcn, d_safe, name="obstacle"):
        """ Signed Distance Constraint
                   - (sd(x_k, param1, param2, ...) - d_safe) < 0

        :param robot_mdl: class sm2ith_control.robot.MobileManipulator3D
        :param signed_distance_fcn: signed distance model, casadi function
        :param d_safe: safe clearance, scalar, same for all body pairs
        :param name: name of this constraint
        """
        nx = robot_mdl.ssSymMdl["nx"]
        nu = robot_mdl.ssSymMdl["nu"]
        nq = robot_mdl.q_sym.size()[0]
        ng = signed_distance_fcn.size_out(0)[0]
        p_sym = signed_distance_fcn.mx_in()[1:]
        p_name = signed_distance_fcn.name_in()[1:]
        p_dict = {name:sym for (name, sym) in zip(p_name, p_sym)}

        super().__init__(nx, nu, ng, None, p_dict, name)

        self.g_eqn = -signed_distance_fcn(self.x_sym[:nq], *[self.p_struct[k] for k in self.p_dict.keys()]) + d_safe

        self.g_fcn = cs.Function("g_"+self.name, [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn])

        self.g_grad_eqn = cs.jacobian(self.g_eqn, cs.veccat(self.u_sym, self.x_sym))
        self.g_grad_fcn = cs.Function("g_grad", [self.x_sym, self.u_sym, self.p_sym], [self.g_grad_eqn])

        self.slack_enabled = True
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        return
    
class SignedDistanceConstraintCBF(NonlinearConstraint):
    def __init__(self, robot_mdl, signed_distance_fcn, d_safe, name="obstacle"):
        """ Signed Distance Constraint
                    h(x) = (sd(x_k, param1, param2, ...) - d_safe) > 0
            Signed Distance CBF Constraint
                    L_fh(x) + L_gh(x) + gamma * h(x) >= 0
                    x_dot = f(x) + g(x)u

        :param robot_mdl: class sm2ith_control.robot.MobileManipulator3D
        :param signed_distance_fcn: signed distance model, casadi function
        :param d_safe: safe clearance, scalar, same for all body pairs
        :param name: name of this constraint
        """
        nx = robot_mdl.ssSymMdl["nx"]
        nu = robot_mdl.ssSymMdl["nu"]
        nq = robot_mdl.q_sym.size()[0]
        ng = signed_distance_fcn.size_out(0)[0]
        p_sym = signed_distance_fcn.mx_in()[1:]
        p_name = signed_distance_fcn.name_in()[1:]
        p_dict = {name:sym for (name, sym) in zip(p_name, p_sym)}
        p_dict["gamma"] = cs.MX.sym('gamma')

        super().__init__(nx, nu, ng, None, p_dict, name)

        h_eqn = signed_distance_fcn(self.x_sym[:nq], *[self.p_struct[k] for k in p_name]) - d_safe
        
        h_grad_eqn = cs.jacobian(h_eqn, self.x_sym)
        gammas = [self.p_dict["gamma"]*2, self.p_dict["gamma"]]
        gamma = cs.conditional(h_eqn>0, gammas, 0, False)
        self.g_eqn = -(h_grad_eqn[:, :nq] @ self.x_sym[nq:] + self.p_dict["gamma"]*h_eqn)/5

        self.g_fcn = cs.Function("g_"+self.name+"_CBF", [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn])

        self.g_grad_eqn = cs.jacobian(self.g_eqn, cs.veccat(self.u_sym, self.x_sym))
        self.g_grad_fcn = cs.Function("g_grad", [self.x_sym, self.u_sym, self.p_sym], [self.g_grad_eqn])
        self.gamma_fcn = cs.Function("gamma", [self.x_sym, self.u_sym, self.p_sym], [gamma])

        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        self.slack_enabled = True
        return

    def check_gamma(self, x, u, p):
        gamma = self.gamma_fcn(x, u, p)
        return gamma
    



class ExtendableArmConstraint(NonlinearConstraint):
    def __init__(self, robot_mdl, name="extendable_arm"):
        """ extendableArmConstraint
                   d1 == d2 == d3 == d4

        :param robot_mdl: class sm2ith_control.robot.MobileManipulator3D
        :param signed_distance_fcn: signed distance model, casadi function
        :param d_safe: safe clearance, scalar, same for all body pairs
        :param name: name of this constraint
        """
        nx = robot_mdl.ssSymMdl["nx"]
        nu = robot_mdl.ssSymMdl["nu"]
        ng = 3
        p_dict = {}
        super().__init__(nx, nu, ng, None, p_dict, name)

        assert self.x_sym.size()[0] == 29, "hardcoded horizontal arm state taken"
        self.g_eqn = cs.vertcat(
            self.x_sym[6] - self.x_sym[7],
            self.x_sym[7] - self.x_sym[8],
            self.x_sym[8] - self.x_sym[9],
        )
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        self.g_fcn = cs.Function("g_"+self.name, [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn])
        return


class WheelBoxConstraints(NonlinearConstraint):
    def __init__(self, robot_mdl, name="wheel"):
        """ Signed Distance Constraint
                   lb_w < w < ub_w

        :param robot_mdl: class sm2ith_control.robot.MobileManipulator3D
        :param signed_distance_fcn: signed distance model, casadi function
        :param d_safe: safe clearance, scalar, same for all body pairs
        :param name: name of this constraint
        """
        nx = robot_mdl.ssSymMdl["nx"]
        nu = robot_mdl.ssSymMdl["nu"]
        ng = 4 #
        p_dict = {}
        super().__init__(nx, nu, ng, None, p_dict, name)

        # each wheel xyz = "0.0 0.17035 0.0508"
        d = 0.3227454884016623
        Tinv = cs.DM([[1, -d/2],[1, d/2]])

        v_w = self.x_sym[nx-nu:nx-nu+2]
        v_w_lb = cs.DM([-0.3, -0.3])  # lower bound for wheel velocities
        v_w_ub = cs.DM([0.3, 0.3])    # upper bound for wheel velocities
        self.g_eqn = cs.vertcat(v_w_lb - Tinv @ v_w, Tinv @ v_w - v_w_ub)
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        self.g_fcn = cs.Function("g_"+self.name, [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn])
        return
    



        
       
def compute_static_capsule(p1, p2, d_safe, p_robot):
    assert p1.shape[0] == 3 and p2.shape[0] == 3, "p1 and p2 must be 3D vectors"
    # define line segment passing through p1 and p2
    V = p2 - p1
    Vsq = V.T @ V
    # safety radius around the line segment
    safety_radius = d_safe + 0.2
    def V_large():
        W =  p_robot - p1
        norm_wrt_line = (W.T @ V) / Vsq
        return cs.fmax(cs.fmin(norm_wrt_line, 1.0), 0.0)
    norm_wrt_line_clamped = cs.if_else(
        Vsq > 1e-3,
        V_large(),
        0.0,
        True
    )
    # take closest point on the line segment
    closest_point = p1 + norm_wrt_line_clamped * V
    # normal vector between agent and line segment
    d_vec = (p_robot - closest_point)
    constraint_val = (d_vec.T @ d_vec - safety_radius**2) # ≥ 0
    return constraint_val
                              
class StaticCapsuleCollisionConstraintsDTCBF(NonlinearConstraint):
    def __init__(self, robot_mdl, name="static_collision"):
        nx = robot_mdl.ssSymMdl["nx"]
        nu = robot_mdl.ssSymMdl["nu"]
        nq = nx - nu
        ng = 3
        object_pos       = cs.MX.sym("object_pos", 3)
        cylinder_rad     = cs.MX.sym("cylinder_rad", 1)
        robot_radii      = cs.MX.sym("robot_radii", 3) # base, l2_arm, wrist_roll
        gamma_static_cbf = cs.MX.sym("gamma_static_cbf", 1)
        p_dict = {
            "object_pos"      : object_pos,
            "cylinder_rad"    : cylinder_rad,
            "robot_radii"     : robot_radii,
            "gamma_static_cbf": gamma_static_cbf
        }
        super().__init__(nx, nu, ng, None, p_dict, name)
        cylinder_rad_act = cs.fmin(object_pos[2], cylinder_rad)
        p1 = cs.MX(object_pos)
        p1[2] = p1[2] - cylinder_rad_act # move the point of the capsule down by the radius
        p2 = cs.MX(p1)
        p2[2] = cs.DM(-0.25)

        # define next state
        x_sym_k1 = robot_mdl.ssSymMdl["fmdlk"](self.x_sym[:nx], self.u_sym[:nu])
        # forward kinematics at time k
        fk_base, th_base_k = robot_mdl.kinSymMdls[robot_mdl.base_link_name](self.x_sym[:nq])
        fk_wrist, _ = robot_mdl.kinSymMdls["link_wrist_roll"](self.x_sym[:nq])
        fk_l2,    _ = robot_mdl.kinSymMdls["link_arm_l2"](self.x_sym[:nq])
        # forward kinematics at time k+1
        fk_base_k1, th_base_k1 = robot_mdl.kinSymMdls[robot_mdl.base_link_name](x_sym_k1[:nq])
        fk_wrist_k1, _ = robot_mdl.kinSymMdls["link_wrist_roll"](x_sym_k1[:nq])
        fk_l2_k1,    _ = robot_mdl.kinSymMdls["link_arm_l2"](x_sym_k1[:nq])

        g_eqn = cs.vertcat(
            compute_static_capsule(p1, p2, cylinder_rad_act + robot_radii[0], cs.vertcat(fk_base, cs.DM(0.0))),
            compute_static_capsule(p1, p2, cylinder_rad_act + robot_radii[1], fk_l2),
            compute_static_capsule(p1, p2, cylinder_rad_act + robot_radii[2], fk_wrist),
        ) # ≥ 0

        g_eqn_k1 = cs.vertcat(
            compute_static_capsule(p1, p2, cylinder_rad_act + robot_radii[0], cs.vertcat(fk_base_k1, cs.DM(0.0))),
            compute_static_capsule(p1, p2, cylinder_rad_act + robot_radii[1], fk_l2_k1),
            compute_static_capsule(p1, p2, cylinder_rad_act + robot_radii[2], fk_wrist_k1),
        ) # ≥ 0

        self.g_eqn = -(g_eqn_k1 - (1 - gamma_static_cbf) * g_eqn) # ≤ 0
        self.g_fcn = cs.Function("g_"+self.name, [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn]).expand()

        self.g_grad_eqn = cs.jacobian(self.g_eqn, cs.veccat(self.u_sym, self.x_sym))
        self.g_grad_fcn = cs.Function("g_grad", [self.x_sym, self.u_sym, self.p_sym], [self.g_grad_eqn]).expand()
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"

        self.slack_enabled = True
        return



def compute_arm_avoidance(robot_mdl, clearance, agents_radius, x, nqr):
    fk_l4, _ = robot_mdl.kinSymMdls["link_arm_l4"](x[:nqr])
    fk_l0, _ = robot_mdl.kinSymMdls["link_arm_l0"](x[:nqr])
    mid_pt = (fk_l4 + fk_l0) / 2
    diff = fk_l4 - mid_pt
    rad_sq = diff[0]**2 + diff[1]**2 + diff[2]**2 + clearance**2 + agents_radius**2
    return mid_pt, rad_sq

def compute_arm_capsule(p1, p2, d_safe, x, nxr, na):
    assert p1.shape[0] == 2 and p2.shape[0] == 2, "p1 and p2 must be 2D vectors"
    # define line segment passing through p1 and p2
    V = p2 - p1
    Vsq = V.T @ V
    # safety radius around the line segment
    safety_radius = d_safe + 0.2
    const_val_list = []
    for j in range(na):
        agent_pos = x[nxr + j*4:nxr + j*4 + 2]
        def V_large():
            W =  agent_pos - p1
            norm_wrt_line = (W.T @ V) / Vsq
            return cs.fmax(cs.fmin(norm_wrt_line, 1.0), 0.0)
        norm_wrt_line_clamped = cs.if_else(
            Vsq > 1e-3,
            V_large(),
            0.0,
            True
        )
        # take closest point on the line segment
        closest_point = p1 + norm_wrt_line_clamped * V
        # normal vector between agent and line segment
        d_vec = (agent_pos - closest_point)
        constraint_val = (d_vec.T @ d_vec - safety_radius**2) # ≥ 0
        const_val_list.append(constraint_val)
    return const_val_list

def obstacle_avoidance_constraints(x, fk, d_safe_sq, nxr, na):
    g_eqn = [
        ((fk[0] - x[nxr + j*4])**2 + 
         (fk[1] - x[nxr + j*4 + 1])**2 - 
         (d_safe_sq)) 
         for j in range(na)
    ]
    return g_eqn

def alpha_fun(p_base, theta_base, x, nxr, na):
    """ Compute agent positions with respect to robot base link frame and return a function alpha = 100 * y²
        :param pos_r: position of the robot wrt the world frame, 2D vector
        :param rot_r: rotation of the robot wrt the world frame, theta
        :param pos_a: position of the agent wrt the world frame, 2D vector
        :return: y position of the agent in the robot base link frame
        :return: alpha value for the half-plane constraint
    """
    y_agent_wrt_base = []
    alpha = []
    R_base = cs.MX.zeros(2, 2)
    R_base[0, 0] =  cs.cos(theta_base)
    R_base[1, 0] =  cs.sin(theta_base)
    R_base[0, 1] = -cs.sin(theta_base)
    R_base[1, 1] =  cs.cos(theta_base)
    for j in range(na):
        p_agent_j = x[nxr + j*2:nxr + j*2 + 2]
        p_base_agent = p_agent_j - p_base
        y_agent_wrt_base.append((R_base.T @ p_base_agent)[1])
        alpha.append(1 + 100 * y_agent_wrt_base[j])
    return y_agent_wrt_base, alpha


class AgentAvoidanceConstraints(NonlinearConstraint):
    def __init__(self, robot_mdl, agents, params, name="agent_avoidance"):
        """ Avoid Human Constraints with robot
            
            Inequality constraint: (xr-xa)² + (yr-ya)² - d_safe² ≥ 0
            Reformulated as: -[(xr-xa)² + (yr-ya)² - d_safe²] ≤ 0
        
        :param robot_mdl: class sm2ith_control.robot.MobileManipulator3D
        :param agents: class sm2ith_control.robot.Agents
        :param params: dictionary containing the parameters for the constraint
            - coverage_names: list of names for collision avoidance
            - coverage_radii: list of radii around each link
            - slack_enabled: to allow for slacking of the constraint
        :param name: name of this constraint
        """
        nxr = robot_mdl.ssSymMdl["nx"]
        nur = robot_mdl.ssSymMdl["nu"]
        nqr = nxr - nur
        nu = robot_mdl.ssSymMdl["nu"] + agents.nu
        na = agents.n_agents
        nx = nxr + agents.nx
        # get parameters
        coverage_radii  = params["coverage_radii"]
        slack_enabled   = params["slack_enabled"]
        ng = 3 * na
        clearance     = cs.MX.sym("clearance", 1)
        agents_radius = cs.MX.sym("agents_radius", 1)
        p_dict = {
            "clearance": clearance,
            "agents_radius": agents_radius
        }

        super().__init__(nx, nu, ng, None, p_dict, name)

        g_eqn = [] # (xr-xa)² + (yr-ya)² - d_safe² ≥ 0

        # take forward kinematics for x_k
        fk_l4, _            = robot_mdl.kinSymMdls["link_lift"](self.x_sym[:nqr])
        fk_ee, _            = robot_mdl.kinSymMdls[robot_mdl.tool_link_name](self.x_sym[:nqr])
        fk_base, theta_base = robot_mdl.kinSymMdls[robot_mdl.base_link_name](self.x_sym[:nqr])

        # constraint for the base
        base_rad = coverage_radii[0]
        g_eqn.extend(obstacle_avoidance_constraints(self.x_sym,  fk_base, (base_rad + agents_radius + clearance)**2, nxr, na))
        # constraint for the arm
        g_eqn.extend(compute_arm_capsule(fk_l4[:2] + cs.vertcat(cs.cos(theta_base), cs.sin(theta_base)) * base_rad, fk_ee[:2], clearance + agents_radius, self.x_sym, nxr, na))
        g_eqn.extend(compute_arm_capsule(fk_l4[:2] - cs.vertcat(cs.cos(theta_base), cs.sin(theta_base)) * base_rad, fk_ee[:2], clearance + agents_radius, self.x_sym, nxr, na))

        # constraint equation
        self.g_eqn = -cs.vertcat(*g_eqn) # NOTE: reverted sign here to have it ≤ 0
        self.g_fcn = cs.Function("g_"+self.name, [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn]).expand()

        self.g_grad_eqn = cs.jacobian(self.g_eqn, cs.veccat(self.u_sym, self.x_sym))
        self.g_grad_fcn = cs.Function("g_grad", [self.x_sym, self.u_sym, self.p_sym], [self.g_grad_eqn]).expand()
        # set slack variable
        self.slack_enabled = slack_enabled
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        return
    

class AgentAvoidanceConstraintsCBF(NonlinearConstraint):
    def __init__(self, robot_mdl, agents, params, name="agent_avoidance"):
        """ Avoid Human Constraints with robot
                h(x) = (xr-xa)² + (yr-ya)² - d_safe² ≥ 0
            CBF Constraint version:
                ∂h/∂x * ẋ + γ * h(x) ≥ 0
        
        :param robot_mdl: class sm2ith_control.robot.MobileManipulator3D
        :param agents: class sm2ith_control.robot.Agents
        :param params: dictionary containing the parameters for the constraint
            - coverage_names: list of names for collision avoidance
            - coverage_radii: list of radii around each link
            - slack_enabled: to allow for slacking of the constraint
        :param name: name of this constraint
        """
        # get the dimensions
        nxr = robot_mdl.ssSymMdl["nx"]
        nur = robot_mdl.ssSymMdl["nu"]
        nqr = nxr - nur
        nu = nur + agents.nu
        nx = nxr + agents.nx
        na = agents.n_agents
        # get parameters
        coverage_radii  = params["coverage_radii"]
        slack_enabled   = params["slack_enabled"]
        # get number of constraints
        ng = 3 * na
        # parameters
        clearance     = cs.MX.sym("clearance", 1)
        agents_radius = cs.MX.sym("agents_radius", 1)
        gamma_ct_cbf  = cs.MX.sym("gamma_ct_cbf", 1)
        p_dict = {
            "clearance": clearance,
            "agents_radius": agents_radius,
            "gamma_ct_cbf": gamma_ct_cbf
        }

        super().__init__(nx, nu, ng, None, p_dict, name)

        h_eqn = [] # (xr-xa)² + (yr-ya)² - d_safe² ≥ 0

        # take forward kinematics for x_k
        fk_l4, _            = robot_mdl.kinSymMdls["link_lift"](self.x_sym[:nqr])
        fk_ee, _            = robot_mdl.kinSymMdls[robot_mdl.tool_link_name](self.x_sym[:nqr])
        fk_base, theta_base = robot_mdl.kinSymMdls[robot_mdl.base_link_name](self.x_sym[:nqr])

        # constraint for the base
        base_rad = coverage_radii[0]
        h_eqn.extend(obstacle_avoidance_constraints(self.x_sym,  fk_base, (base_rad + agents_radius + clearance)**2, nxr, na))
        # constraint for the arm
        h_eqn.extend(compute_arm_capsule(fk_l4[:2] + cs.vertcat(cs.cos(theta_base), cs.sin(theta_base)) * base_rad, fk_ee[:2], clearance + agents_radius, self.x_sym, nxr, na))
        h_eqn.extend(compute_arm_capsule(fk_l4[:2] - cs.vertcat(cs.cos(theta_base), cs.sin(theta_base)) * base_rad, fk_ee[:2], clearance + agents_radius, self.x_sym, nxr, na))

        # computing the CBF constraint
        h_grad_eqn = cs.jacobian(cs.vertcat(*h_eqn), self.x_sym)
        sys_mdl = cs.vertcat(*[robot_mdl.ssSymMdl["fmdl"](self.x_sym[:nxr], self.u_sym[:nur]),
                               agents.fmdls(self.x_sym[nxr:], self.u_sym[nur:])])
        
        # constraint equation
        self.g_eqn = -(h_grad_eqn @ sys_mdl + gamma_ct_cbf*cs.vertcat(*h_eqn))
        self.g_fcn = cs.Function("g_"+self.name+"_CBF", [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn]).expand()

        self.g_grad_eqn = cs.jacobian(self.g_eqn, cs.veccat(self.u_sym, self.x_sym))
        self.g_grad_fcn = cs.Function("g_grad", [self.x_sym, self.u_sym, self.p_sym], [self.g_grad_eqn]).expand()
        # set slack variable
        self.slack_enabled = slack_enabled
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        return
    

class AgentAvoidanceConstraintsDTCBF(NonlinearConstraint):
    def __init__(self, robot_mdl, agents, params, name="agent_avoidance"):
        """ Avoid Human Constraints with robot
                h(x) = (xr-xa)² + (yr-ya)² - d_safe² ≥ 0
            DT-CBF Constraint version:
                h(x_{k+1}) - (1 - γ)h(x_k) ≥ 0
        
        :param robot_mdl: class sm2ith_control.robot.MobileManipulator3D
        :param agents: class sm2ith_control.robot.Agents
        :param params: dictionary containing the parameters for the constraint
            - coverage_names: list of names for collision avoidance
            - coverage_radii: list of radii around each link
            - slack_enabled: to allow for slacking of the constraint
        :param name: name of this constraint
        """
        # get the dimensions
        nxr = robot_mdl.ssSymMdl["nx"]
        nur = robot_mdl.ssSymMdl["nu"]
        nqr = nxr - nur
        nu = nur + agents.nu
        nx = nxr + agents.nx
        na = agents.n_agents
        # get parameters
        coverage_radii  = params["coverage_radii"]
        slack_enabled   = params["slack_enabled"]
        # get number of constraints
        ng = 3*na
        # parameters
        clearance     = cs.MX.sym("clearance", 1)
        agents_radius = cs.MX.sym("agents_radius", 1)
        gamma_dt_cbf  = cs.MX.sym("gamma_dt_cbf", 1) 
        p_dict = {
            "clearance": clearance,
            "agents_radius": agents_radius,
            "gamma_dt_cbf": gamma_dt_cbf,
        }
        super().__init__(nx, nu, ng, None, p_dict, name)

        h_eqn = []
        h_eqn_k1 = []
        x_sym_k1 = cs.vertcat(*[
            robot_mdl.ssSymMdl["fmdlk"](self.x_sym[:nxr], self.u_sym[:nur]),
            agents.fmdlsk(self.x_sym[nxr:], self.u_sym[nur:])
        ])
        # take forward kinematics for x_k
        fk_l4, _            = robot_mdl.kinSymMdls["link_lift"](self.x_sym[:nqr])
        fk_ee, _            = robot_mdl.kinSymMdls[robot_mdl.tool_link_name](self.x_sym[:nqr])
        fk_base, theta_base = robot_mdl.kinSymMdls[robot_mdl.base_link_name](self.x_sym[:nqr])
        # take forward kinematics for x_k+1
        fk1_l4, _               = robot_mdl.kinSymMdls["link_lift"](x_sym_k1[:nqr])
        fk1_ee, _               = robot_mdl.kinSymMdls[robot_mdl.tool_link_name](x_sym_k1[:nqr])
        fk1_base, theta_k1_base = robot_mdl.kinSymMdls[robot_mdl.base_link_name](x_sym_k1[:nqr])

        # constraint for the base
        base_rad = coverage_radii[0]
        h_eqn.extend(obstacle_avoidance_constraints(self.x_sym,  fk_base, (base_rad + agents_radius + clearance)**2, nxr, na))
        h_eqn_k1.extend(obstacle_avoidance_constraints(x_sym_k1, fk1_base, (base_rad + agents_radius + clearance)**2, nxr, na))

        # constraint for the arm
        h_eqn.extend(compute_arm_capsule(fk_l4[:2] + cs.vertcat(cs.cos(theta_base), cs.sin(theta_base)) * base_rad, fk_ee[:2], clearance + agents_radius, self.x_sym, nxr, na))
        h_eqn.extend(compute_arm_capsule(fk_l4[:2] - cs.vertcat(cs.cos(theta_base), cs.sin(theta_base)) * base_rad, fk_ee[:2], clearance + agents_radius, self.x_sym, nxr, na))
        h_eqn_k1.extend(compute_arm_capsule(fk1_l4[:2] + cs.vertcat(cs.cos(theta_k1_base), cs.sin(theta_k1_base)) * base_rad, fk1_ee[:2], clearance + agents_radius, x_sym_k1, nxr, na))
        h_eqn_k1.extend(compute_arm_capsule(fk1_l4[:2] - cs.vertcat(cs.cos(theta_k1_base), cs.sin(theta_k1_base)) * base_rad, fk1_ee[:2], clearance + agents_radius, x_sym_k1, nxr, na))

        # computing the CBF constraint
        self.g_eqn = -(cs.vertcat(*h_eqn_k1) - (1 - gamma_dt_cbf)*cs.vertcat(*h_eqn))
        self.g_fcn = cs.Function("g_"+self.name+"_CBF", [self.x_sym, self.u_sym, self.p_sym], [self.g_eqn]).expand()

        self.g_grad_eqn = cs.jacobian(self.g_eqn, cs.veccat(self.u_sym, self.x_sym))
        self.g_grad_fcn = cs.Function("g_grad", [self.x_sym, self.u_sym, self.p_sym], [self.g_grad_eqn]).expand()
        # set slack variable
        self.slack_enabled = slack_enabled
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        return
    





numstab_epsilon = 1e-6

def det(vector1, vector2):
    return vector1[0] * vector2[1] - vector1[1] * vector2[0]

def abs_sq(vector1):
    return vector1.T @ vector1

def safe_divide(numer, denom):
    return numer * denom / (denom*denom + numstab_epsilon)
class ORCAPredConstraints(NonlinearConstraint):
    def __init__(self, robot_mdl, agents, params, name="orca_prediction_orca"):
        """ Safe and Interactive Crowd Navigation Constraints
            Getting ORCA KKT constraints
        """

        self.robot_mdl = robot_mdl
        self.agents    = agents
        self.params    = params

        # number of 
        self.nxr = self.robot_mdl.ssSymMdl["nx"]
        self.nur = self.robot_mdl.ssSymMdl["nu"]
        self.nqr = self.nxr - self.nur
        self.nxa = self.agents.list[0].ssSymMdl["nx"] # for a single agent
        self.nua = self.agents.list[0].ssSymMdl["nu"]
        self.nx  = self.nxr + self.agents.nx
        self.na  = self.agents.n_agents
        self.nu = self.nur + self.agents.nu
        self.n_ra = 1 + self.na  # number of robot + agents
        # the number of constraints depends only on the number of agents:
        #  - (2(4+na)na): KKT inequality for each human
        #  - ((3+4+na)*na): KKT equality for each human. 3 for lagrangian + half inequality
        # NOTE: the following are used to compute the ORCA constraints
        #  - ((na(na-1))+na): ORCA constraints = number of directed connections between humans + each human pointing to the robot 
        #  - (na): max velocity for each human 
        #  - (na): max acceleration for each human 
        #  - (na): slack variable for dynamic obstacles constraints
        #  - (na): slack variable for human acceleration constraints
        ng = 3*self.na**2 + 15*self.na # true KKT conditions dimensions

        # symbolic variables
        self.x_sym = cs.MX.sym('x', self.nx)
        self.u_sym = cs.MX.sym('u', self.nu)
        self.agent_radius  = cs.MX.sym("agents_radius", 1)
        self.time_coll_hor = cs.MX.sym("time_coll_hor", 1)
        self.v_max_pref    = cs.MX.sym("v_max_pref", 1) # max velocity for each agent
        self.a_max_pref    = cs.MX.sym("a_max_pref", 1) # max acceleration for each agent
        p_dict = {}
        for i in range(self.na+1):
            goal = cs.MX.sym(f'goal_{i}', 2)  # goal position for each agent, 0 is the robot
            p_dict[f'goal_{i}'] = goal
        p_dict["v_max_pref"] = self.v_max_pref  # max velocity for each agent
        p_dict["a_max_pref"] = self.a_max_pref  # max acceleration for each agent
        p_dict["time_coll_hor"] = self.time_coll_hor  # time horizon
        p_dict["agents_radius"] = self.agent_radius # 1 radius for each agent 

        super().__init__(self.nx, self.nu, ng, None, p_dict, name)

        # collecting function inputs
        self.cs_inputs = [self.x_sym, self.u_sym, self.p_sym]
        self.cs_names = ['x', 'u', 'p']

        # save parameters
        self.time_step     = self.params["time_step"]
        self.perturb_zeta  = self.params["perturb_zeta"]
        self.perturb_orca  = self.params["perturb_orca"]
        self.robot_radius  = self.params["robot_radius_orca"]
        self.is_orca_robot_pos_base_arm_mid = self.params["is_orca_robot_pos_base_arm_mid"]

        # taking forward kinematics for base and EE
        self.fk_base, self.theta_k_base = self.robot_mdl.kinSymMdls[self.robot_mdl.base_link_name](self.x_sym[:self.nqr]) # take position and rotation
        self.dfk_base = self.robot_mdl.diffKinSymMdls[self.robot_mdl.base_link_name](self.x_sym[:self.nxr])[0][:2]        
        self.fk_ee    = self.robot_mdl.kinSymMdls[self.robot_mdl.tool_link_name](self.x_sym[:self.nqr])[0][:2]
        self.fk_lift  = self.robot_mdl.kinSymMdls["link_lift"](self.x_sym[:self.nqr])[0][:2]

        self.Rk_base = cs.MX.zeros(2, 2)
        self.Rk_base[0, 0] =  cs.cos(self.theta_k_base)
        self.Rk_base[1, 0] =  cs.sin(self.theta_k_base)
        self.Rk_base[0, 1] = -cs.sin(self.theta_k_base)
        self.Rk_base[1, 1] =  cs.cos(self.theta_k_base)
        self.get_ORCA_pairwise = self.init_get_ORCA_pairwise_casadi_fns() # symbolic casadi function

        # utilities
        self.rng = np.random.default_rng(5)

        # debug lists of casadi functions
        self.cost_fcn        = []
        self.zeta_vel_penal_fcn  = []
        self.zeta_acc_penal_fcn  = []
        self.v_pref_fcn      = []
        self.line_norm_fcn   = []
        self.line_scalar_fcn = []
        self.line_pt_fcn     = [] 
        self.line_norm_jac_fcn  = []
        self.line_norm_hess_fcn = []
        self.line_scal_jac_fcn  = []
        self.line_scal_hess_fcn = []

        # Get ORCA constraints
        constraints = self.get_human_constraints()

        # Store constraint functions
        self.hums_orca_consts_list = constraints[0]
        self.hums_max_vel_consts   = constraints[1]
        self.hums_max_acc_consts   = constraints[2]
        self.hums_zeta_vel_consts  = constraints[3]
        self.hums_zeta_acc_consts  = constraints[4]
        self.hum_kkt_ineq_consts   = constraints[5]
        self.hum_kkt_eq_consts     = constraints[6]

        # save number of equality and inequality KKT constraints
        self.n_kkt_eq = 0
        for consts_func in self.hum_kkt_eq_consts:
            self.n_kkt_eq += consts_func(self.x_sym, self.u_sym, self.p_sym).size()[0]
        self.n_kkt_ineq = 0
        for consts_func in self.hum_kkt_ineq_consts:
            self.n_kkt_ineq += consts_func(self.x_sym, self.u_sym, self.p_sym).size()[0]

        # the constraints are only the KKT conditions
        g_eqn_list = []
        for consts_func in self.hum_kkt_ineq_consts:
            g_eqn_list.append(consts_func(self.x_sym, self.u_sym, self.p_sym))
        for consts_func in self.hum_kkt_eq_consts:
            g_eqn_list.append(consts_func(self.x_sym, self.u_sym, self.p_sym))

        self.g_eqn = cs.vertcat(*g_eqn_list)
        self.g_fcn = cs.Function("g_"+self.name, self.cs_inputs, [self.g_eqn], {"post_expand": True})

        self.slack_enabled = False
        assert self.g_eqn.size()[0] == ng, f"g_eqn size does not match {ng}"
        return
    

    #  ORCA constraints generation
    def get_human_constraints(self):
        """Generates the human constraints based on the configured human model
        :return: lists of human constraints
        """
        hums_orca_consts_list = []
        hums_max_vel_consts = []
        hums_max_acc_consts = []
        hums_zeta_vel_consts = []
        hums_zeta_acc_consts = []

        for humA_idx in range(1, self.n_ra): # humA_idx = 0 is the robot skipped
            # get all the pairwise orca constraints
            humA_orca_consts = []
            for humB_idx in range(self.n_ra):
                if humB_idx == humA_idx: # Agent does not need to avoid itself
                    continue

                # ORCA constraints between agents = (human + robot)
                const_func_name = f'orca_hum{humA_idx}_hum{humB_idx}_const' if humB_idx != 0 else f'orca_hum{humA_idx}_rob_const'
                const_eqn = self.get_symcon_ORCA_humA_humB(humA_idx, humB_idx)
                orca_fcn = cs.Function(const_func_name, self.cs_inputs, [const_eqn], self.cs_names, ['const'])
                humA_orca_consts.append(orca_fcn)

            # collect all ORCA constraints
            hums_orca_consts_list.append(humA_orca_consts)

            # max velocity constraints
            const_func_name = f'orca_hum{humA_idx}_vel_const'
            const_eqn = self.get_symcon_ORCA_humA_maxvel(humA_idx)
            max_vel_fcn = cs.Function(const_func_name, self.cs_inputs, [const_eqn], self.cs_names, ['const'])
            hums_max_vel_consts.append(max_vel_fcn)

            # max acceleration constraints
            const_func_name = f'orca_hum{humA_idx}_acc_const'
            const_eqn = self.get_symcon_ORCA_humA_maxacc(humA_idx)
            max_acc_fcn = cs.Function(const_func_name, self.cs_inputs, [const_eqn], self.cs_names, ['const'])
            hums_max_acc_consts.append(max_acc_fcn)

            # slack constraints for zeta_vel
            const_func_name = f'zeta_vel_const_hum{humA_idx}'
            const_eqn = self.get_symcon_ORCA_humA_zeta_vel(humA_idx)
            zeta_vel_const_fcn = cs.Function(const_func_name, self.cs_inputs, [const_eqn], self.cs_names, ['const'])
            hums_zeta_vel_consts.append(zeta_vel_const_fcn)
            
            # slack constraints for zeta_acc
            const_func_name = f'zeta_acc_const_hum{humA_idx}'
            const_eqn = self.get_symcon_ORCA_humA_zeta_acc(humA_idx)
            zeta_acc_const_fcn = cs.Function(const_func_name, self.cs_inputs, [const_eqn], self.cs_names, ['const'])
            hums_zeta_acc_consts.append(zeta_acc_const_fcn)

        # Generating ORCA KKT constraints
        hum_kkt_ineq_consts = []
        hum_kkt_eq_consts   = []
        for humA_idx in range(1, self.n_ra): # only for the agents, skipping the robot
            # get casadi functions for the KKT constraints
            ineq_con_eqn, eq_con_eqn = self.get_symcon_ORCA_humA_kkt_const(
                humA_idx, 
                hums_orca_consts_list[humA_idx-1],
                hums_max_vel_consts[humA_idx-1],
                hums_max_acc_consts[humA_idx-1],
                hums_zeta_vel_consts[humA_idx-1],
                hums_zeta_acc_consts[humA_idx-1]
            )

            # KKT inequality constraints
            ineq_const_func_name = f'orca_kkt_hum{humA_idx}_ineq_con_func'
            ineq_const_func = cs.Function(ineq_const_func_name, self.cs_inputs, [ineq_con_eqn], self.cs_names, ['const'])
            hum_kkt_ineq_consts.append(ineq_const_func)

            # KKT equality constraints
            eq_const_func_name = f'orca_kkt_hum{humA_idx}_eq_con_func'
            eq_const_func = cs.Function(eq_const_func_name, self.cs_inputs, [eq_con_eqn], self.cs_names, ['const'])
            hum_kkt_eq_consts.append(eq_const_func)

        return hums_orca_consts_list, hums_max_vel_consts, hums_max_acc_consts, hums_zeta_vel_consts, hums_zeta_acc_consts, hum_kkt_ineq_consts, hum_kkt_eq_consts


    # get variables
    def get_vars_humA(self, humA_idx, u=None):
        """Get the symbolic variables for a given human agent. NOTE not considering the robot
            variable for human A: u = (vx, vy, zeta_vel, lambda_1, lambda_2, ..., lambda_n)
        :param humA_idx: index for human agent. If 0 it is the robot.
        """
        if u is None:
            u = self.u_sym
        vars_humA = u[self.nur+(humA_idx-1)*self.nua : self.nur+humA_idx*self.nua]
        U_humA = vars_humA[:2]   # vx, vy
        zeta_vel_humA = vars_humA[2] # zeta_vel
        zeta_acc_humA = vars_humA[3] # zeta_acc
        Lam_humA = vars_humA[4:] # lambda_1, lambda_2, ..., lambda_n
        return vars_humA, U_humA, zeta_vel_humA, zeta_acc_humA, Lam_humA

    def get_state_humA(self, humA_idx, x=None):
        """Get the symbolic state for a given human agent. NOTE: only for human agents.
            state for human A: x = (x, y, x_dot, y_dot)
        :param humA_idx: index for human agent. If 0 it is the robot.
        """
        if x is None:
            x = self.x_sym
        return x[self.nxr+(humA_idx-1)*self.nxa : self.nxr+humA_idx*self.nxa]
    
    def get_goal_agent(self, idx):
        """Get the symbolic goal position for a given agent."""
        return self.p_dict[f'goal_{idx}']
    


    # v_pref computation
    def get_v_pref_fromstate_csfunc(self, X_humA, goal):
        """Obtain the preferred velocity for human ORCA agent given the state X_humA, and the value of the agent's goal position."""
        v_pref = goal - X_humA[:2]
        v_pref_mag = cs.norm_2(v_pref) + 1e-3

        epsilon = 1e-3
        v_max = self.p_dict["v_max_pref"]
        v_pref_normed = v_pref / v_pref_mag * (v_max - epsilon)

        case1 = cs.Function('case1', self.cs_inputs, [v_pref_normed], {"post_expand": True})
        case2 = cs.Function('case2', self.cs_inputs, [v_pref],        {"post_expand": True})
        v_pref_ret = cs.if_else(
            v_pref_mag >= v_max,
            case1(self.x_sym, self.u_sym, self.p_sym),
            case2(self.x_sym, self.u_sym, self.p_sym),
            True
        )
        return cs.Function('get_v_pref_fromstate', self.cs_inputs, [v_pref_ret], {"post_expand": True})


    def get_v_pref_fromstate(self, humA_idx, goal):
        """Obtain the preferred velocity for human ORCA agent.

        :param humA_idx: index for human agent
        :return: symbolic equation for the preferred velocity
        """
        if humA_idx == 0:
            if self.is_orca_robot_pos_base_arm_mid: 
                # robot position centered as midpoint between base and end-effector
                robot_pos = (self.fk_lift + self.fk_ee) / 2
            else:
                # robot position is centered a little before the LiDAR
                robot_pos = self.fk_base + self.Rk_base @ cs.MX([-0.16, 0.0]) # robot position
            X_humA = cs.vertcat(robot_pos, self.dfk_base) # robot
        else:
            X_humA = self.get_state_humA(humA_idx)
        return self.get_v_pref_fromstate_csfunc(X_humA, goal)
    


    # ORCA symbolic functions
    def get_symcon_ORCA_humA_kkt_const(self, humA_idx, hums_orca_consts_humA, hums_max_vel_const_humA, hums_max_acc_const_humA, hums_zeta_vel_const_humA, hums_zeta_acc_const_humA):
        """Get the symbolic equation for the ORCA KKT constraints for a given human agent.

        humA_idx: index for human agent. If 0 it is the robot.
        """
        # get the symbolic variables for human A
        vars_humA, U_humA, zeta_vel_humA, zeta_acc_humA, Lam_humA = self.get_vars_humA(humA_idx)

        # build cost function of the ORCA agent
        goal_pos       = self.get_goal_agent(humA_idx)
        v_pref         = self.get_v_pref_fromstate(humA_idx, goal=goal_pos)
        cost_eqn       = (U_humA - v_pref(self.x_sym, self.u_sym, self.p_sym)).T @ (U_humA - v_pref(self.x_sym, self.u_sym, self.p_sym))
        zeta_vel_penal_eqn = 100 * zeta_vel_humA**2
        zeta_acc_penal_eqn =  50 * zeta_acc_humA**2
        # casadi function
        cost_fcn       = cs.Function('loss_ORCA_humA', self.cs_inputs, [cost_eqn], self.cs_names, ['cost'], {"post_expand": True})
        zeta_vel_penal_fcn = cs.Function('loss_ORCA_humA_zeta_vel_penal', self.cs_inputs, [zeta_vel_penal_eqn], self.cs_names, ["zeta_vel_cost"], {"post_expand": True})
        zeta_acc_penal_fcn = cs.Function('loss_ORCA_humA_zeta_acc_penal', self.cs_inputs, [zeta_acc_penal_eqn], self.cs_names, ["zeta_acc_cost"], {"post_expand": True})
        # save the casadi functions for debugging
        self.cost_fcn.append(cost_fcn)
        self.zeta_vel_penal_fcn.append(zeta_vel_penal_fcn)
        self.zeta_acc_penal_fcn.append(zeta_acc_penal_fcn)
        self.v_pref_fcn.append(cs.Function('v_pref_ORCA_humA', self.cs_inputs, [v_pref(self.x_sym, self.u_sym, self.p_sym)], self.cs_names, ["v_pref"], {"post_expand": True}))

        # create the ORCA constraints
        const_g = cs.vertcat(
            *tuple(
                [const(self.x_sym, self.u_sym, self.p_sym) for const in hums_orca_consts_humA] # ORCA constraints (human + static)
                + [hums_max_vel_const_humA(self.x_sym, self.u_sym, self.p_sym)] # max velocity constraints
                + [hums_max_acc_const_humA(self.x_sym, self.u_sym, self.p_sym)] # max acceleration constraints
                + [hums_zeta_vel_const_humA(self.x_sym, self.u_sym, self.p_sym)] # slack variable constraints
                + [hums_zeta_acc_const_humA(self.x_sym, self.u_sym, self.p_sym)] # slack variable constraints
            )
        )

        # build the lagrangian
        total_cost = cost_fcn(self.x_sym, self.u_sym, self.p_sym) + zeta_vel_penal_fcn(self.x_sym, self.u_sym, self.p_sym) + zeta_acc_penal_fcn(self.x_sym, self.u_sym, self.p_sym)
        Lagr = total_cost + Lam_humA.T @ const_g
        grad_Lagr_full = cs.gradient(Lagr, self.u_sym)
        grad_Lagr = grad_Lagr_full[self.nur+(humA_idx-1)*self.nua:self.nur+(humA_idx-1)*self.nua+3] # extract (vx, vy, zeta_vel)

        ineq_con_eqn = cs.vertcat(const_g, -Lam_humA, -Lam_humA * const_g - 5e-3) # <=0
        eq_con_eqn = cs.vertcat(grad_Lagr) # == 0
        return ineq_con_eqn, eq_con_eqn
    

    def get_ORCA_pairwise_humrob(self, humA_idx):
        """Returns the norm vector and rho-value of pair-wise ORCA_{humA|humB} set

        :param X: state of the environment at current timestep
        :param humA_idx: _description_
        """
        X_humA = self.get_state_humA(humA_idx)

        if self.is_orca_robot_pos_base_arm_mid: 
            # robot position centered as midpoint between base and end-effector
            robot_pos = (self.fk_lift + self.fk_ee) / 2
            robot_radius = (cs.sum1(self.x_sym[6:10]) + 0.29) / 4
            assert self.x_sym.shape[0] == 29+self.agents.nx, "hardcoded horizontal arm state taken"
        else:
            # robot position is centered a little before the LiDAR
            robot_pos = self.fk_base + self.Rk_base @ cs.MX([-0.16, 0.0]) # robot position
            robot_radius = self.robot_radius # robot radius
        X_humB = cs.vertcat(robot_pos, self.dfk_base) # robot

        radA = self.agent_radius
        radB = robot_radius
        return self.get_ORCA_pairwise(X_humA, X_humB, radA, radB, self.time_coll_hor)
    

    def get_ORCA_pairwise_humhum(self, humA_idx, humB_idx):
        """Returns the norm vector and rho-value of pair-wise ORCA_{humA|humB} set

        :param X: state of the environment at current timestep
        :param humA_idx: _description_
        :param humB_idx: _description_
        """
        X_humA = self.get_state_humA(humA_idx)
        X_humB = self.get_state_humA(humB_idx)

        rad = self.agent_radius
        return self.get_ORCA_pairwise(X_humA, X_humB, rad, rad, self.time_coll_hor)
    

    def get_symcon_ORCA_humA_humB(self, humA_idx, humB_idx):
        # Get the symbolic variables for human A
        vars_humA, U_humA, zeta_vel_humA, zeta_acc_humA, Lam_humA = self.get_vars_humA(humA_idx)
        if humB_idx == 0: # dealing with the robot
            _, line_pt, line_norm_checked, line_scalar_checked = self.get_ORCA_pairwise_humrob(humA_idx=humA_idx)
        else:
            _, line_pt, line_norm_checked, line_scalar_checked = self.get_ORCA_pairwise_humhum(humA_idx=humA_idx, humB_idx=humB_idx)
        # save the casadi functions for debugging
        self.line_norm_fcn.append(cs.Function("line_norm_checked", self.cs_inputs, [line_norm_checked], self.cs_names, ["line_norm_checked"], {"post_expand": True}))
        self.line_scalar_fcn.append(cs.Function("line_scalar_checked", self.cs_inputs, [line_scalar_checked], self.cs_names, ["line_scalar_checked"], {"post_expand": True}))
        self.line_pt_fcn.append(cs.Function("line_pt", self.cs_inputs, [line_pt], self.cs_names, ["line_pt"], {"post_expand": True}))

        self.line_norm_jac_fcn.append(cs.Function("line_norm_jac", self.cs_inputs, [cs.jacobian(line_norm_checked, self.x_sym)], self.cs_names, ["line_norm_jac"], {"post_expand": True}))
        self.line_norm_hess_fcn.append(cs.Function("line_norm_hess", self.cs_inputs, [cs.jacobian(cs.jacobian(line_norm_checked, self.x_sym).T, self.x_sym)], self.cs_names, ["line_norm_hess"], {"post_expand": True}))
        self.line_scal_jac_fcn.append(cs.Function("line_scal_jac", self.cs_inputs, [cs.jacobian(line_scalar_checked, self.x_sym)], self.cs_names, ["line_scal_jac"], {"post_expand": True}))
        self.line_scal_hess_fcn.append(cs.Function("line_scal_hess", self.cs_inputs, [cs.jacobian(cs.jacobian(line_scalar_checked, self.x_sym).T, self.x_sym)], self.cs_names, ["line_scal_hess"], {"post_expand": True}))
        # perturb zeta_vel_humA
        rand_adjustment = 1 + self.rng.uniform(-5e-4, 5e-4) if self.perturb_zeta else 1
        const_eqn = - line_norm_checked.T @ (U_humA) + line_scalar_checked - rand_adjustment*zeta_vel_humA # <= 0
        return const_eqn


    def get_symcon_ORCA_humA_maxvel(self, humA_idx):
        # Get the symbolic variables for human A
        vars_humA, U_humA, zeta_vel_humA, zeta_acc_humA, Lam_humA = self.get_vars_humA(humA_idx)
        X_humA = self.get_state_humA(humA_idx)
        vel_max_sq = cs.fmax(1e-2**2, cs.fmin((cs.sqrt(X_humA[2]**2+X_humA[3]**2) + self.time_step*1)**2, self.v_max_pref**2))
        const_eqn = U_humA[0]**2 + U_humA[1]**2 - vel_max_sq # <= 0
        return const_eqn
    

    def get_symcon_ORCA_humA_maxacc(self, humA_idx):
        # Get the symbolic variables for human A
        vars_humA, U_humA, zeta_vel_humA, zeta_acc_humA, Lam_humA = self.get_vars_humA(humA_idx)
        X_humA = self.get_state_humA(humA_idx)
        delta_v = X_humA[2:] - U_humA # take humA acceleration
        const_eqn = delta_v.T @ delta_v - (self.time_step * self.a_max_pref) ** 2 - zeta_acc_humA
        return const_eqn
    
    
    def get_symcon_ORCA_humA_zeta_vel(self, humA_idx):
        # Get the symbolic variables for human A
        vars_humA, U_humA, zeta_vel_humA, zeta_acc_humA, Lam_humA = self.get_vars_humA(humA_idx)
        # perturb zeta_vel_humA
        vx_coeff = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(1e-5, 9e-4)
        vy_coeff = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(1e-5, 9e-4)
        const_eqn = vx_coeff*U_humA[0] + vy_coeff*U_humA[1] - zeta_vel_humA if self.perturb_zeta else -zeta_vel_humA
        return const_eqn
    

    def get_symcon_ORCA_humA_zeta_acc(self, humA_idx):
        # Get the symbolic variables for human A
        vars_humA, U_humA, zeta_vel_humA, zeta_acc_humA, Lam_humA = self.get_vars_humA(humA_idx)
        const_eqn = - zeta_acc_humA
        return const_eqn


    # Iitialize RVO function
    def init_get_ORCA_pairwise_casadi_fns(self):
        X_humA = cs.SX.sym('X_humA', self.nxa)
        X_humB = cs.SX.sym('X_humB', self.nxa)
        radA   = cs.SX.sym('radA', 1)
        radB   = cs.SX.sym('radB', 1)
        time_coll_hor = cs.SX.sym('time_coll_hor', 1)
        fn_inputs = (X_humA, X_humB, radA, radB, time_coll_hor)

        rel_pos = X_humB[0:2] - X_humA[0:2]
        rel_vel = X_humA[2:4] - X_humB[2:4]
        dist_sq = cs.dot(rel_pos, rel_pos)
        comb_rad = radA + radB
        comb_rad_sq = comb_rad ** 2

        cond_nocoll = dist_sq > comb_rad_sq

        def get_w_vec(inv_time):
            return rel_vel - inv_time * rel_pos
        
        def get_nocoll():
            inv_time_horiz = 1.0 / time_coll_hor
            w = get_w_vec(inv_time_horiz)
            w_len_sq = cs.dot(w, w)
            dotprod_1 = cs.dot(w, rel_pos)
            cond_projcutoff = (dotprod_1 < 0.0) * (dotprod_1**2 > comb_rad_sq * w_len_sq)

            def get_proj_cutoffcirc():
                w_len = cs.sqrt(w_len_sq)
                unit_w = safe_divide(w, w_len)
                line_dir = cs.vertcat(unit_w[1], -unit_w[0])
                u = (comb_rad * inv_time_horiz - w_len) * unit_w
                return cs.vertcat(line_dir, u)
            
            def get_proj_leg():
                leg = cs.sqrt(cs.fabs(dist_sq - comb_rad_sq) + numstab_epsilon)

                def proj_left():
                    return safe_divide(
                        cs.vertcat(rel_pos[0] * leg - rel_pos[1] * comb_rad,
                        rel_pos[0] * comb_rad + rel_pos[1] * leg), 
                        dist_sq
                    )
                
                def proj_right():
                    return safe_divide(
                        -1 * cs.vertcat(
                            rel_pos[0] * leg + rel_pos[1] * comb_rad,
                            -rel_pos[0] * comb_rad + rel_pos[1] * leg
                        ), dist_sq
                    )

                cond_leftleg  = det(rel_pos, w) > 0.0
                proj_left_cs  = cs.Function('proj_left', [*fn_inputs], [proj_left()])
                proj_right_cs = cs.Function('proj_right', [*fn_inputs], [proj_right()])

                line_dir = cs.if_else(
                    cond_leftleg,
                    proj_left_cs(*fn_inputs),
                    proj_right_cs(*fn_inputs),
                    True
                )

                dotprod_2 = cs.dot(rel_vel, line_dir)
                u = dotprod_2 * line_dir - rel_vel
                return cs.vertcat(line_dir, u)

            get_proj_cutoffcirc_cs = cs.Function('get_proj_cutoffcirc', [*fn_inputs], [get_proj_cutoffcirc()])
            get_proj_leg_cs = cs.Function('get_proj_leg', [*fn_inputs], [get_proj_leg()])

            ans = cs.if_else(
                cond_projcutoff,
                get_proj_cutoffcirc_cs(*fn_inputs),
                get_proj_leg_cs(*fn_inputs),
                True
            )
            return ans

        def get_curcoll():
            inv_ts = 1.0 / self.time_step
            rel_pos_dist = cs.sqrt(rel_pos.T @ rel_pos)

            unit_rel_pos = safe_divide(rel_pos, rel_pos_dist)
            protrusion = comb_rad - rel_pos_dist
            line_norm = - unit_rel_pos
            line_dir = cs.vertcat(line_norm[1], -line_norm[0])

            cutoff_line_pt = inv_ts * protrusion ** 2 * line_norm
            proj_pt = cutoff_line_pt + cs.dot((rel_vel - cutoff_line_pt), line_dir) * line_dir
            u = proj_pt - rel_vel
            return cs.vertcat(line_dir, u)

        get_nocoll_cs = cs.Function('get_nocoll', [*fn_inputs], [get_nocoll()])
        get_curcoll_cs = cs.Function('get_curcoll', [*fn_inputs], [get_curcoll()])

        ans = cs.if_else(
            cond_nocoll,
            get_nocoll_cs(*fn_inputs),
            get_curcoll_cs(*fn_inputs),
            True
        )

        line_dir = ans[0:2]
        u = ans[2:]
        line_pt = X_humA[2:4] + 0.5 * u
        line_norm = cs.vertcat(-line_dir[1], line_dir[0])
        line_norm_checked = line_norm

        # Invalidate lines that do not matter:
        v_max = 20.0 # some upper bound on the human speeds
        dotprod_check = line_dir.T @ line_pt
        discriminant = dotprod_check ** 2 + v_max ** 2 - cs.dot(line_pt, line_pt)
        # If the ORCA constraint is beyond the upper bound maximum velocity, then we put its constraint line just outside the max_vel circle
        dummy_line_pt = -1.15*v_max*line_norm
        line_scalar_checked = cs.if_else(discriminant < 0.0, line_norm.T @ dummy_line_pt, line_norm.T @ line_pt, True)

        pairwise_orca_fn = cs.Function('get_ORCA_pairwise', [X_humA, X_humB, radA, radB, time_coll_hor], [line_norm, line_pt, line_norm_checked, line_scalar_checked])
        return pairwise_orca_fn