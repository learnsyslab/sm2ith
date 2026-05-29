import os
import pinocchio as pin
import pinocchio.casadi as cpin

import numpy as np
import casadi as cs
from scipy.linalg import expm
from spatialmath.base import r2q, rotz

from sm2ith_utils import parsing

class CasadiModelInterface:
    def __init__(self, config):
        self.robot = MobileManipulator3D(config)
        self.agents = Agents(config)
        self.model_type = config["robot"]["model_type"]
        robot_model = self.robot.ssSymMdl["fmdl"] if self.model_type == "continuous" else self.robot.ssSymMdl["fmdlk"]
        if self.agents.sicnav_enabled:
            self.x = cs.vertcat(self.robot.x_sym, self.agents.states)
            self.u = cs.vertcat(self.robot.u_sym, self.agents.inputs)
            if self.model_type == "continuous":
                self.dyn = cs.Function(
                    "dyn", [self.x, self.u], [cs.vertcat(
                        robot_model(self.robot.x_sym, self.robot.u_sym),
                        self.agents.fmdls(self.agents.states, self.agents.inputs)
                    )], ["x", "u"], ["xdot"], {"post_expand": True}
                )
            else:
                self.dyn = cs.Function(
                    "dyn", [self.x, self.u], [cs.vertcat(
                        robot_model(self.robot.x_sym, self.robot.u_sym),
                        self.agents.fmdlsk(self.agents.states, self.agents.inputs)
                    )], ["x", "u"], ["xk1"], {"post_expand": True}
                )
        else:
            self.dyn = robot_model


class MobileManipulator3D:

    def __init__(self, config):
        """ Casadi symbolic model of Mobile Manipulator

        """
        xacro_path = os.path.join(config["project_folder_path"], config["robot"]["urdf"]["package"], config["robot"]["urdf"]["ctrl_path"])
        urdf_path = parsing.urdf_from_xacro(xacro_path)

        # casadi integration with pinocchio
        self.model  = pin.buildModelsFromUrdf(urdf_path)[0]
        self.cmodel = cpin.Model(self.model)
        self.cdata  = self.cmodel.createData()

        self.numjoint = self.model.nq
        self.DoF = self.numjoint + 3
        self.dt = config["robot"]["time_discretization_dt"]
        self.base_type = config["robot"]["base_type"]
        if self.base_type == "nonholonomic":
            ub_q         = parsing.parse_array(config["robot"]["limits"]["state"]["q"]["upper"])
            lb_q         = parsing.parse_array(config["robot"]["limits"]["state"]["q"]["lower"])
            ub_v         = parsing.parse_array(config["robot"]["limits"]["state"]["v"]["upper"])
            lb_v         = parsing.parse_array(config["robot"]["limits"]["state"]["v"]["lower"])
            self.ub_x    = np.hstack((ub_q, ub_v))
            self.lb_x    = np.hstack((lb_q, lb_v))
            self.ub_u    = parsing.parse_array(config["robot"]["limits"]["input"]["upper"])
            self.lb_u    = parsing.parse_array(config["robot"]["limits"]["input"]["lower"])
            self.ub_udot = parsing.parse_array(config["robot"]["limits"]["input_rate"]["upper"])
            self.lb_udot = parsing.parse_array(config["robot"]["limits"]["input_rate"]["lower"])
        else:
            raise ValueError("base_type should be 'nonholonomic'")

        self.link_names = config["robot"]["link_names"]
        self.tool_link_name = config["robot"]["tool_link_name"]
        self.base_link_name = config["robot"]["base_link_name"]
        self.collision_link_names = config["robot"]["collision_link_names"]

        self.qb_sym = cs.SX.sym('qb', 3)
        self.qa_sym = cs.SX.sym('qa', self.numjoint)
        self.q_sym = cs.vertcat(self.qb_sym, self.qa_sym)
        self.nq = 3 + self.numjoint
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.qa_sym)

        self.use_collision = config["robot"]["use_collision"]

        # create self.ssSymMdl robot's state space symbolic model
        self._setupSSSymMdlDI()
        # create self.kinSymMdls dict:{robot links name: cs function of its forward kinematics function}
        self._setupRobotKinSymMdl()
        # create self.jacSymMdls dict:{robot links name: cs functions of its jacobian}
        self._setupJacobianSymMdl()
        # create self.manipulability_fcn
        self._setupManipulabilitySymMdl()
        return

    def _setupSSSymMdlDI(self):
        """ Create State-space symbolic model for MM

        """
        self.va_sym = cs.SX.sym('va', self.numjoint)
        if self.base_type == "nonholonomic":
            self.vb_sym = cs.SX.sym('vb', 2) # Assuming nonholonomic vehicle, velocity in world frame
        elif self.base_type == "omnidirectional":
            self.vb_sym = cs.SX.sym('vb', 3) # Assuming holonomic vehicle, velocity in world frame
        else:
            raise ValueError("base_type should be either 'nonholonomic' or 'omnidirectional'")
        self.v_sym = cs.vertcat(self.vb_sym, self.va_sym)
        self.nv = 2 + self.numjoint

        self.x_sym = cs.vertcat(self.q_sym, self.v_sym)
        self.u_sym = cs.SX.sym('u', self.v_sym.size()[0])

        nx = self.x_sym.size()[0]
        nu = self.u_sym.size()[0]
        self.ssSymMdl = {
            "x": self.x_sym,
            "u": self.u_sym,
            "mdl_type": ["linear", "time_invariant"],
            "nx": nx,
            "nu": nu,
            "ub_x": list(self.ub_x),
            "lb_x": list(self.lb_x),
            "ub_u": list(self.ub_u),
            "lb_u": list(self.lb_u),
            "ub_udot": list(self.ub_udot),
            "lb_udot": list(self.lb_udot)
        }

        # null space matrix
        self.G = self.casadiNullSpaceMatrix(nx, nu)

        nq = nx-nu
        if self.base_type == "nonholonomic":
            self.xdot = self._nonLinearDynamics(self.x_sym, self.u_sym)
            self.xk1  = self._casadi_rk4(self.x_sym, self.u_sym, self.dt)
        elif self.base_type == "omnidirectional":
            self.xdot = self._lineraDynamics(self.x_sym, self.u_sym)
            self.xk1  = self._linearExplicit(self.x_sym, self.u_sym, self.dt)
        else:
            raise ValueError("base_type should be either 'nonholonomic' or 'omnidirectional'")

        self.ssSymMdl["xdot"] = self.xdot
        self.ssSymMdl["xk1"]  = self.xk1
        self.ssSymMdl["fmdl"] = cs.Function("fmdl", [self.x_sym, self.u_sym], [self.xdot], ["x", "u"], ["xdot"]).expand()
        self.ssSymMdl["fmdlk"] = cs.Function("fmldk", [self.x_sym, self.u_sym], [self.xk1], ["x", "u"], ["xdot"]).expand()

    def _nonLinearDynamics(self, x, u):
        """
        Nonlinear dynamics of the robot.
        :param x: state (symbolic)
        :param u: control input (symbolic)
        :return: xdot (symbolic)
        """
        nx = x.size1()
        nu = u.size1()
        nq = nx - nu
        # Construct system matrix A
        A = cs.SX.zeros(nx, nx)
        A[:nq, nq:] = self.G
        # Input matrix B (this can be made a class constant if reused)
        B = cs.SX.zeros(nx, nu)
        B[nq:, :] = cs.SX.eye(nu)
        return A @ x + B @ u

    def _lineraDynamics(self, x, u):
        """
        Linear dynamics of the robot.
        :param x: state (symbolic)
        :param u: control input (symbolic)
        :return: xdot (symbolic)
        """
        nx = x.size1()
        nu = u.size1()
        nq = nx - nu
        A = cs.DM.zeros((nx, nx))
        B = cs.DM.zeros((nx, nu))
        A[:nq, nq:] = cs.DM.eye(nq)
        B[nq:, :]   = cs.DM.eye(nu)
        return A @ x + B @ u

    def _casadi_rk4(self, x, u, dt):
        k1 = self._nonLinearDynamics(x, u)
        k2 = self._nonLinearDynamics(x + dt / 2 * k1, u)
        k3 = self._nonLinearDynamics(x + dt / 2 * k2, u)
        k4 = self._nonLinearDynamics(x + dt * k3, u)
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _linearExplicit(self, x, u, dt):
        """ Discretize the state-space model using forward Euler method """
        nx = x.size1()
        nu = u.size1()
        nq = nx - nu
        A = cs.DM.zeros((nx, nx))
        B = cs.DM.zeros((nx, nu))
        A[:nq, nq:] = cs.DM.eye(nq)
        B[nq:, :]   = cs.DM.eye(nu)
        M = np.zeros((nx + nu, nx + nu))
        M[:nx, :nx] = A
        M[:nx, nx:] = B
        Md = expm(M * dt) # matrix exponential
        Ad = Md[:nx, :nx]
        Bd = Md[:nx, nx:]
        return Ad @ x + Bd @ u

    @staticmethod
    def ssIntegrate(dt, x0, u_bar, ssSymMdl, model_type):
        """
        :param dt: discretization time step
        :param x0: initial state
        :param u_bar: control inputs numpy.ndarray [N, nu]
        :param ssSymMdl: state-space symbolic model
        :return: x_bar
        """
        N = u_bar.shape[0]
        fk = ssSymMdl # model
        if model_type == "discrete":
            f_pred = fk.mapaccum(N)
            x_bar = f_pred(x0, u_bar.T)
            x_bar = np.hstack((np.expand_dims(x0, -1), x_bar)).T
        elif model_type == "continuous":
            x_bar = np.zeros([N+1, len(x0)])
            x_bar[0,:] = x0
            for i in range(N):
                x_bar[i+1,:] = (x_bar[i, :] + np.array(fk(x_bar[i, :].T, u_bar[i, :].T)).flatten() * dt)
        else:
            raise ValueError("model_type should be either discrete or continuous")
        return x_bar


    def casadiNullSpaceMatrix(self, nx, nu):
        if self.base_type == "nonholonomic":
            nq = nx-nu
            theta = self.x_sym[2]
            G = cs.SX.zeros(nq, nq-1)
            G[0,0] = cs.cos(theta)
            G[1,0] = cs.sin(theta)
            G[2,1] = 1.0
            if nq > 3: G[3:,2:] = cs.SX.eye(nq-3)
        elif self.base_type == "omnidirectional":
            G = cs.SX.eye(nu)
        else:
            raise ValueError("base_type should be either 'nonholonomic' or 'omnidirectional'")
        return G

    def _setupRobotKinSymMdl(self):
        """ Create kinematic symbolic model for MM links keyed by link name

        """
        self.kinSymMdls = {}
        self.diffKinSymMdls = {}
        for name in self.link_names:
            self.kinSymMdls[name] = self._getFk(name)
            self.diffKinSymMdls[name] = self._getJk(name)

    def _setupCollisionLinkKinSymMdl(self):
        """ Create kinematic symbolic model for collision links

        :return:
        """
        self.collisionLinkKinSymMdls = {}

        for collision_group, link_list in self.collision_link_names.items():
            for name in link_list:
                self.collisionLinkKinSymMdls[name] = self._getFk(name)

    def _setupJacobianSymMdl(self):
        """ Create jacobian symbolic model for MM links keyed by link name
            Jacobian in the reference frame of the world frame
        """
        self.jacSymMdls = {}
        for name in self.link_names:
            fk_fcn = self.kinSymMdls[name]
            fk_pos_eqn, _ = fk_fcn(self.q_sym)
            Jk_eqn = cs.jacobian(fk_pos_eqn, self.q_sym)
            self.jacSymMdls[name] = cs.Function(name + "_jac_fcn", [self.q_sym], [Jk_eqn], ["q"], ["J(q)"])

    def _setupManipulabilitySymMdl(self):
        Jee_fcn = self.jacSymMdls[self.tool_link_name]
        qsym = cs.SX.sym("qsx", self.DoF)
        Jee_eqn = Jee_fcn(qsym)
        man_eqn = cs.det(Jee_eqn @ Jee_eqn.T) ** 0.5

        self.manipulability_fcn = cs.Function("manipulability_fcn", [qsym], [man_eqn])
        arm_man_eqn = cs.det(Jee_eqn[:, 3:] @ Jee_eqn[:, 3:].T) ** 0.5
        self.arm_manipulability_fcn = cs.Function("arm_manipulability_fcn", [qsym], [arm_man_eqn])

    def _getFk(self, link_name, base_frame=False):
        """ 
            Create symbolic function for a link named link_name
            The symbolic function returns the position of its parent joint in and rotation w.r.t the world frame.
            Note this is different from link_state provided by Pybullet which provides CoM position.
        """
        if link_name == self.base_link_name:
            return cs.Function(link_name + "_fcn", [self.q_sym], [self.qb_sym[:2], self.qb_sym[2]], ["q"], ["pos2", "heading"])

        Hwb = cs.SX.eye(4) # related to movement of base
        if not base_frame:
            Hwb[0, 0] = np.cos(self.qb_sym[2])
            Hwb[1, 0] = np.sin(self.qb_sym[2])
            Hwb[0, 1] = -np.sin(self.qb_sym[2])
            Hwb[1, 1] = np.cos(self.qb_sym[2])
            Hwb[:2, 3] = self.qb_sym[:2]

        omf_i = self.cdata.oMf[self.cmodel.getFrameId(link_name)]
        link_pos = omf_i.translation
        link_rot = omf_i.rotation
        Hbl = cs.SX.eye(4) # T from base to link
        Hbl[:3, :3] = link_rot
        Hbl[:3, 3] = link_pos
        Hwl = Hwb @ Hbl # overall transformation

        return cs.Function(link_name + "_fcn", [self.q_sym], [Hwl[:3, 3], Hwl[:3, :3]], ["q"], ["pos", "rot"]).expand()

    def _getJk(self, link_name):
        if link_name == self.base_link_name:
            dx = self.v_sym[0]*cs.cos(self.q_sym[2])
            dy = self.v_sym[0]*cs.sin(self.q_sym[2])
            return cs.Function(link_name + "_diff_fcn", [self.x_sym], [np.array([dx, dy]), self.vb_sym[1]], ["x"], ["vx_vy", "omega"]).expand()

        J_k = cpin.computeFrameJacobian(self.cmodel, self.cdata, self.qa_sym, self.cmodel.getFrameId(link_name), cpin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        J_base = np.zeros([6,3]) # Jacobian for base variables
        J_base[0,0] = 1 # df/dx
        J_base[1,1] = 1 # df/dy
        J_base[5,2] = 1 # df/dtheta
        J_k_full = cs.horzcat(cs.SX(J_base), J_k)
        twist_k = J_k_full @ self.G @ self.x_sym[self.nq:]
        return cs.Function(link_name + "_diff_fcn", [self.x_sym], [twist_k[:3], twist_k[3:]], ["x"], ["lin", "ang"]).expand()

    def getEE(self, q, base_frame=False):
        fee = self.kinSymMdls[self.tool_link_name]
        P, rot = fee(q)
        quat = r2q(np.array(rot), order="xyzs")
        if base_frame:
            P[:2] -= q[:2]
            Rwb = rotz(q[2])
            P = Rwb.T @ P
        return P.toarray().flatten(), quat

class AgentModel:
    def __init__(self, config, nx=4, nu=2):
        ''' Symbolic model of a 2D agent
        :param nx: number of state variables (position, velocity_{k-1})
        :param nu: number of control inputs (velocity_{k})
        :param n_agents: number of agents for ORCA model
        '''
        # state
        self.x_sym = cs.SX.sym('x', nx)
        self.u_sym = cs.SX.sym('u', nu)
        self.dt = config["robot"]["time_discretization_dt"]
        self.xdot = cs.SX.zeros(nx)
        self.x_k1 = cs.SX.zeros(nx)
        self.agent_model = config["sicnav"]["agent_model"]
        if self.agent_model == "cvmm":
            self.xdot[:2] = self.x_sym[2:]
            self.x_k1 = self._linearExplicitCvmm(self.x_sym, self.dt)
        elif self.agent_model == "react":
            self.x_k1 = self._linearExplicitCvmm(self.x_sym, 0.0)
        elif self.agent_model == "orca":
            if nu == 2:
                raise ValueError("ORCA model requires nu to include also the slack variables and lagrangian multipliers")
            self.u_sym = cs.SX.sym('u', nu) # nu + 1 for slack variable
            self.x_k1[:2] = self.x_sym[:2] + self.u_sym[:2] * self.dt
            self.x_k1[2:] = self.u_sym[:2]
        else:
            raise ValueError("Unknown agent model")
        fmdl  = cs.Function("ss_fcn",  [self.x_sym, self.u_sym], [self.xdot], ["x", "u"], ["xdot"], {"post_expand": True}) if self.agent_model == "cvmm" or self.agent_model == "react" else None
        fmdlk = cs.Function("ss_fcnk", [self.x_sym, self.u_sym], [self.x_k1], ["x", "u"], ["x_k1"], {"post_expand": True})
        # system model
        self.ssSymMdl = {
            "x": self.x_sym,
            "u": self.u_sym,
            "nx": nx,
            "nu": nu,
            "xdot": self.xdot,
            "fmdl" : fmdl,
            "fmdlk": fmdlk
        }
        return

    def _linearExplicitCvmm(self, x, dt):
        nx = x.size1()
        A = cs.DM.zeros((nx, nx))
        A[:2, 2:] = cs.DM.eye(2)
        Ad = expm(A * dt) # matrix exponential
        return Ad @ x

class Agents:
    def __init__(self, config):
        # take parameters from config
        self.n_agents       = config["sicnav"]["n_agents"]
        self.agent_model    = config["sicnav"]["agent_model"]
        self.sicnav_enabled = config["sicnav"]["enabled"]
        # list of agents
        if self.agent_model == "cvmm" or self.agent_model == "react":
            self.list = [AgentModel(config) for i in range(self.n_agents)]
        elif self.agent_model == "orca":
            n_lambda = 4 + self.n_agents  # lagrangian multipliers for: max_vel + max_acc + slack_vel + slack_acc + ORCA constraints
            nu_orca = 2 + 2 + n_lambda  # u = (vx, vy, zeta_vel, zeta_acc, lambda_1, lambda_2, ..., lambda_n)
            self.list = [AgentModel(config, nu=nu_orca) for i in range(self.n_agents)]
            self.orca_params_dict = {}
            for i in range(self.n_agents + 1):
                self.orca_params_dict[f"goal_{i}"] = np.zeros(2)
            self.orca_params_dict["v_max_pref"] = config["sicnav"]["v_max_pref"]
        else:
            raise ValueError("Unknown agent model")
        # stack of state and input variables
        self.states = cs.vertcat(*(agent.x_sym for agent in self.list))
        self.inputs = cs.vertcat(*(agent.u_sym for agent in self.list))
        self.x_ub = np.array([config["sicnav"]["pos_limits"]["upper"], config["sicnav"]["vel_limits"]["upper"]] * self.n_agents).flatten()
        self.x_lb = np.array([config["sicnav"]["pos_limits"]["lower"], config["sicnav"]["vel_limits"]["lower"]] * self.n_agents).flatten()
        self.u_ub = config["sicnav"]["vel_limits"]["upper"] * self.n_agents
        self.u_lb = config["sicnav"]["vel_limits"]["lower"] * self.n_agents
        # stack of continuous dynamic models
        self.fmdls = cs.Function(
            "agents_fmdl", [self.states, self.inputs],\
            [cs.vertcat(*[agent.ssSymMdl["fmdl"](agent.x_sym, agent.u_sym) for agent in self.list])],\
            ["x", "u"], ["xdot"], \
            {"post_expand": True}
        ) if self.agent_model == "cvmm" or self.agent_model == "react" else None # ORCA model does not have continuous dynamics
        # stack of discrete time models
        self.fmdlsk = cs.Function(
            "agents_fmdlk", [self.states, self.inputs],\
            [cs.vertcat(*[agent.ssSymMdl["fmdlk"](agent.x_sym, agent.u_sym) for agent in self.list])],\
            ["x", "u"], ["x_k1"], \
            {"post_expand": True}
        ) # valid for both CVMM and ORCA models

        if self.agent_model == "orca":
            # add slack variable and lagrangian multipliers to the bounds
            #   they must all be ≥ 0
            u_lb = []
            u_ub = []
            for i in range(self.n_agents):
                u_lb_curr = list(self.u_lb[i*2:i*2+2])
                u_ub_curr = list(self.u_ub[i*2:i*2+2])
                # add slack variable + lagrangian multipliers to the bounds
                u_lb_curr.extend([-1e6] * (nu_orca-2)) # don't consider (vx, vy)
                u_ub_curr.extend([ 1e6] * (nu_orca-2))
                u_lb.extend(u_lb_curr)
                u_ub.extend(u_ub_curr)
            self.u_ub = u_ub.copy()
            self.u_lb = u_lb.copy()
        # total states and inputs for the agents
        self.nx = self.states.shape[0]
        self.nu = self.inputs.shape[0]
        return