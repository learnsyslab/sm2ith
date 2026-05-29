import numpy as np
import sympy
from sympy import symbols, Matrix
# kf package
from filterpy.kalman import KalmanFilter, ExtendedKalmanFilter

sigma_val_rob = 1e-3
sigma_val_input_lin = 1e-1 # sigma^2 of robot input measurement noise
sigma_val_input_ang = 1e-1 # sigma^2 of rob_input measurement noise

sigma_val = 1e-3# sigma^2 of cvmm measurement noise 
sigma_val_cvmm_pos = 1 # sigma^2 of cvmm process noise on position
sigma_val_cvmm_vel = 100 # sigma^2 of cvmm process noise on velocity

# sigma_val_goal = 10
sigma_val_goal = 100  # sigma^2 of goal estimation noise
sigma_val_cvmm_pos_goal = 1e-1 # sigma^2 of cvmm process noise on position
sigma_val_cvmm_vel_goal = 10. # sigma^2 of cvmm process noise on velocity
sigma_val_cvmm_acc_goal = 1e-3 # sigma^2 of cvmm process noise on velocity

goal_horizon = 3.0


def strip_leading_slash(s):
    return s[1:] if s.startswith("/") else s



class RobotEKF(ExtendedKalmanFilter):
    def __init__(self, dt, robot_pose_0, robot_vel_0):
        super().__init__(dim_x=7, dim_z=3, dim_u=2)
        self.dt = dt

        self.num_pred_steps_sans_measurement = 0
        self.tot_num_updates = 0

        x, y, theta, v_prev, om_prev, v_dot, om_dot, v, omega = symbols(
            'x, y, theta, v_prev, om_prev, v_dot, om_dot, v, omega')

        fxu = Matrix([
            [x+self.dt*v*sympy.cos(theta)],
            [y+self.dt*v*sympy.sin(theta)],
            [theta+self.dt*omega],
            [v],
            [omega],
            [(v-v_prev)/self.dt],
            [(omega-om_prev)/self.dt]
        ])

        self.fxu = fxu
        self.F_j = fxu.jacobian(Matrix([x, y, theta, v_prev, om_prev, v_dot, om_dot]))
        self.V_j = fxu.jacobian(Matrix([v, omega]))

        # state
        self.x = np.array([[
            robot_pose_0.x,         # x
            robot_pose_0.y,         # y
            robot_pose_0.theta,     # heading
            robot_vel_0.linear.x,   # v_prev
            robot_vel_0.angular.z,  # om_prev
            0.0,                    # v_dot
            0.0                     # om_dot
        ]]).T
        # initial covariance matrix
        self.P = np.diag([
            sigma_val_rob, sigma_val_rob, sigma_val_rob, # x, y, theta
            sigma_val_input_lin, sigma_val_input_ang, # v, omega
            sigma_val_rob, sigma_val_rob # v_dot, omega_dot
        ])
        # process noise covariance matrix
        self.Q = np.diag([
            sigma_val_rob, sigma_val_rob, sigma_val_rob, # x, y, theta
            sigma_val_input_lin, sigma_val_input_ang, # v, omega
            sigma_val_rob, sigma_val_rob # v_dot, omega_dot
        ])
        # measurement noise covariance matrix
        self.R = np.eye(self.dim_z)*sigma_val_rob
        self.M = np.diag([sigma_val_input_lin, sigma_val_input_ang])

        def Hx(x):
            return x[:3]
        self.Hx = Hx
        def HJacobian_at(x):
            return np.array([
                [1., 0, 0, 0, 0, 0, 0],
                [0, 1., 0, 0, 0, 0, 0],
                [0, 0, 1., 0, 0, 0, 0],
            ])
        self.H_jac = HJacobian_at

        # save dictionary and it's variables for later use
        self.subs = {
            x:       self.x[0,0],
            y:       self.x[1,0],
            theta:   self.x[2,0],
            v_prev:  self.x[3,0],
            om_prev: self.x[4,0],
            v_dot:   self.x[5,0],
            om_dot:  self.x[6,0],
            v:       robot_vel_0.linear.x,
            omega:   robot_vel_0.angular.z
        }
        # saving variables
        self.x_sym = x
        self.y_sym = y
        self.theta = theta
        self.v_prev = v_prev
        self.om_prev = om_prev
        self.v_dot = v_dot
        self.om_dot = om_dot
        self.v = v
        self.omega = omega
        return

    def predict(self, u):
        self.subs[self.x_sym]   = self.x[0, 0]
        self.subs[self.y_sym]   = self.x[1, 0]
        self.subs[self.theta]   = self.x[2, 0]
        self.subs[self.v_prev]  = self.x[3, 0]
        self.subs[self.om_prev] = self.x[4, 0]
        self.subs[self.v_dot]   = self.x[5, 0]
        self.subs[self.om_dot]  = self.x[6, 0]
        self.subs[self.v]       = u[0,0]
        self.subs[self.omega]   = u[1,0]
        x_check = np.array(self.fxu.evalf(subs=self.subs)).astype(float)
        self.x[2, 0] = self.x[2, 0] % (2 * np.pi)
        if self.x[2, 0] > np.pi:
            self.x[2, 0] -= 2 * np.pi
        self.x = x_check

        F = np.array(self.F_j.evalf(subs=self.subs)).astype(float)
        V = np.array(self.V_j.evalf(subs=self.subs)).astype(float)

        # covariance of motion noise in control space
        P_check = F @ self.P @ F.T + V @ self.M @ V.T
        self.P = P_check
        self.num_pred_steps_sans_measurement += 1
        return

    def residual(self, z1, z2):
        # z1 - z2
        # wrap each of the z's pose parts to pi
        z1[2] = z1[2] % (2 * np.pi)
        if z1[2] > np.pi:
            z1[2] -= 2 * np.pi
        z2[2] = z2[2] % (2 * np.pi)
        if z2[2] > np.pi:
            z2[2] -= 2 * np.pi
        # find the difference between the two poses
        y = z1 - z2
        # wrap the difference to pi, ensure that the residual is in the correct direction and the smallest possible
        y[2] = y[2] % (2 * np.pi)
        if y[2] > np.pi:
            y[2] -= 2 * np.pi
        elif y[2] < -np.pi:
            y[2] += 2 * np.pi
        return y

    def update(self, z):
        self.num_pred_steps_sans_measurement = 0
        self.tot_num_updates += 1
        super().update(z, HJacobian=self.H_jac, Hx=self.Hx, residual=self.residual)
        return


class HumanKF(KalmanFilter):
    """Kalman Filter for jointly estimate human state and goal position
            - human state is predicted using constant velocity motion model
            - goal position is predicted using constant acceleration motion model
    """
    def __init__(self, dt, human_pose_0):
        super().__init__(dim_x=10, dim_z=4, dim_u=0)
        self.dt = dt

        self.num_pred_steps_sans_measurement = 0
        self.tot_num_updates = 0

        self.x = np.array([[human_pose_0.x, human_pose_0.y, 0., 0., human_pose_0.x, human_pose_0.y, 0., 0., 0., 0.]]).T
        self.F = np.array([
            # x,  y,     dx,       dy x_g, y_g,    dx_g,    dy_g,   ddx_g,   ddy_g      # g = goal
            [1., 0., self.dt,       0., 0., 0.,      0.,      0.,      0.,      0.],
            [0., 1.,      0., self.dt,  0., 0.,      0.,      0.,      0.,      0.],
            [0., 0.,      1.,       0., 0., 0.,      0.,      0.,      0.,      0.],
            [0., 0.,      0.,       1., 0., 0.,      0.,      0.,      0.,      0.],
            [0., 0.,      0.,       0., 1., 0., self.dt,      0.,      0.,      0.],
            [0., 0.,      0.,       0., 0., 1.,      0., self.dt,      0.,      0.],
            [0., 0.,      0.,       0., 0., 0.,      1.,      0., self.dt,      0.],
            [0., 0.,      0.,       0., 0., 0.,      0.,      1.,      0., self.dt],
            [0., 0.,      0.,       0., 0., 0.,      0.,      0.,      1.,      0.],
            [0., 0.,      0.,       0., 0., 0.,      0.,      0.,      0.,      1.]

        ], dtype=float)
        self.H = np.array([
            [1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
            [0., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
            [0., 0., 0., 0., 1., 0., 0., 0., 0., 0.],
            [0., 0., 0., 0., 0., 1., 0., 0., 0., 0.],
        ], dtype=float)

        self.P = np.diag(np.hstack([np.ones(4) * sigma_val, np.ones(6) * sigma_val_goal]))
        self.Q = np.diag([
            sigma_val_cvmm_pos, 
            sigma_val_cvmm_pos, 
            sigma_val_cvmm_vel, 
            sigma_val_cvmm_vel, 
            sigma_val_cvmm_pos_goal, 
            sigma_val_cvmm_pos_goal, 
            sigma_val_cvmm_vel_goal, 
            sigma_val_cvmm_vel_goal, 
            sigma_val_cvmm_acc_goal, 
            sigma_val_cvmm_acc_goal
        ])
        self.R = np.diag([sigma_val, sigma_val, sigma_val_goal, sigma_val_goal])
        return

    def predict(self):
        self.num_pred_steps_sans_measurement += 1
        super().predict()
        return

    def update(self, z):
        self.num_pred_steps_sans_measurement = 0
        self.tot_num_updates += 1
        super().update(z)
        return