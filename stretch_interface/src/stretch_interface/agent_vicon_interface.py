import os
import threading
import numpy as np
from threading import Lock
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
# ros2 python
import rclpy
# messages
from geometry_msgs.msg import TransformStamped, Pose2D, Twist
# my_package imports
from sm2ith.sm2ith_staging.stretch_interface.src.stretch_interface.Filters import HumanKF

class AgentViconInterface(Node):
    def __init__(self, ctrl_freq, name='tum_<color>_hat'):
        """AgentInterface ROS2 class for having the state of each agent through Vicon."""
        # create node
        super().__init__(name)
        self.ctrl_freq = ctrl_freq
        self.name = name
        # lock for thread safety
        self.lock = Lock()
        # create publisher for the agent velocity
        self.agent_est_vel_publisher = self.create_publisher(
            Twist, 
            name+'/est_vel', 
            1
        )
        # create publisher for the agent pose
        self.agent_est_pose_publisher = self.create_publisher(
            Pose2D, 
            name+'/pose', 
            1
        )
        # subscribe to vicon topic
        self.vicon_subscriber = self.create_subscription(
            TransformStamped, 
            os.path.join('/vicon', name, name),
            self.vicon_callback, 
            1,
            callback_group=rclpy.callback_groups.ReentrantCallbackGroup()
        )
        self.local_msg_received = False
        # initialize Kalman filter
        self.human_kf = None
        self.kf_dt = 1/150
        self.vicon_timestamp = 0
        self.agent_jumped_position_counter = 0
        self.invalidate_kf_estimate = False
        self.create_timer(self.kf_dt, self.kf_worker, callback_group=rclpy.callback_groups.ReentrantCallbackGroup())
        # state variables
        self.nq = 7 # pose = (x, y, z, qx, qy, qz, qw)
        self.nv = 6 # twist + joint_names
        self.q  = np.zeros(self.nq)
        self.dq = np.zeros(self.nv)
        self.q_meas = None # np.zeros_like(self.q)  # to store the last vicon measurement
        self.goal_est = np.zeros(2) # agent goal in the space
        # spin in the background
        threading.Thread(target=self._spin_node, daemon=True).start()
        return


    # ~~~~~~~~~~~~~~~ CALLBACKS ~~~~~~~~~~~~~~~~

    
    def vicon_callback(self, msg):
        """Set base pose and twist variables via vicon"""
        if not self.local_msg_received:
            self.get_logger().info("Vicon message received")
            self.local_msg_received = True
        # check quaternion from vicon
        vicon_quat = np.array([msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z, msg.transform.rotation.w])
        quat_norm = np.linalg.norm(vicon_quat)
        if abs(quat_norm - 1) > 1e-6:
            self.get_logger().warn("Vicon didn't gave a valid quaternion, callback skipped")
            return
        self.lock.acquire()
        if self.q_meas is None:
            self.q_meas = np.zeros_like(self.q)
        self.q_meas[0] = msg.transform.translation.x
        self.q_meas[1] = msg.transform.translation.y
        self.q_meas[2] = msg.transform.translation.z
        self.q_meas[3] = msg.transform.rotation.x
        self.q_meas[4] = msg.transform.rotation.y
        self.q_meas[5] = msg.transform.rotation.z
        self.q_meas[6] = msg.transform.rotation.w
        self.vicon_timestamp = self.get_timestamp()
        self.lock.release()
        return


    # ~~~~~~~~~~~~~~~ GET FUNCTIONS ~~~~~~~~~~~~~~~~


    def getEstGoal(self):
        """Get the 2D state of the agent."""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            goal_est = self.goal_est.copy()
            self.lock.release()
            return goal_est


    def get2dState(self):
        """Get the 2D state of the agent."""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            q_ret, dq_ret = self.q[:2].copy(), self.dq[:2].copy()
            self.lock.release()
            return q_ret, dq_ret

    def get3dState(self):
        """Get the 3D state of the agent."""
        if self.invalidate_kf_estimate:
            return None
        else: 
            self.lock.acquire()
            q_ret, dq_ret = self.q.copy(), self.dq.copy()
            self.lock.release()
            return q_ret, dq_ret

    def getFullState(self):
        """Get the full state of the agent."""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            q_ret, dq_ret = self.q.copy(), self.dq.copy()
            self.lock.release()
            return q_ret, dq_ret

    def getFullState(self):
        """Get the full state of the agent."""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            q_ret, dq_ret = self.q.copy(), self.dq.copy()
            self.lock.release()
            return q_ret, dq_ret


    # ~~~~~~~~~~~~~~~ STATE ESTIMATION WORKER ~~~~~~~~~~~~~~~~


    def kf_worker(self):
        self.lock.acquire()
        # get current timestamp
        kf_timestamp = self.get_timestamp()
        if self.q_meas is not None:
            # take last measurements
            hum_pos = self.q_meas[0:2]
            # initialize the filter
            if hum_pos is not None and self.human_kf is None:
                self.human_kf = HumanKF(self.kf_dt, Pose2D(x=hum_pos[0], y=hum_pos[1], theta=0.0))
            # use measurements if they are not too old
            if kf_timestamp - self.vicon_timestamp < 0.25: #sec:
                self.human_kf.predict()
                if not self.invalidate_kf_estimate and np.linalg.norm(self.human_kf.x[0:2, 0] - hum_pos[0:2]) > 1.0:
                    self.get_logger().warn(f"[{self.name} KF] Ignoring measurement. Position changed too much: {np.linalg.norm(self.human_kf.x[0:2, 0] - hum_pos[0:2])} m")
                    self.agent_jumped_position_counter += 1 # increase counter
                    if self.agent_jumped_position_counter > 5:
                        self.invalidate_kf_estimate = True
                        del self.human_kf
                        self.human_kf = None
                        self.agent_jumped_position_counter = 0 # reset counter
                else:
                    # call the update with new measurements
                    human_pose = np.array([[hum_pos[0], hum_pos[1]]]).T
                    self.human_kf.update(np.vstack([human_pose, human_pose]))
                    self.invalidate_kf_estimate = False
                    self.agent_jumped_position_counter = 0 # reset counter
            else:
                self.invalidate_kf_estimate = True
                del self.human_kf
                self.human_kf = None
                self.get_logger().warn(f"[{self.name} KF] Measurement too old, invalidating estimate")
            # state estimates
            if self.human_kf is not None:
                x_est        = self.human_kf.x.flatten() # [x ,y, dx, dy]
                self.q[:2]   = np.array([x_est[0], x_est[1] ])
                self.q[2]    = 0.
                self.q[3:7]  = R.from_euler('xyz', [0, 0, np.arctan2(x_est[3], x_est[2])], degrees=False).as_quat()  # quaternion from yaw
                self.dq[:2]  = np.array([x_est[2], x_est[3]])  # x_dot, y_dot
                self.dq[2:6] = np.array([0., 0., 0., 0.])  # dz, droll, dpitch, dyaw
                self.goal_est    = x_est[4:6] + 3.0 * x_est[6:8]  # goal x, goal y
                # publish the estimated velocity
                est_vel_msg = Twist()
                est_vel_msg.linear.x = self.dq[0]
                est_vel_msg.linear.y = self.dq[1]
                self.agent_est_vel_publisher.publish(est_vel_msg)
                # publish the estimated pose
                est_pose_msg = Pose2D()
                est_pose_msg.x = self.q[0]
                est_pose_msg.y = self.q[1]
                self.agent_est_pose_publisher.publish(est_pose_msg)
        self.lock.release()
        return


    # ~~~~~~~~~~~~~~~ UTILITIES ~~~~~~~~~~~~~~~~

    
    def _spin_node(self):
        if not rclpy.ok():
            rclpy.init()
        executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
        executor.add_node(self)
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.1)

    def get_timestamp(self):
        """Get the current timestamp in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9



# test the code
def main():
    rclpy.init()
    agent_iface = AgentViconInterface(ctrl_freq=10.0, name="tum_blue_hat")
    rclpy.spin(agent_iface)
    rclpy.shutdown()
    return

# test the code
if __name__ == '__main__':
    main()