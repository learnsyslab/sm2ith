import sys
import time
import threading
import numpy as np
import pinocchio as pin
from threading import Lock
from scipy.spatial.transform import Rotation as R
# ros2 python
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.wait_for_message import wait_for_message
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
# messages
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from std_msgs.msg import String, Float64MultiArray
from sensor_msgs.msg import JointState, LaserScan
from geometry_msgs.msg import Twist, TransformStamped, Pose2D
from nav_msgs.msg import Odometry
from builtin_interfaces.msg import Duration, Time
# services
from std_srvs.srv import Trigger
# import kalman filter
from sm2ith.sm2ith_staging.stretch_interface.src.stretch_interface.Filters import RobotEKF

from scipy.interpolate import interp1d

class StretchInterface(Node):
    def __init__(self, joint_names, ctrl_freq, interp_freq, initial_config=None, localization="odom", name='stretch_interface'):
        """StretchInterface ROS2 class for controlling the Stretch robot.
        Args:
            joint_names (list): List of joint names that you wish to use without base variables.
            localization (str): Localization method to use. {"odom", "vicon"}
        """
        # create node
        super().__init__(name)
        # control of the node
        self.ctrl_freq = ctrl_freq
        self.interp_freq = interp_freq
        self.name = name
        self.rate = self.create_rate(self.ctrl_freq)
        self.localization = localization # {"odom", "vicon"}
        # lock resource for thread safety
        self.lock = Lock()
        # initialize vicon localization
        if self.localization not in ["odom", "vicon"]:
            raise ValueError(f"Invalid localization method: {localization}. Choose 'odom' or 'vicon'.")
        if self.localization == "vicon":
            # velocity taken by odom topic
            self.vicon_subscriber = self.create_subscription(
                TransformStamped, 
                '/vicon/stretch_base/stretch_base', 
                self.vicon_callback, 
                1,
                # add to a different callback group to avoid blocking the main thread
                callback_group=rclpy.callback_groups.ReentrantCallbackGroup()
            )
            # initialize Kalman filter
            self.robot_kf = None
            self.kf_dt = 1/150
            self.vicon_timestamp = 0
            self.last_base_cmd_timestamp = 0
            self.last_base_cmd = np.zeros(2)  # (v, ω)
            self.invalidate_kf_estimate = False
            self.create_timer(self.kf_dt, self.kf_worker, callback_group=rclpy.callback_groups.ReentrantCallbackGroup())
            # publish estimated velocity
            self.robot_est_vel_publisher = self.create_publisher(
                Twist, 
                self.name + '/est_vel', 
                1
            )
            # pos pub
            self.robot_est_pose_publisher = self.create_publisher(
                Pose2D,
                self.name + '/pose',
                1
            )

        # publishers
        self.base_publisher = self.create_publisher(
            Twist, 
            '/stretch/cmd_vel', 
            1
        )
        self.joint_indices = StretchIndicesJointTopics()
        self.joint_publisher = self.create_publisher(
            Float64MultiArray,
            'joint_pose_cmd',
            1
        )
        # subscribers
        self.joint_states_subscriber = self.create_subscription(
            JointState, 
            '/stretch/joint_states', 
            self.joint_states_callback, 
            1,
            # add to a different callback group to avoid blocking the main thread
            callback_group=rclpy.callback_groups.ReentrantCallbackGroup() 
        )
        self.odom_subscriber = self.create_subscription(
            Odometry, 
            '/odom', 
            self.odom_callback, 
            1,
            # add to a different callback group to avoid blocking the main thread
            callback_group=rclpy.callback_groups.ReentrantCallbackGroup()
        )
        self.laser_scan_subscriber = self.create_subscription(
            LaserScan, 
            '/scan', 
            self.laser_scan_callback, 
            1,
            # add to a different callback group to avoid blocking the main thread
            callback_group=rclpy.callback_groups.ReentrantCallbackGroup()
        )
        self.joint_msg_received = False
        self.local_msg_received = False
        self.laser_msg_received = False
        # action clients
        self.trajectory_client = ActionClient(
            self, 
            FollowJointTrajectory, 
            '/stretch_controller/follow_joint_trajectory'
        )
        self.get_logger().info("Connecting to action server...")
        server_reached = self.trajectory_client.wait_for_server(timeout_sec=10.0)
        if not server_reached:
            self.get_logger().error('Unable to connect to arm action server. Timeout exceeded.')
            sys.exit()
        # services
        self.switch_to_position_mode_service = self.create_client(
            Trigger, 
            '/switch_to_position_mode'
        )
        self.switch_to_navigation_mode_service = self.create_client(
            Trigger, 
            '/switch_to_navigation_mode'
        )
        self.switch_to_trajectory_mode_service = self.create_client(
            Trigger, 
            '/switch_to_trajectory_mode'
        )
        self.activate_streaming_position_service = self.create_client(
            Trigger, 
            '/activate_streaming_position'
        )
        self.deactivate_streaming_position_service = self.create_client(
            Trigger, 
            '/deactivate_streaming_position'
        )
        # check if services are available
        while not self.switch_to_navigation_mode_service.wait_for_service(timeout_sec=1) \
           or not self.switch_to_position_mode_service.wait_for_service(timeout_sec=1) \
           or not self.switch_to_trajectory_mode_service.wait_for_service(timeout_sec=1) \
           or not self.activate_streaming_position_service.wait_for_service(timeout_sec=1) \
           or not self.deactivate_streaming_position_service.wait_for_service(timeout_sec=1):
            self.get_logger().info('Services not available, waiting...')
        # pinocchio model definition
        try:
            qos_urdf = QoSProfile(
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                reliability=QoSReliabilityPolicy.RELIABLE,
                depth=1  # Typically sufficient for latched topics
            )
            self.get_logger().info("Waiting for URDF...")
            robot_description_msg = wait_for_message(String, self, '/robot_description', qos_profile=qos_urdf)
            self.get_logger().info("URDF received")
        except:
            raise ValueError("URDF not taken correctly")
        # robot_description_msg = (bool, msg.data)
        self.urdf = robot_description_msg[1].data
        self.model = pin.buildModelFromXML(self.urdf, pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        # list of joint names to use
        self.joint_names = joint_names
        self.base_names = ['v', 'w']
        self.gripper_names = [
            "joint_gripper_finger_left", 
            "joint_gripper_finger_right"
            ]
        self.ctrl_joint_names = [
            name for name in self.joint_names 
            if name not in self.gripper_names
        ]
        # state variables
        self.n_arm_joints = len(self.joint_names)
        self.nq = 7 + self.n_arm_joints # pose  + joint_names
        self.nv = 6 + self.n_arm_joints # twist + joint_names
        self.q  = np.zeros(self.nq)
        self.q[7] = 1  # set base quaternion to identity
        self.dq = np.zeros(self.nv)
        self.q_pin  = pin.neutral(self.model) # pinocchio variables
        self.dq_pin = np.zeros(self.model.nv)
        self.u_pin  = np.zeros(self.model.nv)
        self.q_meas = None
        # commands integration
        self.x_mpc = None
        self.dt_mpc = None
        self.last_commands_received = None
        self.stop_publishing_interp = False
        self.create_timer(1/self.interp_freq, self.interpolateCommandsWorker, callback_group=rclpy.callback_groups.ReentrantCallbackGroup())
        # switch to navigation mode and streaming position
        mode_msg = wait_for_message(String, self, '/mode')
        self.initial_mode = mode_msg[1].data
        self.get_logger().info(f"Initial robot mode: {self.initial_mode}")
        self.switchMode("navigation")
        self.activateStreamingPosition() # activate streaming position
        # move to init configuration
        if initial_config is not None:
            if len(initial_config) == self.n_arm_joints:
                cmd_dict = {name: initial_config[i] for i, name in enumerate(self.joint_names)}
                self.sendJointCommands(cmd_dict)
            elif len(initial_config) == self.n_arm_joints + 3:
                cmd_dict = {name: initial_config[i+3] for i, name in enumerate(self.joint_names)}
                self.sendJointCommands(cmd_dict)
            else:
                raise ValueError(f"Invalid length for initial configuration: {len(initial_config)}.\nExpected {self.n_arm_joints} without considering the base variables or {self.nq} otherwise (base ignored).")
        print("before threading")
        # spin in another thread
        threading.Thread(target=self._spin_node, daemon=True).start()
        return


    # ~~~~~~~~~~~~~~~ CALLBACKS ~~~~~~~~~~~~~~~~


    def joint_states_callback(self, msg):
        """Set current joint states variables"""
        self.lock.acquire()
        if not self.joint_msg_received:
            self.get_logger().info("Joint states message received")
            self.joint_msg_received = True
        for i, joint in enumerate(self.joint_names):
            if joint in msg.name:
                idx = msg.name.index(joint)
                self.q[i+7]  = msg.position[idx]
                self.dq[i+6] = msg.velocity[idx]
        for i, joint in enumerate(msg.name):
            # take joint id and index for q and dq
            joint_id = self.model.getJointId(joint)
            if joint_id == self.model.njoints:  # joint not in the model
                continue
            joint_idx_q  = self.model.joints[joint_id].idx_q
            joint_idx_dq = self.model.joints[joint_id].idx_v
             # fill q, dq vector for pinocchio functions
            if self.model.joints[joint_id].nq == 2: # continuous joint
                self.q_pin[joint_idx_q]   = np.cos(msg.position[i])
                self.q_pin[joint_idx_q+1] = np.sin(msg.position[i])
            else: # every other joint type. NOT base
                self.q_pin[joint_idx_q] = msg.position[i]
            self.dq_pin[joint_idx_dq] = msg.velocity[i]
        self.lock.release()
        return
    
    def odom_callback(self, msg):
        """Set base pose and twist variables via odomentry """
        if not self.local_msg_received:
            self.get_logger().info("Odometry message received")
            self.local_msg_received = True
        if self.localization == "odom":
            self.lock.acquire()
            self.q[0]  = msg.pose.pose.position.x
            self.q[1]  = msg.pose.pose.position.y
            self.q[2]  = msg.pose.pose.position.z
            self.q[3]  = msg.pose.pose.orientation.x
            self.q[4]  = msg.pose.pose.orientation.y
            self.q[5]  = msg.pose.pose.orientation.z
            self.q[6]  = msg.pose.pose.orientation.w
            self.dq[0] = msg.twist.twist.linear.x
            self.dq[1] = msg.twist.twist.linear.y
            self.dq[2] = msg.twist.twist.linear.z
            self.dq[3] = msg.twist.twist.angular.x
            self.dq[4] = msg.twist.twist.angular.y
            self.dq[5] = msg.twist.twist.angular.z
            # set pinocchio variables
            self.q_pin[:7] = self.q[:7]
            self.dq_pin[:6] = self.dq[:6]
            self.lock.release()
        return
    
    def vicon_callback(self, msg):
        """Set base pose and twist variables via vicon"""
        self.lock.acquire()
        if not self.local_msg_received:
            self.get_logger().info("Vicon message received")
            self.local_msg_received = True
            self.q_meas = np.zeros(7)
        if self.localization == "vicon":
            # check if quaternion is valid
            vicon_quat = np.array([msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z, msg.transform.rotation.w])
            quat_norm = np.linalg.norm(vicon_quat)
            if abs(quat_norm - 1) > 1e-6:
                self.get_logger().warn("Vicon didn't gave a valid quaternion, callback skipped")
            else:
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

    def laser_scan_callback(self, msg):
        """Callback function for laser scan subscriber."""
        if not self.laser_msg_received:
            self.get_logger().info("Laser scan message received")
            self.laser_msg_received = True
        # TODO: process laser scan data
        return
    

    # ~~~~~~~~~~~~~~~ STATE ESTIMATION WORKER ~~~~~~~~~~~~~~~~


    def kf_worker(self):
        """Kalman filter worker for robot state estimation."""
        self.lock.acquire()
        # get current timestamp
        kf_timestamp = self.get_timestamp()
        # take last measurements
        rob_pos_meas = self.q_meas[0:2] if self.q_meas is not None else None
        rob_ang_meas = R.from_quat(self.q_meas[3:7]).as_euler('xyz', degrees=False)[2] if self.q_meas is not None else None
        # use last commands if they are not too old
        robot_cmd = np.array([[self.last_base_cmd[0], self.last_base_cmd[1]]]).T
        # initialize the filter
        if rob_pos_meas is not None and self.robot_kf is None:
            self.robot_kf = RobotEKF(self.kf_dt, Pose2D(x=rob_pos_meas[0], y=rob_pos_meas[1], theta=rob_ang_meas), Twist())
        # use measurements if they are not too old
        if kf_timestamp - self.vicon_timestamp < 0.25:
            self.robot_kf.predict(robot_cmd)
            if not self.invalidate_kf_estimate and np.linalg.norm(self.robot_kf.x[0:2, 0] - rob_pos_meas[0:2]) > 1.0:
                self.get_logger().warn(f"[{self.name} KF] Ignoring measurement. Position changed too much: {np.linalg.norm(self.robot_kf.x[0:2, 0] - rob_pos_meas[0:2])} m")
            else:
                robot_pose = np.array([[rob_pos_meas[0], rob_pos_meas[1], rob_ang_meas]]).T
                self.robot_kf.update(robot_pose)
                self.invalidate_kf_estimate = False
        else:
            self.invalidate_kf_estimate = True
            del self.robot_kf
            self.robot_kf = None
            self.get_logger().warn(f"[{self.name} KF] Measurement too old, invalidating estimate")
        # state estimates
        if self.robot_kf is not None:
            x_est        = self.robot_kf.x.flatten() # [x ,y, θ, v, ω, v_dot, ω_dot]
            self.q[:2]   = x_est[0:2]  # x, y
            self.q[2]    = 0.
            self.q[3:7]  = R.from_euler('xyz', [0, 0, x_est[2]], degrees=False).as_quat()  # quaternion from yaw
            self.dq[:2]  = np.array([x_est[3]*np.cos(x_est[2]), x_est[3]*np.sin(x_est[2])])  # v, ω
            self.dq[2:5] = np.array([0., 0., 0.])  # z, roll, pitch
            self.dq[5]   = x_est[4]  # ω
            # set pinocchio variables
            self.q_pin[:7]  = self.q[:7]
            self.dq_pin[:6] = self.dq[:6]
            # publish estimated velocity
            est_vel_msg = Twist()
            est_vel_msg.linear.x = x_est[3]
            est_vel_msg.linear.y = 0.
            est_vel_msg.angular.z = self.dq[5]
            self.robot_est_vel_publisher.publish(est_vel_msg)
            # publish the estimated pose
            est_pose_msg = Pose2D()
            est_pose_msg.x = self.q[0]
            est_pose_msg.y = self.q[1]
            est_pose_msg.theta = self.q[2]
            self.robot_est_pose_publisher.publish(est_pose_msg)
        self.lock.release()
        return


    # ~~~~~~~~~~~~~~~ COMMANDS ~~~~~~~~~~~~~~~~


    def interpolateCommandsWorker(self):
        self.lock.acquire()
        if self.x_mpc is None or self.stop_publishing_interp:
            self.lock.release()
            return
        # During runtime (fast)
        t_query = self.get_timestamp() - self.last_commands_received
        self.get_logger().info(f"interpolation t_query {t_query}")
        if t_query > 1:
            self.x_mpc = None
            self.get_logger().warn("Interpolation timeout exceeded")
            self.lock.release()
            return
        x_interp = self.interpolator(t_query)
        # send arm joint commands
        q_arm_dict = {}
        for name in self.joint_names:
            # adding floating base variables to q and dq
            q_arm_dict[name] = x_interp[3 + self.joint_names.index(name)]
        self.sendJointCommands(q_arm_dict)
        # send base commands
        v_base = x_interp[self.nq-4+0] # pass from (x,y,z,qx,qy,qz,qw) to (x,y,theta)
        w_base = x_interp[self.nq-4+1] # pass from (x,y,z,qx,qy,qz,qw) to (x,y,theta)
        self.sendBaseCommands(v_base, w_base)
        self.lock.release()
        return

    def setMpcSolution(self, x_mpc, t, dt_mpc):
        self.lock.acquire()
        t_grid = np.arange(x_mpc.shape[0]) * dt_mpc
        self.interpolator = interp1d(t_grid, x_mpc, axis=0, kind='linear', fill_value='extrapolate')
        self.last_commands_received = t
        self.x_mpc  = x_mpc
        self.dt_mpc = dt_mpc
        self.lock.release()
        return
    
    # joint commanded using action client
    def sendTrajectory(self, traj_dict):
        """Send arm trajectory to the robot
            traj_dict (dict): Dictionary of joint names and their target positions.
                - i-th_joint_names: to command the i-th joint
        """
        if traj_dict == {}:
            self.get_logger().warn("Empty trajectory dictionary. No command sent.")
            return
        # define goal_msg
        goal_msg = FollowJointTrajectory.Goal()
        # define points for goal_msg
        point_msg = JointTrajectoryPoint()
        vals = np.vstack(list(traj_dict.values()))
        point_msg.positions = vals.T[0,:].tolist()  # take first column as positions
        if vals.shape[1] == 2:
            point_msg.velocities = vals.T[1,:].tolist()
        # define duration for point_msg
        duration_msg = Duration()
        duration_msg.sec = int(1 / self.ctrl_freq)
        duration_msg.nanosec = int((1 / self.ctrl_freq - duration_msg.sec) * 1e9)
        point_msg.time_from_start = duration_msg
        # populate goal_msg
        goal_msg.trajectory.joint_names = list(traj_dict.keys())
        goal_msg.trajectory.points = [point_msg]
        curr_time = self.get_clock().now().nanoseconds
        goal_msg.trajectory.header.stamp = Time(sec=curr_time // 10**9, nanosec=curr_time % 10**9)
        goal_msg.trajectory.header.frame_id = 'base_link'
        # send command
        self.trajectory_client.send_goal_async(goal_msg)
        time.sleep(1/self.ctrl_freq)
        return

    # commands based on topics
    def sendBaseCommands(self, v, w):
        cmd = Twist()
        cmd.linear.x = v
        cmd.angular.z = w
        self.base_publisher.publish(cmd)
        # store last command and timestamp
        self.last_base_cmd = np.array([v, w])
        self.last_base_cmd_timestamp = self.get_timestamp()
        return

    def sendJointCommands(self, joint_dict):
        # self.get_logger().info(f"Sending joint command: {joint_dict}")
        cmd = Float64MultiArray()
        cmd_vec = np.zeros(self.joint_indices.num_joints)
        set_gripper = False
        for key, val in joint_dict.items():
            if key in self.gripper_names:
                pass # control gripper separately
                if not set_gripper:
                    cmd_vec[self.joint_indices.GRIPPER] += val
                    set_gripper = True
            elif key in self.joint_indices.idx_dict:
                # for the arm the joint idx is the sum of l0,l1,l2,l3
                cmd_vec[self.joint_indices.idx_dict[key]] += val
            else:
                self.get_logger().warn(f"Invalid Joint Name: {key}")
        # publish command
        cmd.data = cmd_vec.tolist()
        self.joint_publisher.publish(cmd)
        return
    
    # utility commands
    def stopBase(self):
        """Emergency break for the robot base"""
        # stop the robot
        self.sendBaseCommands(0., 0.)
        return

    def openGripper(self):
        """Open the gripper"""
        self.sendTrajectory({"gripper_aperture": 1.0})
        return
    
    def closeGripper(self):
        """Close the gripper"""
        self.sendTrajectory({"gripper_aperture": 0.0})
        return
    
    def moveGripper(self, d):
        """open the gripper to a specific distance"""
        self.sendTrajectory({"gripper_aperture": d})
        return
    
    def home(self):
        """Move the robot to home position"""
        home = np.zeros(len(self.joint_names))
        home[self.joint_names.index("joint_lift")] = 0.5
        home[self.joint_names.index("joint_arm_l3"):] = 0.05
        cmd_dict = {}
        for i, name in enumerate(self.joint_names):
            cmd_dict[name] = home[i]
        self.sendJointCommands(cmd_dict)
        return
    

    #   ~~~~~~~~~~~~~~~ SERVICES CALL ~~~~~~~~~~~~~~~~


    def callService(self, service, msg):
        # Call service with timeout
        future = service.call_async(Trigger.Request())
        # Spin until response received
        start_time = self.get_clock().now()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if future.done():
                reply = future.result()
                if reply.success:
                    self.get_logger().info(f"{msg}: Success")
                    return
                else:
                    self.get_logger().error(f"{msg}: Failure")
                    return
            # Check for timeout
            if (self.get_clock().now() - start_time).nanoseconds > 5e9:  # 5 seconds
                self.get_logger().error(f"{msg}: Timeout")
                return

    def switchMode(self, mode):
        """Switch the mode of the robot"""
        # check if current mode is the same as the input
        mode_msg = wait_for_message(String, self, '/mode')
        current_mode = mode_msg[1].data
        if mode == current_mode:
            self.get_logger().info(f"Robot already in {mode} mode")
            return
        self.get_logger().info(f"Attempting to switch to {mode} mode")
        # Determine which service to call
        if mode == 'position':
            service = self.switch_to_position_mode_service
        elif mode == 'navigation':
            service = self.switch_to_navigation_mode_service
        elif mode == 'trajectory':
            service = self.switch_to_trajectory_mode_service
        else:
            raise ValueError(f"Invalid mode: {mode}")
        self.callService(service, f"Switching to {mode} mode")
        return
            
    def activateStreamingPosition(self):
        self.callService(self.activate_streaming_position_service, "activate streaming position")
        return

    def deactivateStreamingPosition(self):
        self.callService(self.deactivate_streaming_position_service, "deactivate streaming position")
        return


    # ~~~~~~~~~~~~~~~ GET FUNCTIONS ~~~~~~~~~~~~~~~~


    def getJointState(self, use_unicycle_model=True):
        """Get the current joint state of the robot."""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            if use_unicycle_model:
                # Convert quaternion to RPY for unicycle model
                rotation = R.from_quat(self.q[3:7])
                rpy = rotation.as_euler('xyz', degrees=False)
                q_base = np.array([self.q[0], self.q[1], rpy[2]]) # (x, y, θ)
                sign = np.sign(np.array([self.dq[0], self.dq[1]]).T @ np.array([np.cos(q_base[2]), np.sin(q_base[2])])) 
                mag = np.linalg.norm(self.dq[:2])
                dq_base = np.array([sign*mag, self.dq[5]]) # (v, ω)
                q_ret, dq_ret = np.hstack((q_base, self.q[7:])).copy(), np.hstack((dq_base, self.dq[6:])).copy()
            else:
                # Return full joint state
                q_ret, dq_ret = self.q.copy(), self.dq.copy()
            self.lock.release()
            return q_ret, dq_ret

    def getLinkTranslation(self, link_name):
        """Get the forward kinematics of a link."""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            # update pinocchio forward kinematics
            pin.framesForwardKinematics(self.model, self.data, self.q_pin)
            frame_id = self.model.getFrameId(link_name)
            if frame_id == self.model.nframes:
                raise ValueError(f"Frame {link_name} not in the URDF")
            # get homogeneous transformation
            omf = self.data.oMf[frame_id]
            self.lock.release()
            return omf.translation
    
    def getLinkRotation(self, link_name):
        """Get the forward kinematics of a link."""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            # update pinocchio forward kinematics
            pin.framesForwardKinematics(self.model, self.data, self.q_pin)
            frame_id = self.model.getFrameId(link_name)
            if frame_id == self.model.nframes:
                raise ValueError(f"Frame {link_name} not in the URDF")
            # get homogeneous transformation
            omf = self.data.oMf[frame_id]
            self.lock.release()
            return omf.rotation
    
    def getLinkJacobian(self, link_name):
        """Get the Jacobian associated with a link"""
        if self.invalidate_kf_estimate:
            return None
        else:
            self.lock.acquire()
            frame_id = self.model.getFrameId(link_name)
            if frame_id == self.model.nframes:
                raise ValueError(f"Frame {link_name} not in the URDF")
            J = pin.computeFrameJacobian(self.model, self.data, self.q_pin, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            self.lock.release()
            return J
    
    def getLinkLinearVelocity(self, link_name):
        """Get the linear velocity of a link."""
        if self.invalidate_kf_estimate:
            return None
        else:
            frame_id = self.model.getFrameId(link_name)
            if frame_id == self.model.nframes:
                raise ValueError(f"Frame {link_name} not in the URDF")
            J = self.getLinkJacobian(link_name)[:3, :]
            self.lock.acquire()
            ret_val = J @ self.dq_pin
            self.lock.release()
            return ret_val
    
    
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

    def printRobotFrames(self):
        """Print all frames in the robot model."""
        self.get_logger().info("Robot Frames:")
        for id, frame in enumerate(self.model.frames):
            print(f"Frame ID: {id}, Name: {frame.name}, Type: {frame.type}, Parent ID: {frame.parentJoint}")
        return
    
    def printRobotJoints(self):
        """Print all joints in the robot model."""
        self.get_logger().info("Robot Joints:")
        print(self.model)
        return




class StretchIndicesJointTopics:
    """Streaming Position Control
    ========================= (https://github.com/hello-robot/stretch_ros2/pull/154#issue-2449787145)
     - This feature can be used in position and navigation modes.
     - Streaming position control can be activated and deactivated by calling the services /activate_streaming_position and /deactivate_streaming_position. The current activation state is published in topic /is_streaming_position.

    Framing a Goal Pose Array:
     - The goal pose array should be of a fixed length that is determined by the robot tool config.
     - Indexing helper methods are provided to frame the pose array.
     - Null value goals must be given as absolute Zero.
     - BASE_TRANSLATE and BASE_ROTATE are incremental poses.
     - Only either one of BASE_TRANSLATE or BASE_ROTATE must hold a non-zero value. Giving non-zero value for both the joints will be dropped for base.
     - Base position commands will be dropped in Navigation mode.
    """
    LIFT = 1
    ARM = 0
    GRIPPER = 7
    WRIST_ROLL = 4
    WRIST_PITCH = 3
    WRIST_YAW = 2
    HEAD_PAN = 5
    HEAD_TILT = 6
    BASE_TRANSLATE = 8
    BASE_ROTATE = 9

    ROS_ARM = ["joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"]
    ROS_GRIPPER = ["gripper_aperture", "joint_gripper_finger_left", "joint_gripper_finger_right"]
    ROS_LIFT = "joint_lift"
    ROS_HEAD_PAN = "joint_head_pan"
    ROS_HEAD_TILT = "joint_head_tilt"
    ROS_WRIST_YAW = "joint_wrist_yaw"
    ROS_WRIST_PITCH = "joint_wrist_pitch"
    ROS_WRIST_ROLL = "joint_wrist_roll"

    num_joints = 10

    idx_dict = {
        "joint_lift": LIFT,
        "joint_arm_l0": ARM,
        "joint_arm_l1": ARM,
        "joint_arm_l2": ARM,
        "joint_arm_l3": ARM,
        "gripper_aperture": GRIPPER,
        "joint_gripper_finger_left": GRIPPER,
        "joint_gripper_finger_right": GRIPPER,
        "joint_wrist_roll": WRIST_ROLL,
        "joint_wrist_pitch": WRIST_PITCH,
        "joint_wrist_yaw": WRIST_YAW,
        "joint_head_pan": HEAD_PAN,
        "joint_head_tilt": HEAD_TILT
    }


        





def main():
    rclpy.init()
    joint_names = [ # order matter for the action client
        "joint_lift",
        "joint_arm_l3",
        "joint_arm_l2",
        "joint_arm_l1",
        "joint_arm_l0",
        "joint_head_pan",
        "joint_head_tilt",
        "joint_wrist_yaw",
        "joint_wrist_pitch",
        "joint_wrist_roll",
        "joint_gripper_finger_right",
        "joint_gripper_finger_left",
    ]
    # create stretch interface
    stretch_iface = StretchInterface(joint_names, ctrl_freq=10, localization="vicon")
    # move to home position
    stretch_iface.home()
    # print all frames and joints
    stretch_iface.printRobotFrames()
    stretch_iface.printRobotJoints()
    # testing get functions
    J = stretch_iface.getLinkJacobian("link_grasp_center")
    nu = stretch_iface.getLinkLinearVelocity("link_grasp_center")
    # define command dictionary to send commands
    cmd = 0.02*np.ones(len(joint_names))
    cmd[0] = 0.5  # lift joint
    cmd_dict = {name: cmd[i] for i, name in enumerate(joint_names)}
    # testing streaming positions command
    stretch_iface.sendBaseCommands(0.15, 0.5)
    stretch_iface.sendJointCommands(cmd_dict)
    # with action client
    cmd_action = {cmd_name: cmd[i] + 0.2 for i, cmd_name in enumerate(joint_names)}
    stretch_iface.sendJointCommands(cmd_action)
    # move to home position
    stretch_iface.home()
    rclpy.spin(stretch_iface)
    # deactivate streaming position at the end, activated automatically in the constructor
    stretch_iface.deactivateStreamingPosition()
    rclpy.shutdown()
    return
    
# test the code
if __name__ == '__main__':
    main()