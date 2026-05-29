#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TransformStamped, Pose2D
import matplotlib.pyplot as plt
from collections import deque
import numpy as np

class RealTimePlotter(Node):
    def __init__(self):
        super().__init__('real_time_vel_plotter')

        # position subscriptions 
        self.pos_subscription = self.create_subscription(
            TransformStamped,
            '/vicon/stretch_base/stretch_base',
            self.listener_callback_vicon,
            1
        )

        self.pos_subscription2_vicon = self.create_subscription(
            TransformStamped,
            '/vicon/tum_green_hat/tum_green_hat',
            self.listener_callback2_vicon,
            1
        )

        # tracked pos subscriptions
        self.tracked_pos_subscription = self.create_subscription(
            Pose2D,
            '/stretch_interface/pose',
            self.listener_callback_pos,
            1
        )

        self.tracked_pos_subscription2 = self.create_subscription(
            Pose2D,
            '/tum_green_hat/pose',
            self.listener_callback2_pos,
            1
        )

        self.subscription = self.create_subscription(
            Twist,
            '/stretch_interface/est_vel',
            self.listener_callback,
            1
        )

        self.subscription2 = self.create_subscription(
            Twist,
            '/tum_green_hat/est_vel',
            self.listener_callback2,
            1
        )

        # Buffers for real-time plotting
        self.max_len = 100  # number of points to show
        self.vx_data = deque(maxlen=self.max_len)
        self.vy_data = deque(maxlen=self.max_len)
        self.vt_data = deque(maxlen=self.max_len)

        self.vx_data2 = deque(maxlen=self.max_len)
        self.vy_data2 = deque(maxlen=self.max_len)
        self.vt_data2 = deque(maxlen=self.max_len)

        # initialize position buffers
        self.pos_x = deque(maxlen=self.max_len)
        self.pos_y = deque(maxlen=self.max_len)
        self.pos_t = deque(maxlen=self.max_len)

        self.pos_x2 = deque(maxlen=self.max_len)
        self.pos_y2 = deque(maxlen=self.max_len)
        self.pos_t2 = deque(maxlen=self.max_len)

        # initialize vicon buffers
        self.vicon_x = deque(maxlen=self.max_len)
        self.vicon_y = deque(maxlen=self.max_len)
        self.vicon_t = deque(maxlen=self.max_len)

        self.vicon_x2 = deque(maxlen=self.max_len)
        self.vicon_y2 = deque(maxlen=self.max_len)
        self.vicon_t2 = deque(maxlen=self.max_len)



        # Initialize plot - THIS IS THE CRITICAL CHANGE
        plt.ion()
        self.fig, self.ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        plt.tight_layout()

        # Position plots
        self.line_pos_x  = self.ax[0].plot([], [], label='robot pos x', color='tab:blue')
        self.line_pos_y  = self.ax[1].plot([], [], label='robot pos y', color='tab:blue')
        self.line_pos_x2 = self.ax[0].plot([], [], label='agent pos x', color='tab:orange')
        self.line_pos_y2 = self.ax[1].plot([], [], label='agent pos y', color='tab:orange')
        
        # Vicon ground truth
        self.line_vicon_x  = self.ax[0].plot([], [], label='vicon pos x', color='tab:blue', linestyle='--', linewidth=4)
        self.line_vicon_y  = self.ax[1].plot([], [], label='vicon pos y', color='tab:blue', linestyle='--', linewidth=4)
        self.line_vicon_x2 = self.ax[0].plot([], [], label='vicon pos x agent', color='tab:orange', linestyle='--', linewidth=4)
        self.line_vicon_y2 = self.ax[1].plot([], [], label='vicon pos y agent', color='tab:orange', linestyle='--', linewidth=4)

        # Velocity plots
        self.line_v   = self.ax[2].plot([], [], label='robot v', color='tab:blue')
        self.line_vx2 = self.ax[2].plot([], [], label='agent v_x', color='tab:orange')
        self.line_vy2 = self.ax[3].plot([], [], label='agent v_y', color='tab:orange')

        # Labels and legends
        self.ax[0].set_ylabel("x Position (m)")
        self.ax[1].set_ylabel("y Position (m)")
        self.ax[2].set_ylabel("x Velocity (m/s)")
        self.ax[3].set_ylabel("y Velocity (m/s)")
        self.ax[3].set_xlabel("Time step")

        for axis in self.ax:
            axis.legend(loc='upper right')
            axis.grid(True)

        # Timer
        self.timer = self.create_timer(0.05, self.update_plot)


    def listener_callback(self, msg: Twist):
        self.vx_data.append(msg.linear.x)
        self.vy_data.append(msg.linear.y)
        self.vt_data.append(self.get_timestamp())

    def listener_callback2(self, msg: Twist):
        self.vx_data2.append(msg.linear.x)
        self.vy_data2.append(msg.linear.y)
        self.vt_data2.append(self.get_timestamp())

    def listener_callback_vicon(self, msg: TransformStamped):
        self.vicon_x.append(msg.transform.translation.x)
        self.vicon_y.append(msg.transform.translation.y)
        self.vicon_t.append(self.get_timestamp())

    def listener_callback2_vicon(self, msg: TransformStamped):
        self.vicon_x2.append(msg.transform.translation.x)
        self.vicon_y2.append(msg.transform.translation.y)
        self.vicon_t2.append(self.get_timestamp())

    def listener_callback_pos(self, msg: Pose2D):
        self.pos_x.append(msg.x)
        self.pos_y.append(msg.y)
        self.pos_t.append(self.get_timestamp())

    def listener_callback2_pos(self, msg: Pose2D):
        self.pos_x2.append(msg.x)
        self.pos_y2.append(msg.y)
        self.pos_t2.append(self.get_timestamp())

    def get_timestamp(self):
        return self.get_clock().now().nanoseconds * 1e-9

    
    def update_plot(self):
        try:
            # Update data
            self.line_v.set_data(self.vt_data, self.vx_data)
            # self.line_vy.set_data(self.vt_data, self.vy_data)
            self.line_vx2.set_data(self.vt_data2, self.vx_data2)
            self.line_vy2.set_data(self.vt_data2, self.vy_data2)
            
            self.line_pos_x.set_data(self.pos_t, self.pos_x)
            self.line_pos_y.set_data(self.pos_t, self.pos_y)
            self.line_pos_x2.set_data(self.pos_t2, self.pos_x2)
            self.line_pos_y2.set_data(self.pos_t2, self.pos_y2)
            
            self.line_vicon_x.set_data(self.vicon_t, self.vicon_x)
            self.line_vicon_y.set_data(self.vicon_t, self.vicon_y)
            self.line_vicon_x2.set_data(self.vicon_t2, self.vicon_x2)
            self.line_vicon_y2.set_data(self.vicon_t2, self.vicon_y2)
    
            # Rescale and redraw
            for axis in self.ax:
                axis.relim()
                axis.autoscale_view(True, True, True)
            
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception as e:
            self.get_logger().error(f"Plot update error: {str(e)}")


def main(args=None):
    rclpy.init(args=args)
    node = RealTimePlotter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        plt.ioff()
        plt.show()

if __name__ == '__main__':
    main()