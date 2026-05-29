#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import matplotlib.pyplot as plt
from collections import deque
import numpy as np

class DataComparisonPlotter(Node):
    def __init__(self):
        super().__init__('cmd_vs_state_plotter')
        
        # Constants
        self.NUM_ELEMENTS = 15
        self.SKIP_ELEMENTS = 3
        self.ARM_JOINT_INDICES = [3, 4, 5, 6]  # Original positions in the 12-element list
        self.MAX_DATA_POINTS = 100
        
        # Joint names mapping (elements 3-14)
        self.joint_names = [
            "head_pan",
            "head_tilt",
            "lift",
            "arm_sum",  # Combined plot for arm joints
            "wrist_yaw",
            "wrist_pitch",
            "wrist_roll",
            "gripper_left",
            "gripper_right"
        ]
        
        # Subscriptions
        self.command_sub = self.create_subscription(
            Float32MultiArray,
            '/stretch_controller/command_visualization',
            self.command_callback,
            10
        )

        self.config_sub = self.create_subscription(
            Float32MultiArray,
            '/stretch_controller/configuration_visualization',
            self.config_callback,
            10
        )

        # Data buffers (store all original data)
        self.raw_command_data = [deque(maxlen=self.MAX_DATA_POINTS) for _ in range(12)]
        self.raw_config_data = [deque(maxlen=self.MAX_DATA_POINTS) for _ in range(12)]
        self.time_data = deque(maxlen=self.MAX_DATA_POINTS)
        
        # Initialize plot with 2 columns
        plt.ion()
        self.PLOT_ELEMENTS = len(self.joint_names)
        rows = (self.PLOT_ELEMENTS + 1) // 2
        self.fig, self.axs = plt.subplots(rows, 2, figsize=(15, 3*rows))
        plt.tight_layout()
        
        # Create lines for each element comparison
        self.command_lines = []
        self.config_lines = []
        
        for i in range(self.PLOT_ELEMENTS):
            row = i % rows
            col = i // rows
            
            # Get the axis for this subplot
            if rows > 1:
                ax = self.axs[row, col]
            else:
                ax = self.axs[col]
            
            # Plot command data
            cmd_line, = ax.plot([], [], 'b-', label=f'Cmd: {self.joint_names[i]}')
            # Plot config data
            cfg_line, = ax.plot([], [], 'r--', label=f'State: {self.joint_names[i]}')
            
            ax.set_ylabel('Value')
            ax.legend(loc='upper right')
            ax.grid(True)
            
            self.command_lines.append(cmd_line)
            self.config_lines.append(cfg_line)
        
        # Hide empty subplot if odd number of elements
        if self.PLOT_ELEMENTS % 2 != 0:
            if rows > 1:
                self.axs[-1, -1].axis('off')
            else:
                self.axs[-1].axis('off')
        
        # Set xlabel only for bottom plots
        if rows > 1:
            self.axs[-1, 0].set_xlabel('Time (s)')
            self.axs[-1, 1].set_xlabel('Time (s)')
        else:
            self.axs[0].set_xlabel('Time (s)')
            self.axs[1].set_xlabel('Time (s)')
        
        # Timer for plot updates
        self.timer = self.create_timer(0.05, self.update_plots)

    def command_callback(self, msg):
        if len(msg.data) == self.NUM_ELEMENTS:
            current_time = self.get_clock().now().nanoseconds * 1e-9
            self.time_data.append(current_time)
            
            # Store all elements after the first SKIP_ELEMENTS
            for i in range(self.SKIP_ELEMENTS, self.NUM_ELEMENTS):
                self.raw_command_data[i-self.SKIP_ELEMENTS].append(msg.data[i])

    def config_callback(self, msg):
        if len(msg.data) == self.NUM_ELEMENTS:
            # Store all elements after the first SKIP_ELEMENTS
            for i in range(self.SKIP_ELEMENTS, self.NUM_ELEMENTS):
                self.raw_config_data[i-self.SKIP_ELEMENTS].append(msg.data[i])

    def update_plots(self):
        try:
            if len(self.time_data) > 0:
                time_values = list(self.time_data)
                
                # Process each displayed joint
                for plot_idx in range(self.PLOT_ELEMENTS):
                    cmd_values = []
                    cfg_values = []
                    
                    # Special handling for arm sum
                    if plot_idx == 3:  # arm_sum position
                        for t in range(len(time_values)):
                            cmd_sum = 0.0
                            cfg_sum = 0.0
                            for arm_idx in self.ARM_JOINT_INDICES:
                                if t < len(self.raw_command_data[arm_idx]):
                                    cmd_sum += self.raw_command_data[arm_idx][t]
                                if t < len(self.raw_config_data[arm_idx]):
                                    cfg_sum += self.raw_config_data[arm_idx][t]
                            cmd_values.append(cmd_sum)
                            cfg_values.append(cfg_sum)
                    else:
                        # Map plot index to data index (skipping arm joints)
                        if plot_idx < 3:
                            data_idx = plot_idx
                        else:
                            data_idx = plot_idx + 3  # Because we combined 4 into 1
                        
                        cmd_values = list(self.raw_command_data[data_idx])
                        cfg_values = list(self.raw_config_data[data_idx])
                    
                    # Update plots
                    num_points = min(len(time_values), len(cmd_values), len(cfg_values))
                    if num_points > 0:
                        self.command_lines[plot_idx].set_data(
                            time_values[-num_points:],
                            cmd_values[-num_points:]
                        )
                        self.config_lines[plot_idx].set_data(
                            time_values[-num_points:],
                            cfg_values[-num_points:]
                        )
                    
                    # Rescale the subplot
                    row = plot_idx % ((self.PLOT_ELEMENTS + 1) // 2)
                    col = plot_idx // ((self.PLOT_ELEMENTS + 1) // 2)
                    
                    if (self.PLOT_ELEMENTS + 1) // 2 > 1:
                        self.axs[row, col].relim()
                        self.axs[row, col].autoscale_view(True, True, True)
                    else:
                        self.axs[col].relim()
                        self.axs[col].autoscale_view(True, True, True)
            
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception as e:
            self.get_logger().error(f"Plot update error: {str(e)}")

def main(args=None):
    rclpy.init(args=args)
    node = DataComparisonPlotter()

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