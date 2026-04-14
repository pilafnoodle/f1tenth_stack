#!/usr/bin/env python3
"""
Actor Node

ROS2 node that uses the trained actor model for autonomous driving.
Similar to expert.py but uses the learned policy instead of heuristics.

Usage:
    ros2 run ground_truth actor.py
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
import numpy as np
import os

# Import the actor class
from actor.actor_model import Actor


class ActorNode(Node):
    def __init__(self):
        super().__init__('actor_node')
        
        # Parameters
        self.declare_parameter('actor_model_path', 
                              '/home/f1tenth/f1tenth_ws/src/actor/actor/actor_model.pth')
        self.declare_parameter('autoencoder_path', 
                              '/home/f1tenth/f1tenth_ws/src/actor/actor/lidar_autoencoder_16D.pth')
        self.declare_parameter('max_steering', 0.4)
        self.declare_parameter('max_speed', 3.5)
        self.declare_parameter('min_speed', 0.4)
        
        actor_model_path = self.get_parameter('actor_model_path').value
        autoencoder_path = self.get_parameter('autoencoder_path').value
        self.max_steering = self.get_parameter('max_steering').value
        self.max_speed = self.get_parameter('max_speed').value
        self.min_speed = self.get_parameter('min_speed').value
        
        # Check if model files exist
        if not os.path.exists(actor_model_path):
            self.get_logger().error(f"Actor model not found: {actor_model_path}")
            self.get_logger().error("Please train the actor model first using train_actor.py")
            raise FileNotFoundError(f"Actor model not found: {actor_model_path}")
        
        if not os.path.exists(autoencoder_path):
            self.get_logger().error(f"Autoencoder not found: {autoencoder_path}")
            self.get_logger().error("Please train the autoencoder first using train_autoencoder.py")
            raise FileNotFoundError(f"Autoencoder not found: {autoencoder_path}")
        
        # Load actor model
        try:
            self.actor = Actor(actor_model_path, autoencoder_path)
            self.get_logger().info(f"✓ Actor model loaded successfully")
            self.get_logger().info(f"  - Sequence length: {self.actor.sequence_length} timesteps")
            self.get_logger().info(f"  - Lidar compression: 1080D -> {self.actor.lidar_dim}D")
            self.get_logger().info(f"  - Device: {self.actor.device}")
        except Exception as e:
            self.get_logger().error(f"Failed to load actor: {e}")
            raise
        
        # Statistics
        self.prediction_count = 0
        self.warmup_phase = True
        
        # ROS interface
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )
        
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped,
            '/drive',
            10
        )
        
        self.get_logger().info("Actor node started - using learned policy")
    
    def scan_callback(self, scan_msg):
        """Process lidar scan and publish drive command"""
        
        # Convert scan to numpy array
        ranges = np.array(scan_msg.ranges)
        
        # Add observation to actor's buffer
        self.actor.add_observation(ranges)
        
        # Wait for buffer to fill with enough observations
        if not self.actor.is_ready():
            if self.warmup_phase:
                buffer_state = self.actor.get_buffer_state()
                self.get_logger().info(
                    f"Warming up... {buffer_state['buffer_size']}/{buffer_state['max_size']} observations collected"
                )
            return
        
        # Mark warmup as complete
        if self.warmup_phase:
            self.warmup_phase = False
            self.get_logger().info("✓ Warmup complete - starting autonomous driving!")
        
        # Predict action using the actor model
        try:
            steering, speed = self.actor.predict()
        except Exception as e:
            self.get_logger().error(f"Prediction failed: {e}")
            return
        
        # Apply safety limits (same as expert)
        steering = np.clip(steering, -self.max_steering, self.max_steering)
        speed = np.clip(speed, self.min_speed, self.max_speed)
        
        # Publish drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(steering)
        drive_msg.drive.speed = float(speed)
        self.drive_pub.publish(drive_msg)
        
        # Log statistics periodically
        self.prediction_count += 1
        if self.prediction_count % 100 == 0:
            self.get_logger().info(
                f"Predictions: {self.prediction_count} | "
                f"Steering: {steering:.3f} rad ({np.degrees(steering):.1f}°) | "
                f"Speed: {speed:.2f} m/s"
            )
    
    def destroy_node(self):
        """Print statistics on shutdown"""
        self.get_logger().info(f"🏁 Node shutting down. Total predictions: {self.prediction_count}")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ActorNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
