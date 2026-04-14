#!/usr/bin/env python3
"""
ppo_actor_node.py  —  Inference / Deployment Node

Uses the trained PPO ActorCritic model to drive the F1Tenth car autonomously.
Drop-in replacement for actor.py — no training, just inference.

Usage:
    ros2 run <your_pkg> ppo_actor_node.py \
        --ros-args -p model_path:=ppo_f1tenth.pth
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped

import numpy as np
import torch
import os
from nav_msgs.msg import Odometry
import csv, time, math

from ppo_driver.ppo_model import ActorCritic

LIDAR_DIM = 1080


class PPOActorNode(Node):

    def __init__(self):
        super().__init__('ppo_actor_node')

        self.declare_parameter('model_path',   'ppo_f1tenth_straightness_reward.pth')
        self.declare_parameter('deterministic', True)
        self.declare_parameter('max_steering',  0.4)
        # self.declare_parameter('max_speed',     3.5)
        self.declare_parameter('max_speed', 1.5)
        self.declare_parameter('min_speed',     0.5)

        model_path   = self.get_parameter('model_path').value
        self.det     = self.get_parameter('deterministic').value
        self.max_steer = self.get_parameter('max_steering').value
        self.max_spd   = self.get_parameter('max_speed').value
        self.min_spd   = self.get_parameter('min_speed').value

        if not os.path.exists(model_path):
            self.get_logger().error(f"Model not found: {model_path}")
            raise FileNotFoundError(model_path)

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model  = ActorCritic(lidar_dim=LIDAR_DIM).to(self.device)
        self.model.load(model_path, self.device)
        self.model.eval()

        sensor_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        self.scan_sub  = self.create_subscription(
            LaserScan, '/scan', self._scan_cb, sensor_qos)

        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, '/drive', 10)

        self.step_count = 0
        self.get_logger().info(
            f"PPO Actor Node ready | model={model_path} | "
            f"deterministic={self.det} | device={self.device}"
        )
        self.log_file = open('run_log.csv', 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow(['time', 'distance', 'speed', 'steering'])
        self.start_time = time.time()
        self.total_dist = 0.0
        self.prev_x = None
        self.prev_y = None

        self.odom_sub = self.create_subscription(
            Odometry, '/ego_racecar/odom', self._odom_cb, 10)

        self.max_steer_rate = 0.25  
        self.prev_steer = 0.0

    def _odom_cb(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self.prev_x is not None:
            step = math.sqrt((x-self.prev_x)**2 + (y-self.prev_y)**2)
            if step < 1.0:
                self.total_dist += step
        self.prev_x, self.prev_y = x, y 
        self.csv_writer.writerow([       
            round(time.time() - self.start_time, 3),
            round(x, 3),                
            round(y, 3)             
        ])

    def _scan_cb(self, msg: LaserScan):
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges = ranges[:1080]
        ranges = np.where(np.isfinite(ranges), ranges, msg.range_max)

        steering, speed, value = self.model.predict(ranges, deterministic=self.det)

        # Rate-limit steering
        steer_diff = steering - self.prev_steer
        steer_diff = np.clip(steer_diff, -self.max_steer_rate, self.max_steer_rate)
        steering = self.prev_steer + steer_diff
        self.prev_steer = steering

        # Safety clamp
        steering = float(np.clip(steering, -self.max_steer, self.max_steer))
        speed    = float(np.clip(speed,    self.min_spd,    self.max_spd))

        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp    = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = steering
        drive_msg.drive.speed          = speed
        self.drive_pub.publish(drive_msg)

        self.step_count += 1
        if self.step_count % 200 == 0:
            self.get_logger().info(
                f"Step {self.step_count} | "
                f"steer={np.degrees(steering):.1f}° | "
                f"speed={speed:.2f} m/s | value={value:.3f}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = PPOActorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
