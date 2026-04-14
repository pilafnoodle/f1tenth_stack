#!/usr/bin/env python3
"""
rl_env_node.py  —  ROS2 Environment Bridge Node

This node acts as the "gym environment" for the PPO trainer.
It sits between the simulator and the external trainer script,
and communicates over ROS2 topics.

  Subscribes:
    /scan                    LaserScan           – raw lidar (1080 beams)
    /ego_racecar/odom        Odometry            – position + velocity
    /rl/action               Float32MultiArray   – [steering, speed] from trainer

  Publishes:
    /drive                   AckermannDriveStamped  – commands to simulator
    /rl/observation          Float32MultiArray      – lidar scan + speed
    /rl/reward               Float32                – step reward
    /rl/done                 Bool                   – episode terminal flag
    /rl/episode_info         String                 – JSON episode summary
    /initialpose             PoseWithCovarianceStamped – resets car pose

Crash detection:
    Minimum LiDAR range below CRASH_THRESHOLD triggers a crash.

Lap detection:
    The car's (x, y) is compared against the start position.
    When it returns within LAP_RADIUS metres a lap is counted.
    Lap-time reward / penalty is applied at that moment.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import Float32, Bool, String
from std_msgs.msg import Float32MultiArray

import numpy as np
import time
import json
import math


# ── Tunable constants ─────────────────────────────────────────────────────────

CRASH_THRESHOLD   = 0.40    # metres – min lidar range before crash
LAP_RADIUS        = 1.2     # metres – how close to start = lap complete
LAP_ENTRY_BUFFER  = 20.0    # metres – must travel this far before lap detection re-arms
                             # IMPORTANT: set this to ~half the track length so a lap
                             # can only be counted after genuinely traversing the circuit

# Minimum steps before a lap can be counted (additional safety against false laps)
LAP_MIN_STEPS     = 200     # at 20Hz action rate, this is ~10 seconds minimum lap time

# Reward coefficients
R_SPEED_SCALE     = 0.05    # reward per (m/s) per step
R_CRASH_PENALTY   = -20.0   # one-shot penalty on collision
R_LAP_IMPROVE     = 15.0    # bonus  if lap time improves
R_LAP_REGRESS     = -8.0    # penalty if lap time is worse
R_LAP_FIRST       = 5.0     # bonus for completing first lap (no reference yet)
R_STEP_ALIVE      = 0.005   # small per-step survival reward

# Progress reward: reward car for moving around the track even without a full lap.
# Uses a simple odometer — total distance travelled this episode.
# Helps bootstrap learning before first lap is completed.
R_PROGRESS_SCALE  = 0.01    # reward per metre travelled

# Reset pose  — adjust to match your map's start position
RESET_X     =  0.0
RESET_Y     =  0.0
RESET_Z     =  0.0
RESET_YAW   =  0.0          # radians  (heading at start line)

MAX_EPISODE_STEPS = 100000     # hard cutoff to avoid infinite episodes


# ── Helpers ───────────────────────────────────────────────────────────────────

def yaw_to_quaternion(yaw: float):
    """Convert scalar yaw (rad) to (x, y, z, w) quaternion."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


# ── Node ──────────────────────────────────────────────────────────────────────

class RLEnvNode(Node):

    def __init__(self):
        super().__init__('rl_env_node')

        # ── State ────────────────────────────────────────────────────────────
        self.latest_scan     : np.ndarray = np.zeros(1080, dtype=np.float32)
        self.latest_speed    : float      = 0.0
        self.latest_x        : float      = RESET_X
        self.latest_y        : float      = RESET_Y

        self.episode_steps   : int   = 0
        self.episode_reward  : float = 0.0
        self.step_reward     : float = 0.0
        self.done            : bool  = False
        self.crashed         : bool  = False

        self.scan_ready      : bool  = False
        self.odom_ready      : bool  = False

        # Cooldown after reset — crash detection disabled briefly to allow
        # the sim to teleport the car before we start listening for crashes
        self.reset_cooldown     : float = 0.0
        self.RESET_COOLDOWN_SEC : float = 1.0   # seconds to ignore after reset

        # Odometer — total distance driven this episode (for progress reward)
        self.prev_x          : float = RESET_X
        self.prev_y          : float = RESET_Y
        self.episode_dist    : float = 0.0

        # Lap tracking
        self.best_lap_time   : float = None   # seconds – best so far
        self.lap_start_time  : float = None
        self.lap_count       : int   = 0
        self.away_from_start : bool  = False  # re-arm flag
        self.steps_since_lap_start : int = 0  # guard against false laps

        # ── QoS ──────────────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        # ── Subscribers ──────────────────────────────────────────────────────
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self._scan_cb, sensor_qos)

        self.odom_sub = self.create_subscription(
            Odometry, '/ego_racecar/odom', self._odom_cb, 10)

        self.action_sub = self.create_subscription(
            Float32MultiArray, '/rl/action', self._action_cb, 10)

        # ── Publishers ───────────────────────────────────────────────────────
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, '/drive', 10)

        self.obs_pub = self.create_publisher(
            Float32MultiArray, '/rl/observation', 10)

        self.reward_pub = self.create_publisher(
            Float32, '/rl/reward', 10)

        self.done_pub = self.create_publisher(
            Bool, '/rl/done', 10)

        self.info_pub = self.create_publisher(
            String, '/rl/episode_info', 10)

        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/initialpose', 10)

        # ── Publish observations at fixed rate ───────────────────────────────
        self.obs_timer = self.create_timer(0.05, self._publish_observation)  # 20 Hz

        self.get_logger().info("RL Environment Node ready.")
        self.get_logger().info(
            f"  Crash threshold : {CRASH_THRESHOLD} m")
        self.get_logger().info(
            f"  Lap radius      : {LAP_RADIUS} m")
        self.get_logger().info(
            f"  Reset pose      : ({RESET_X}, {RESET_Y}) yaw={RESET_YAW} rad")

    # ── Sensor callbacks ─────────────────────────────────────────────────────

    def _scan_cb(self, msg: LaserScan):
        ranges = np.array(msg.ranges, dtype=np.float32)
        # Replace inf/nan with max range
        ranges = np.where(np.isfinite(ranges), ranges, msg.range_max)
        self.latest_scan = ranges
        self.scan_ready  = True

        if not self.done:
            self._check_crash(ranges)

    def _odom_cb(self, msg: Odometry):
        new_x = msg.pose.pose.position.x
        new_y = msg.pose.pose.position.y
        vx    = msg.twist.twist.linear.x
        vy    = msg.twist.twist.linear.y

        # Accumulate driven distance for progress reward (ignore teleport jumps)
        step_dist = math.sqrt((new_x - self.prev_x)**2 + (new_y - self.prev_y)**2)
        if step_dist < 1.0:
            self.episode_dist += step_dist

        self.prev_x       = new_x
        self.prev_y       = new_y
        self.latest_x     = new_x
        self.latest_y     = new_y
        self.latest_speed = math.sqrt(vx**2 + vy**2)
        self.odom_ready   = True

        if not self.done:
            self._check_lap()

    def straightness(self, ranges: np.ndarray):
        # 1080 beams / 360 degrees = 3 beams per degree
        beams_per_degree = 4
        forward_ray_index = 540 # cuz theres 1080/2
        window_size = 10 * beams_per_degree 
        
        lower_bound = int(forward_ray_index - (window_size / 2))
        upper_bound = int(forward_ray_index + (window_size / 2))

        # Slice the array and handle infinity/NaN values
        # We assume 30.0 meters is the max reliable range of the sensor
        slice_data = ranges[lower_bound:upper_bound]
        clean_slice = np.nan_to_num(slice_data, nan=30.0, posinf=30.0)
        
        average_forward_distance = np.mean(clean_slice)

        return average_forward_distance / 30.0
    # ── Action callback ──────────────────────────────────────────────────────

    def _action_cb(self, msg: Float32MultiArray):
        """Receive [steering, speed] from trainer and forward to /drive."""
        if self.done or len(msg.data) < 2:
            return

        steering = float(msg.data[0])
        speed    = float(msg.data[1])

        straightness_value = self.straightness(self.latest_scan)
        speed_reward = R_SPEED_SCALE * self.latest_speed * (1+straightness_value *3) #5 is a multiplier contsant
        # Step reward: speed reward + distance progress + alive bonus
        step_dist_reward = R_PROGRESS_SCALE * math.sqrt(
            (self.latest_x - self.prev_x)**2 + (self.latest_y - self.prev_y)**2
        )
        self.step_reward = (
            # R_SPEED_SCALE * self.latest_speed
            + step_dist_reward
            + R_STEP_ALIVE + speed_reward

        )
        self.episode_reward  += self.step_reward
        self.episode_steps   += 1

        # Send drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp    = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = steering
        drive_msg.drive.speed          = speed
        self.drive_pub.publish(drive_msg)

        # Publish step reward
        r_msg      = Float32()
        r_msg.data = self.step_reward
        self.reward_pub.publish(r_msg)

        # Hard-step-limit termination
        if self.episode_steps >= MAX_EPISODE_STEPS:
            self.get_logger().info(
                f"Episode ended: max steps ({MAX_EPISODE_STEPS}) reached.")
            self._end_episode(reason="timeout")

    # ── Observation publisher ────────────────────────────────────────────────

    def _publish_observation(self):
        """Publish [scan(1080), speed(1)] as Float32MultiArray at 20 Hz."""
        if not (self.scan_ready and self.odom_ready):
            return

        obs_data = np.append(self.latest_scan, self.latest_speed).tolist()
        obs_msg  = Float32MultiArray()
        obs_msg.data = obs_data
        self.obs_pub.publish(obs_msg)

        # Also publish done flag every tick so trainer never misses it
        done_msg      = Bool()
        done_msg.data = self.done
        self.done_pub.publish(done_msg)

    # ── Crash detection ──────────────────────────────────────────────────────

    def _check_crash(self, ranges: np.ndarray):
        # Ignore crashes during cooldown period after a reset
        if time.time() < self.reset_cooldown:
            return

        if ranges.min() < CRASH_THRESHOLD:
            self.crashed = True
            self.get_logger().warn(
                f"CRASH detected! Min range: {ranges.min():.3f} m")

            # Apply crash penalty immediately
            crash_reward      = Float32()
            crash_reward.data = R_CRASH_PENALTY
            self.reward_pub.publish(crash_reward)
            self.episode_reward += R_CRASH_PENALTY

            self._end_episode(reason="crash")

    # ── Lap detection ────────────────────────────────────────────────────────

    def _check_lap(self):
        dist_from_start = math.sqrt(
            (self.latest_x - RESET_X)**2 +
            (self.latest_y - RESET_Y)**2
        )

        self.steps_since_lap_start += 1

        # Re-arm: only once the car has genuinely left the start zone
        if dist_from_start > LAP_ENTRY_BUFFER:
            self.away_from_start = True

        # Detect lap completion — requires BOTH spatial and minimum step guards
        if (self.away_from_start
                and dist_from_start < LAP_RADIUS
                and self.steps_since_lap_start >= LAP_MIN_STEPS):
            self.away_from_start       = False
            self.steps_since_lap_start = 0
            self._complete_lap()

    def _complete_lap(self):
        now = time.time()

        # lap_start_time is set on reset; always valid
        lap_time = now - self.lap_start_time

        # Sanity check: reject impossibly fast laps (< 5 seconds)
        if lap_time < 5.0:
            self.get_logger().warn(
                f"Ignoring suspicious lap time of {lap_time:.3f}s — "
                f"check RESET_X/Y and LAP_ENTRY_BUFFER settings."
            )
            self.lap_start_time = now   # reset timer without counting the lap
            return

        self.lap_count      += 1
        self.lap_start_time  = now

        self.get_logger().info(
            f"🏁 Lap {self.lap_count} completed in {lap_time:.2f}s"
        )

        # Lap time reward
        if self.best_lap_time is None:
            lap_reward = R_LAP_FIRST
            self.get_logger().info(
                f"  First lap! Bonus: +{R_LAP_FIRST}")
        elif lap_time < self.best_lap_time:
            improvement = self.best_lap_time - lap_time
            lap_reward  = R_LAP_IMPROVE * (1.0 + improvement / self.best_lap_time)
            self.get_logger().info(
                f"  Lap improved by {improvement:.2f}s! Reward: +{lap_reward:.2f}")
        else:
            regression = lap_time - self.best_lap_time
            lap_reward = R_LAP_REGRESS * (1.0 + regression / self.best_lap_time)
            self.get_logger().info(
                f"  Lap regressed by {regression:.2f}s. Penalty: {lap_reward:.2f}")

        if self.best_lap_time is None or lap_time < self.best_lap_time:
            self.best_lap_time = lap_time

        # Publish lap reward
        r_msg      = Float32()
        r_msg.data = float(lap_reward)
        self.reward_pub.publish(r_msg)
        self.episode_reward += lap_reward

    # ── Episode management ───────────────────────────────────────────────────

    def _end_episode(self, reason: str = "unknown"):
        """Mark episode as done and publish summary."""
        self.done = True

        # Stop the car
        stop_msg = AckermannDriveStamped()
        stop_msg.header.stamp    = self.get_clock().now().to_msg()
        stop_msg.header.frame_id = 'base_link'
        stop_msg.drive.speed          = 0.0
        stop_msg.drive.steering_angle = 0.0
        self.drive_pub.publish(stop_msg)

        # Publish done
        done_msg      = Bool()
        done_msg.data = True
        self.done_pub.publish(done_msg)

        # Publish episode summary JSON
        info = {
            "reason"         : reason,
            "steps"          : self.episode_steps,
            "total_reward"   : round(self.episode_reward, 3),
            "laps_completed" : self.lap_count,
            "best_lap_time"  : round(self.best_lap_time, 2) if self.best_lap_time else None,
        }
        info_msg      = String()
        info_msg.data = json.dumps(info)
        self.info_pub.publish(info_msg)

        self.get_logger().info(
            f"Episode done [{reason}] | Steps={self.episode_steps} | "
            f"Reward={self.episode_reward:.2f} | Laps={self.lap_count}"
        )

    def reset_episode(self):
        """
        Reset all episode state and teleport car back to start.
        Called by the trainer via the /rl/reset topic.
        """
        self.episode_steps         = 0
        self.episode_reward        = 0.0
        self.step_reward           = 0.0
        self.done                  = False
        self.crashed               = False
        self.lap_count             = 0
        self.reset_cooldown        = time.time() + self.RESET_COOLDOWN_SEC
        self.away_from_start       = False
        self.steps_since_lap_start = 0
        self.episode_dist          = 0.0
        self.prev_x                = RESET_X
        self.prev_y                = RESET_Y
        self.lap_start_time        = time.time()
        self.reset_cooldown        = time.time() + self.RESET_COOLDOWN_SEC

        # Teleport car to start
        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp    = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'map'

        pose_msg.pose.pose.position.x = RESET_X
        pose_msg.pose.pose.position.y = RESET_Y
        pose_msg.pose.pose.position.z = RESET_Z

        qx, qy, qz, qw = yaw_to_quaternion(RESET_YAW)
        pose_msg.pose.pose.orientation.x = qx
        pose_msg.pose.pose.orientation.y = qy
        pose_msg.pose.pose.orientation.z = qz
        pose_msg.pose.pose.orientation.w = qw

        self.pose_pub.publish(pose_msg)
        self.get_logger().info("Episode reset — car teleported to start.")


def main(args=None):
    rclpy.init(args=args)
    node = RLEnvNode()

    # Subscribe to reset signal from trainer
    from std_msgs.msg import Empty

    def _reset_cb(msg):
        node.reset_episode()

    node.reset_sub = node.create_subscription(
        Empty, '/rl/reset', _reset_cb, 10)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()