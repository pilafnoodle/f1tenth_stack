import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
import numpy as np
import math


class ExpertNode(Node):
    def __init__(self):
        super().__init__('expert_node')
        
        # Parameters
        self.min_distance = 0.1
        self.max_distance = 20.0
        self.max_steering = 0.4
        self.max_speed = 3.5  # Maximum speed on straights
        self.min_speed = 0.4   # Minimum speed in tight corners
        self.angle_window = math.radians(30.0)
        self.front_weight = 2.0
        self.reactive_distance = 1.5
        
        # Safety parameters
        self.safety_threshold = 0.15 # 15cm minimum distance from walls
        self.safety_margin = 0.60  # Start avoiding at 30cm
        self.collision_threshold = 0.10  # 10cm = collision detected
        
        # Speed scaling parameters
        self.speed_reference_distance = 5.0  # Distance at which we reach max speed
        
        # Speed adaptation parameters
        self.corner_speed_factor = 0.8  # Max speed reduction for corners
        self.steering_sensitivity = 0.9  # How much steering affects speed
        
        # Collision tracking
        self.collision_count = 0
        self.in_collision = False  # Track if currently in collision to avoid double counting
        
        # QoS profile matching urg_node's BEST_EFFORT publisher
        scan_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # ROS interface
        # /scan is published by urg_node (f1tenth_system bringup)
        # /drive is subscribed to by ackermann_mux → VESC (f1tenth_system bringup)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, scan_qos)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        
        self.get_logger().info("Expert node started with distance-proportional speed and collision counter")
    
    def get_closest_obstacle_info(self, scan_msg):
        """
        Returns (min_distance, angle_to_obstacle)
        """
        ranges = np.array(scan_msg.ranges)
        ranges = np.nan_to_num(ranges, nan=float('inf'), posinf=float('inf'), neginf=float('inf'))
        
        min_dist = np.min(ranges)
        min_idx = np.argmin(ranges)
        angle = scan_msg.angle_min + min_idx * scan_msg.angle_increment
        
        return min_dist, angle
    
    def check_collision(self, min_dist):
        """
        Check for collision and update counter.
        Only counts once per collision event (not every scan during collision).
        """
        if min_dist < self.collision_threshold:
            if not self.in_collision:
                # New collision detected
                self.collision_count += 1
                self.in_collision = True
                self.get_logger().error(
                    f"💥 COLLISION #{self.collision_count} DETECTED! Distance: {min_dist*100:.1f}cm"
                )
        else:
            # Clear enough space, reset collision flag
            if self.in_collision:
                self.get_logger().info(f"Cleared collision area. Total collisions: {self.collision_count}")
            self.in_collision = False
    
    def find_farthest_point(self, scan_msg):
        ranges = np.nan_to_num(np.array(scan_msg.ranges), nan=0.0, posinf=0.0, neginf=0.0)
        filtered_ranges = np.copy(ranges)
        filtered_ranges[(ranges < self.min_distance) | (ranges > self.max_distance)] = 0.0
        
        if np.max(filtered_ranges) == 0.0:
            return None, 0.0
        
        angles = np.linspace(scan_msg.angle_min, scan_msg.angle_max, len(scan_msg.ranges))
        front_factor = 1.0 + self.front_weight * np.cos(angles)**2
        weighted_ranges = filtered_ranges * front_factor
        
        smoothed_ranges = np.zeros_like(weighted_ranges)
        num_points = len(weighted_ranges)
        half_window = int(self.angle_window / scan_msg.angle_increment / 2)
        
        for i in range(num_points):
            window_indices = [(i + j) % num_points for j in range(-half_window, half_window + 1)]
            window_ranges = weighted_ranges[window_indices]
            valid_ranges = window_ranges[window_ranges > 0]
            if len(valid_ranges) > 0:
                smoothed_ranges[i] = np.mean(valid_ranges)
        
        max_idx = np.argmax(smoothed_ranges)
        return angles[max_idx], ranges[max_idx]
    
    def calculate_steering_angle(self, target_angle, distance, min_obstacle_dist, obstacle_angle):
        """
        Calculate steering with wall avoidance correction
        """
        dampening_factor = 0.6
        base_steering = target_angle * dampening_factor
        reactivity = max(0, 1.0 - (distance / self.reactive_distance))
        reactive_steering = base_steering * (1.0 + 0.7 * reactivity)
        
        # Add wall avoidance correction if too close
        if min_obstacle_dist < self.safety_margin:
            # Calculate avoidance strength (stronger as we get closer to threshold)
            avoidance_strength = 1.0 - ((min_obstacle_dist - self.safety_threshold) / 
                                       (self.safety_margin - self.safety_threshold))
            avoidance_strength = np.clip(avoidance_strength, 0.0, 1.0)
            
            # Steer away from obstacle (opposite direction)
            avoidance_steering = -np.sign(obstacle_angle) * self.max_steering * avoidance_strength
            
            # Blend normal steering with avoidance steering
            reactive_steering = (1.0 - avoidance_strength) * reactive_steering + avoidance_strength * avoidance_steering
        
        if abs(reactive_steering) > 0.1:
            turn_direction = 1.0 if reactive_steering > 0 else -1.0
            reactive_steering = turn_direction * max(0.12, abs(reactive_steering))
        
        return reactive_steering
    
    def adaptive_speed(self, steering_angle, distance):
        """
        Speed is proportional to the farthest distance ahead, capped at max_speed.
        Also reduced by steering angle.
        """
        # Base speed proportional to distance
        distance_factor = min(1.0, distance / self.speed_reference_distance)
        base_speed = distance_factor * self.max_speed

        # Reduce speed based on steering angle
        steering_factor = 1.0 - (abs(steering_angle) / self.max_steering) * self.steering_sensitivity
        
        # Apply steering reduction
        final_speed = base_speed * steering_factor
        
        # Ensure minimum speed
        final_speed = max(self.min_speed, final_speed)
        
        return final_speed
    
    def scan_callback(self, scan_msg):
        # Get closest obstacle info
        min_dist, obstacle_angle = self.get_closest_obstacle_info(scan_msg)
        
        # Check for collisions
        self.check_collision(min_dist)
        
        # Normal operation - find farthest point
        target_angle, max_distance = self.find_farthest_point(scan_msg)
        
        if target_angle is None:
            return
        
        # Calculate steering with wall avoidance
        steering = self.calculate_steering_angle(target_angle, max_distance, min_dist, obstacle_angle)
        steering = np.clip(steering, -self.max_steering, self.max_steering)
        
        # Calculate speed proportional to distance
        speed = self.adaptive_speed(steering, max_distance) / 1.5
        
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(steering)
        drive_msg.drive.speed = float(speed)
        self.drive_pub.publish(drive_msg)
    
    def destroy_node(self):
        """Print final collision count when node shuts down"""
        self.get_logger().info(f"🏁 Node shutting down. Total collisions: {self.collision_count}")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ExpertNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()