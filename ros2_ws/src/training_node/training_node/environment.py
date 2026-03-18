import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_srvs.srv import Empty
import numpy as np
import math
import time

class DRLRobotEnv(Node):
    def __init__(self):
        super().__init__('drl_robot_env')

        # Publishers, Subscribers, Services
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        
        self.reset_sim_client = self.create_client(Empty, '/reset_simulation')

        self.scan_data = None
        self.odom_data = None
        
        # RL Parameters
        self.lidar_dim = 24
        
        # Select a random goal
        self.set_new_goal()
        
        self.max_range = 3.5
        self.collision_dist = 0.2
        self.goal_dist = 0.3

        self.get_logger().info("DRL Environment Node Initialized")
        
    def set_new_goal(self):
        goals = [(2.0, 2.0), (-2.0, -2.0), (3.0, -3.0), (-3.0, 3.0)]
        g = goals[np.random.randint(len(goals))]
        self.goal_x = g[0]
        self.goal_y = g[1]

    def scan_callback(self, msg):
        self.scan_data = msg.ranges

    def odom_callback(self, msg):
        self.odom_data = msg.pose.pose

    def get_state(self):
        # Wait for data
        while self.scan_data is None or self.odom_data is None:
            rclpy.spin_once(self)
            time.sleep(0.01)

        # 1. Downsample LiDAR
        raw_scan = np.array(self.scan_data)
        raw_scan[np.isinf(raw_scan)] = self.max_range
        raw_scan[np.isnan(raw_scan)] = self.max_range
        
        if len(raw_scan) > self.lidar_dim:
            splits = np.array_split(raw_scan, self.lidar_dim)
            min_scan = np.array([np.min(split) for split in splits])
        else:
            min_scan = np.ones(self.lidar_dim) * self.max_range
            
        lidar_state = min_scan / self.max_range
        min_obstacle_dist = np.min(min_scan)

        # 2. Parse Odometry
        robot_x = self.odom_data.position.x
        robot_y = self.odom_data.position.y
        
        q = self.odom_data.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        # 3. Compute target info
        dist_to_goal = math.hypot(self.goal_x - robot_x, self.goal_y - robot_y)
        angle_to_goal = math.atan2(self.goal_y - robot_y, self.goal_x - robot_x) - yaw
        
        # Normalize angle to [-pi, pi]
        while angle_to_goal > math.pi:
            angle_to_goal -= 2 * math.pi
        while angle_to_goal < -math.pi:
            angle_to_goal += 2 * math.pi

        state = np.concatenate([lidar_state, [dist_to_goal / 10.0, angle_to_goal / math.pi]])
        return state, dist_to_goal, min_obstacle_dist

    def step(self, action):
        # Execute action (assuming [linear_vel, angular_vel])
        twist = Twist()
        twist.linear.x = float(action[0])
        twist.angular.z = float(action[1])
        self.cmd_vel_pub.publish(twist)

        # Let the simulation run for a short step
        time.sleep(0.1)
        rclpy.spin_once(self)

        # Observe next state
        next_state, dist_to_goal, min_obstacle_dist = self.get_state()

        reward = 0
        done = False

        if dist_to_goal < self.goal_dist:
            reward = 100.0
            done = True
        elif min_obstacle_dist < self.collision_dist:
            reward = -100.0
            done = True
        else:
            reward = -0.1
            # Simple distance shaping reward
            if hasattr(self, 'prev_dist_to_goal'):
                if dist_to_goal < self.prev_dist_to_goal:
                    reward += 1.0 # getting closer
                else:
                    reward -= 1.0 # moving away
            self.prev_dist_to_goal = dist_to_goal

        return next_state, reward, done

    def reset(self):
        # Stop robot
        twist = Twist()
        self.cmd_vel_pub.publish(twist)
        time.sleep(0.1)
        
        self.set_new_goal()
        
        # Reset Gazebo simulation (Requires gazebo_ros_pkgs reset service available)
        if self.reset_sim_client.wait_for_service(timeout_sec=1.0):
            req = Empty.Request()
            self.reset_sim_client.call_async(req)
        
        # Give simulation time to reset and produce new data
        time.sleep(0.5)
        self.scan_data = None
        self.odom_data = None
        
        while rclpy.ok():
            rclpy.spin_once(self)
            if self.scan_data is not None and self.odom_data is not None:
                state, dist_to_goal, _ = self.get_state()
                self.prev_dist_to_goal = dist_to_goal
                break
            time.sleep(0.01)

        return state
