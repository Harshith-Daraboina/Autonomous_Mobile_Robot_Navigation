# DRL Robot Navigation with ROS 2 and Gazebo

This project trains a TurtleBot3 robot to navigate to a goal while observing LiDAR data and avoiding obstacles using Deep Reinforcement Learning (DQN, DDPG, TD3).

## Prerequisites
- Docker & Docker Compose (Recommended)
- OR ROS 2 Humble + Gazebo + PyTorch

## Running with Docker

1. **Build the Container**
   ```bash
   docker-compose build
   ```
2. **Launch the Container**
   Ensure your X11 server allows local connections if you want to see the Gazebo GUI:
   ```bash
   xhost +local:root
   docker-compose up -d
   ```
3. **Enter the Container**
   ```bash
   docker exec -it drl_robot_env bash
   ```

## Compiling the ROS 2 Workspace
Inside the container (or your local text environment):
```bash
cd /ros2_ws
colcon build --symlink-install
source install/setup.bash
```

## Running the Simulation and Training

**Terminal 1: Launch Gazebo**
```bash
source /ros2_ws/install/setup.bash
ros2 launch robot_env drl_env.launch.py
```

**Terminal 2: Start the Training Loop**
```bash
source /ros2_ws/install/setup.bash
ros2 run training_node train_agent
```

**Terminal 3: Monitor Training Metrics**
```bash
tensorboard --logdir /logs/td3_training
```

## Project Structure
- `ros2_ws/src/robot_env`: Gazebo worlds, obstacle layouts, and TurtleBot launch files.
- `ros2_ws/src/drl_agent`: PyTorch network models (Actor/Critic) for DQN, DDPG, and TD3.
- `ros2_ws/src/training_node`: Custom ROS2 environment that interfaces with Gazebo and applies RL logic.
