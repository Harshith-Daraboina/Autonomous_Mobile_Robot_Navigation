import os
import rclpy
import torch
import numpy as np
from threading import Thread
from torch.utils.tensorboard import SummaryWriter

from training_node.environment import DRLRobotEnv
from drl_agent.td3 import TD3
from drl_agent.replay_buffer import ReplayBuffer

def main(args=None):
    rclpy.init(args=args)
    env = DRLRobotEnv()

    # Run ROS 2 node in a separate thread so it doesn't block the RL loop
    spin_thread = Thread(target=rclpy.spin, args=(env,), daemon=True)
    spin_thread.start()

    state_dim = env.lidar_dim + 2 # 24 lidar + dist + angle
    action_dim = 2 # continuous [v, w]
    max_action = 1.0

    kwargs = {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "max_action": max_action,
        "discount": 0.99,
        "tau": 0.005,
        "policy_noise": 0.2,
        "noise_clip": 0.5,
        "policy_freq": 2
    }

    policy = TD3(**kwargs)
    replay_buffer = ReplayBuffer(state_dim, action_dim, max_size=1e5)
    
    # Tensorboard logger
    log_dir = "/home/hithx/Documents/h2f_ps/logs/td3_training"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    max_episodes = 500
    max_steps = 1000
    batch_size = 256
    start_timesteps = 10e3 # Use random actions initially

    total_timesteps = 0
    ep_reward = 0
    episode_num = 0

    state = env.reset()

    env.get_logger().info("Starting Training Loop...")

    for ep in range(max_episodes):
        state = env.reset()
        ep_reward = 0
        ep_timesteps = 0
        done = False

        while not done and ep_timesteps < max_steps:
            ep_timesteps += 1
            total_timesteps += 1

            if total_timesteps < start_timesteps:
                # Random continuous action [v, w]
                # v in [0, 1], w in [-1, 1]
                v = np.random.uniform(0, 1)
                w = np.random.uniform(-1, 1)
                action = np.array([v, w])
            else:
                action = policy.select_action(np.array(state))
                # Add exploration noise
                action = (action + np.random.normal(0, max_action * 0.1, size=action_dim)).clip(-max_action, max_action)
                
                # Network outputs abstract continuous value; map linearly
                action[0] = np.clip(action[0], 0.0, 1.0) # Forward only for linear x

            # Perform action
            next_state, reward, done = env.step(action)
            ep_reward += reward

            # Store data in replay buffer
            replay_buffer.add(state, action, reward, next_state, float(done))

            state = next_state

            # Train agent after collecting sufficient data
            if total_timesteps >= start_timesteps:
                policy.train(replay_buffer, batch_size)

        env.get_logger().info(f"Episode: {ep+1} | Reward: {ep_reward:.2f} | Steps: {ep_timesteps} | Timesteps: {total_timesteps}")
        writer.add_scalar("Reward/Episode", ep_reward, ep)
        writer.add_scalar("Steps/Episode", ep_timesteps, ep)

        if (ep + 1) % 50 == 0:
            os.makedirs("/home/hithx/Documents/h2f_ps/models", exist_ok=True)
            policy.save(f"/home/hithx/Documents/h2f_ps/models/td3_ep{ep+1}")

    env.get_logger().info("Training complete.")
    writer.close()
    
    # Properly shutdown
    try:
        env.destroy_node()
        rclpy.shutdown()
        spin_thread.join()
    except Exception:
        pass

if __name__ == '__main__':
    main()
