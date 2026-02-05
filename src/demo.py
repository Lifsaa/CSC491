"""
LunarLander-v3 Environment Demo
===============================
This script demonstrates the LunarLander-v3 environment from Gymnasium.
(Note: LunarLander-v2 was deprecated in Gymnasium 1.0+, v3 is the current version)

Controls (when in human mode):
- Left/Right arrows: Fire left/right engine
- Up arrow: Fire main engine
- Nothing: Coast

The goal is to land the lunar module between the flags on the landing pad.
"""

import gymnasium as gym


def run_random_agent(episodes=5, render=True):
    """Run random actions in LunarLander-v3."""
    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    
    print("LunarLander-v3 Environment Info:")
    print(f"  Action Space: {env.action_space}")
    print(f"  Observation Space: {env.observation_space}")
    print("\nActions: 0=Nothing, 1=Left Engine, 2=Main Engine, 3=Right Engine")
    print("\nObservation: [x, y, vx, vy, angle, angular_vel, left_leg_contact, right_leg_contact]")
    print("-" * 60)
    
    for episode in range(episodes):
        observation, info = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            # Random action - replace with your RL agent later
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        
        print(f"Episode {episode + 1}: Steps={steps}, Total Reward={total_reward:.2f}")
    
    env.close()
    print("\nDone! Environment closed.")


if __name__ == "__main__":
    print("Starting LunarLander-v3 with random agent...\n")
    run_random_agent(episodes=3, render=True)
