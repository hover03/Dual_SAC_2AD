from ppo import PPO, PPOLag
import sys
# print(sys.path)
import gym
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../gym_carla_env'))  
from gym_carla_env import gym_carla #注册自定义环境

env = gym.make('CarlaEnvContinuesNew-v0')
model = PPOLag(env=env, use_tb=True,cost_limit = 0,total_steps=800000)
model.learn(max_step_len=200)


# tensorboard --logdir="/home/qiu/graduate/projects/pedestrian_DQN_senior/PPOruns/PPOLag_lowLR_OrderEnforcing_10_31_2025_13_13" 