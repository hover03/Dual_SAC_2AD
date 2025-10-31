
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), './gym_carla_env'))
import gym_carla_env.gym_carla
import gym
import numpy as np
# import cv2

def main() -> None:
    # Instantiate the environment
    envids = [spec.id for spec in gym.envs.registry.all()]   
    # for envid in sorted(envids):    #打印输出可用的环境
        # print(envid)  
    env = gym.make('CarlaEnvContinuesNew-v0')      
    _ = env.reset()

    for _ in range(0,1000000):
        #env.render()
        action = np.array([1,0])
        state, reward, done, info = env.step(action)

        if done:
            _ = env.reset()

    env.destroy()
    env.close()


if __name__=="__main__":
    main()
