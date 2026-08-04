from gym.envs.registration import register


register(id='CarlaEnvDiscreteNew-v0',
    entry_point='gym_carla.envs:CarlaEnvDiscreteNew')

register(id='CarlaEnvContinuesFront-v0',
    entry_point='gym_carla.envs:CarlaEnvContinuesNew_front')

register(id='CarlaEnvContinuesAdjacent-v0',
    entry_point='gym_carla.envs:CarlaEnvContinues_adjacent')

register(id='CarlaEnvContinuesNew-v0',
    entry_point='gym_carla.envs:CarlaEnvContinuesNew')
'''
OpenAI Gym环境中注册自定义环境的
id参数指定了环境的唯一标识符，这里是'CarlaEnvDiscreteNew-v0'。
entry_point参数指定了环境的入口点，即Python模块和类的定义位置。这里指向的是'gym_carla.envs:CarlaEnvDiscreteNew'，意味着这个环境定义在gym_carla包的envs模块中的CarlaEnvDiscreteNew类。

'''