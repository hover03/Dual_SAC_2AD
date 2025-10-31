
import numpy as np
import gym
from collections import deque
import torch
from torch.utils.tensorboard import SummaryWriter
import argparse
import sys
import os
from SAC_files.files.Agent import Agent
from SAC_files.files.Agent_RiskAware import Agent_RiskAware
sys.path.append(os.path.join(os.path.dirname(__file__), './gym_carla_env'))  # 用于找到gym_carla路径
from gym_carla_env import gym_carla  #注册自定义环境


def evaluate( eval_runs=1000, capture=False, render=False):
    """
    evaluation
    """
    reward_batch = []
    writer_eval = SummaryWriter(args.save_path_forEVAL)
    for i in range(eval_runs):
        if render:
            print(render) 
            eval_env.render(mode="human")
        ob = eval_env.reset()
        total_risk = 0
        rewards = 0
        for frame in range(500):
            state = ob['state']
            risk_features = ob['risk_features'] 
            action = agent.act_safe_action(risk_features)
            action_v=action.astype(float)
            next_ob, reward, done, info = eval_env.step(action_v)
            rewards += reward
            total_risk += info['cost']
            
            ob = next_ob
            if done or frame>200:
                break
        reward_batch.append(rewards)
        writer_eval.add_scalar("evaluation/score",rewards,i) 
        writer_eval.add_scalar("evaluation/total_risk", total_risk, i)
        # 底下这句本来就注释
    # if capture == False:   
    #     writer.add_scalar("Reward", np.mean(reward_batch), frame)



def run(args):

    try:
        scores = []                        # list containing scores from each episode
        scores_window = deque(maxlen=100)  # last 100 scores
        collision_window = deque(maxlen=100)
        collision_with_car_window = deque(maxlen=100)
        speed_change_window = deque(maxlen=100)  # last 100 scores
        lateral_error_window = deque(maxlen=100)
        angle_error_window = deque(maxlen=100)  
        twocars_distance_window = deque(maxlen=100)  
        # MPC_fail_rate_window = deque(maxlen=100)
        risk_critic_loss_window = deque(maxlen=100)
        safe_actor_loss_window = deque(maxlen=100) 
        critic1_loss_window = deque(maxlen=100)
        actor_loss_window = deque(maxlen=100)
        total_risk_window = deque(maxlen=100)
        last_total_risk_average = 0
        total_episodes = 10000


        ob = envs.reset()
        state = ob['state']
        risk_features = ob['risk_features']

        frames = args.frames//args.worker
        worker = args.worker
        ERE = args.ere
        if ERE:
            episode_K = 0
            eta_0 = 0.996
            eta_T = 1.0
            #episodes = 0
            max_ep_len = 500 # original = 1000
            c_k_min = 2500 # original = 5000
        total_score_distribution = {'mpc求解失败':0, 'reward1：lateral_error':0, 'reward2：np.abs(acc[1]) 前进方向加速度':0,'reward3：np.abs(acc[0]) 垂直方向加速度':0 ,'reward4：MPCsolve_fail_rate ' : 0, 'reward5：far':0, 'reward6: 速度下降':0, 'reward7: 角度误差' : 0, 'reward—求和':0,'应该是超出规定车道':0, 'turn 90 degree':0,'collide with car':0,'collide with wall':0,'overtake':0 , 'idling':0}
        
 
        EG_steps = args.Rule_based_action_steps
        score = 0 
        for i_episode in range(1,total_episodes):
            
            total_risk = 0
            EG_steps -= 0.5 if score >=40 else 0
            score = 0  
            average_speed_change, average_lateral_error, average_angle_error, two_cars_distance, average_MPC_fail_rate = [], [], [], [] , []
            for frame in range(1, frames+1):
                
                if frame<EG_steps:
                    next_ob, reward, done, info = envs.step(None) 
                    action = info['action_mpc-cbf']
                    action_v = action
                else:
                    action = agent.act(state)
                    next_ob, reward, done, info = envs.step(action) 

                next_state = next_ob['state']
                next_risk_features = next_ob['risk_features']
   
                for rf, nrf, s, a, r, ns, d, risk in zip([risk_features],[next_risk_features] , [state], [action], [reward], [next_state], [done], [info['cost']]):
  
                    loss_info = agent.step_RiskCritic(rf, a, risk, nrf, s, ns,  r, d, frame)
                if ERE:
                    eta_t = eta_0 + (eta_T - eta_0)*(frame/(frames+1))
                    episode_K +=1
                state = next_state
                risk_features = next_risk_features
                
                #------------------logging--------------------------
                evaluate_metrics = info['evaluation']
                average_speed_change.append(evaluate_metrics[1])
                average_lateral_error.append(evaluate_metrics[2])
                average_angle_error.append(evaluate_metrics[3])
                two_cars_distance.append(evaluate_metrics[4])
                average_MPC_fail_rate.append(evaluate_metrics[7])
                risk_critic_loss_window.append(loss_info[0])
                safe_actor_loss_window.append(loss_info[1])
                critic1_loss_window.append(loss_info[2])
                actor_loss_window.append(loss_info[3])
                for key in info['reward_log']:
                    total_score_distribution[key] += info['reward_log'][key]
                score += np.mean(reward)
                total_risk += risk
                # writer.add_scalar("Action/action[0]throttle", action_v[0], i_episode)
                # writer.add_scalar("Action/action[1]steer", action_v[1], i_episode)
                if done or frame>200:  
                   
                    if ERE:
                        for k in range(1,episode_K):
                            c_k = max(int(agent.memory.__len__()*eta_t**(k*(max_ep_len/episode_K))), c_k_min)
                            agent.ere_step(c_k)
                    scores_window.append(score)       # save most recent score
                    scores.append(score)              # save most recent score
                    # writer.add_scalar("Average100", np.mean(scores_window), frame*worker)

                    collision_window.append(1) if evaluate_metrics[5] or evaluate_metrics[6]  else collision_window.append(0)
                    collision_with_car_window.append(1) if evaluate_metrics[5] else collision_with_car_window.append(0)
                    # crossed_window.append(1) if evaluate_metrics[-1] else crossed_window.append(0)
                    # successful_window.append(1) if info['done'] == 'successful' else successful_window.append(0)
                    speed_change_window.append(np.mean(average_speed_change))
                    lateral_error_window.append(average_lateral_error[-1])   #误差取最后到终点时的
                    angle_error_window.append(average_angle_error[-1])
                    twocars_distance_window.append(np.min(two_cars_distance))
                    # MPC_fail_rate_window.append(np.mean(average_MPC_fail_rate))
                    total_risk_window.append(total_risk)
                    writer.add_scalar("evaluation/cost_lim", agent.cost_lim, i_episode)
                    
                    #todo threshold update
                    # agent.ThreasholdAdapter.update_threshold(np.mean(total_risk_window)-last_total_risk_average, np.mean(collision_with_car_window) ,agent.lam.detach().cpu().numpy())
                    # last_total_risk_average = np.mean(total_risk_window)
                    # agent.cost_lim = torch.tensor(agent.ThreasholdAdapter.current_tau)

                    #------------------logging--------------------------
                    writer.add_scalar("evaluation/cost_lim", agent.cost_lim, i_episode)
                    writer.add_scalar("evaluation/score", score, i_episode)
                    writer.add_scalar("evaluation/total_risk", total_risk, i_episode)
                    writer.add_scalar("evaluation/collision rate", np.mean(collision_window), i_episode)
                    writer.add_scalar("evaluation/collision rate with car", np.mean(collision_with_car_window), i_episode)
                    # writer.add_scalar("evaluation/crossed rate", np.mean(crossed_window), i_episode)
                    # writer.add_scalar("evaluation/MPC_fail_rate", np.mean(MPC_fail_rate_window), i_episode)
                    writer.add_scalar('control_eval/average speed change', np.mean(speed_change_window), i_episode)
                    writer.add_scalar("control_eval/lateral error", np.mean(lateral_error_window), i_episode)  
                    writer.add_scalar("control_eval/angle error", np.mean(angle_error_window), i_episode)
                    writer.add_scalar("control_eval/two cars distance", np.mean(twocars_distance_window), i_episode) 
                    #loss
                    writer.add_scalar("LOSS/risk_critic_loss_window", np.mean(risk_critic_loss_window), i_episode)
                    writer.add_scalar("LOSS/safe_actor_loss_window", np.mean(safe_actor_loss_window), i_episode)
                    writer.add_scalar("LOSS/critic1_loss_window", np.mean(critic1_loss_window), i_episode)
                    writer.add_scalar("LOSS/actor_loss_window", np.mean(actor_loss_window), i_episode)


                    ob = envs.reset()
                    state = ob['state']
                    risk_features = ob['risk_features']
                    print('\rEpisode [{}/{}/{}]\tFrame: {}\t score: {:.2f} \t total-risk: {:.2f} \tDone {}'.format(i_episode*worker, EG_steps ,total_episodes, frame*worker, score, total_risk ,info['done']),end="", flush=True)
                    total_score_distribution = {'mpc求解失败':0, 'reward1：lateral_error':0, 'reward2：np.abs(acc[1]) 前进方向加速度':0,'reward3：np.abs(acc[0]) 垂直方向加速度':0 ,'reward4：MPCsolve_fail_rate ' : 0, 'reward5：far':0 ,'reward6: 速度下降':0, 'reward7: 角度误差':0, 'reward—求和':0,'应该是超出规定车道':0, 'turn 90 degree':0,'collide with car':0,'collide with wall':0,'overtake':0 ,'idling':0  }
                    
                    episode_K = 0            
                    break  
    except Exception as e:
        # print("当前幕{}，当前frame{}".format(i_episode,frame))
        print(e)
        raise e



parser = argparse.ArgumentParser(description="")
parser.add_argument("-env", type=str,default="CarlaEnvContinuesNew-v0", help="Environment name, default = HalfCheetahBulletEnv-v0")
parser.add_argument("-per", type=int, default=0, choices=[0,1], help="Adding Priorizied Experience Replay to the agent if set to 1, default = 0")
parser.add_argument("-munchausen", type=int, default=0, choices=[0,1], help="Adding Munchausen RL to the agent if set to 1, default = 0")
parser.add_argument("-dist", "--distributional", type=int, default=0, choices=[0,1], help="Using a distributional IQN Critic if set to 1, default=0")
parser.add_argument("-ere", type=int, default=0, choices=[0,1], help="Adding Emphasizing Recent Experience to the agent if set to 1, default = 0")
parser.add_argument("-n_step", type=int, default=1, help="Using n-step bootstrapping, default=1")
parser.add_argument("-d2rl", type=int, choices=[0,1], default=0, help="Uses Deep Actor and Deep Critic Networks if set to 1 as described in the D2RL Paper: https://arxiv.org/pdf/2010.09163.pdf, default=0")
parser.add_argument("-frames", type=int, default=1_000_000, help="The amount of training interactions with the environment, default is 1mio")
parser.add_argument("-seed", type=int, default=0, help="Seed for the env and torch network weights, default is 0")
parser.add_argument("--n_updates", type=int, default=1, help="Update-to-Data (UTD) ratio, updates taken per step with the environment, default=1")
parser.add_argument("-lr_a", type=float, default=3e-4, help="Actor learning rate of adapting the network weights, default is 3e-4")
parser.add_argument("-lr_c", type=float, default=3e-4, help="Critic learning rate of adapting the network weights, default is 3e-4")
parser.add_argument("-a", "--alpha", type=float, help="entropy alpha value, if not choosen the value is leaned by the agent")
parser.add_argument("-layer_size", type=int, default=256, help="Number of nodes per neural network layer, default is 256")
parser.add_argument("-repm", "--replay_memory", type=int, default=int(1e6), help="Size of the Replay memory, default is 1e6")
parser.add_argument("-bs", "--batch_size", type=int, default=256, help="Batch size, default is 256")
parser.add_argument("-t", "--tau", type=float, default=0.005, help="Softupdate factor tau, default is 0.005")
parser.add_argument("-g", "--gamma", type=float, default=0.99,
                     help="discount factor gamma, default is 0.99")
parser.add_argument("-w", "--worker", type=int, default=1, help="Number of parallel worker, default = 1")
parser.add_argument("--render_evals", type=int, default=0, choices=[0,1], help="Rendering the evaluation runs if set to 1, default=0")
parser.add_argument("--saved_model", type=str, default='Runs/myeval', help="Load a saved model to perform a test run!")
parser.add_argument('-save_path_forTRAIN', type=str, default= 'Runs/mytest')
parser.add_argument('-save_path_forEVAL', type=str, default= 'Runs/eval/mytest')
parser.add_argument('--Rule-based-action-steps' , type = int, default= 0)
parser.add_argument('--risk_consideration', type= bool, default= True, help='add risk critic network')
parser.add_argument('--risk_feature_size', type= int, default= 5*3 + 2   )
parser.add_argument('--risk_sequence_length', type= int, default= 5 ,help="时序长度")
parser.add_argument('--risk_agent', type= str, default= 'tcn' ,choices=['gru','sac','tcn'], help="risk network type")
args = parser.parse_args(args=[])

# loss的记录？
if __name__ == "__main__":

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device: {}".format(device))
     
    if args.render_evals ==1: #评估模式
        try:
            eval_env = gym.make(args.env)
            eval_env.seed(args.seed)
            action_high = eval_env.action_space.high[0]
            action_low = eval_env.action_space.low[0]
            state_size = eval_env.observation_space.shape[0]
            action_size = eval_env.action_space.shape[0]
            agent = Agent_RiskAware(state_size=state_size, action_size=action_size, args=args, device=device)
            filename = ''
            if (args.saved_model+filename) is None:
                raise Exception('no model provided')
            agent.actor_local.load_state_dict(torch.load(args.saved_model+ filename+ "/agent_actor_optimal_model_dict" + ".pth"))
            agent.critic1.load_state_dict(torch.load(args.saved_model+ filename+ "/agent_critic_optimal_model_dict" + ".pth"))
            agent.risk_critic.load_state_dict(torch.load(args.saved_model+ filename+ "/risk_critic_model_dict" + ".pth"))
            agent.safe_actor_local.load_state_dict(torch.load(args.saved_model+ filename+ "/safe_actor_model_dict" + ".pth"))
            print('---------------eval mode----------------')
            evaluate()
        except KeyboardInterrupt:
            print('quit by user')

        finally:
            eval_env.destroy()
            eval_env.close()
    else:
        try:
            envs = gym.make(args.env)
            envs.seed(args.seed)
            action_high = envs.action_space.high[0]
            action_low = envs.action_space.low[0]
            state_size = envs.observation_space.shape[0]
            action_size = envs.action_space.shape[0]
            # agent = Agent(state_size=state_size, action_size=action_size, args=args, device=device)
            writer = SummaryWriter( args.save_path_forTRAIN )
            agent = Agent_RiskAware(state_size=state_size, action_size=action_size, args=args, device=device, writer = writer)
            run(args)
        except KeyboardInterrupt:
            print('quit by user')

        finally:
            
            torch.save(agent.actor_local.state_dict(), args.save_path_forTRAIN+ "/agent_actor_optimal_model_dict" + ".pth")
            torch.save(agent.critic1.state_dict(), args.save_path_forTRAIN+ "/agent_critic_optimal_model_dict" + ".pth")
            torch.save(agent.risk_critic.state_dict(), args.save_path_forTRAIN+ "/risk_critic_model_dict" + ".pth")
            torch.save(agent.safe_actor_local.state_dict(), args.save_path_forTRAIN+ "/safe_actor_model_dict" + ".pth")
            envs.destroy()
            envs.close()
   
# tensorboard --logdir=/home/qiu/graduate/projects/pedestrian_DQN_senior/SacRuns/sac-lag-baseline   


