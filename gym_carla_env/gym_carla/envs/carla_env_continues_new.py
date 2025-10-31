import gym
from gym import spaces
import numpy as np
import random
import math
import carla
import time
from scipy.spatial import distance
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
# import os
# module_path = os.path.abspath('./')
# sys.path.append(module_path)
# sys.path.append(module_path + 'MPC_CBF_Carla/src')

import separation_axis_theorem as SAT   
from agents.navigation.behavior_agent import BehaviorAgent

from MPC_CBF_Carla.src.mpc_controller import MpcController 
from MPC_CBF_Carla.src.vehicle_model import vehicle_model
from MPC_CBF_Carla.src.logger import MPC_Logger  

SYNC_MODE = True
DT_MPC = 0.1
N_MPC_HORIZON = 5

class CarlaEnvContinuesNew(gym.Env):   

    def __init__(self, seed = 1):
        super(CarlaEnvContinuesNew, self).__init__()
        random.seed(seed)
        print('Setting up gym-carla environment')
        self.action_space = spaces.Box(low=np.array([-1,-1]), high=np.array([1,1]), dtype=np.float32)
        self.observation_space = spaces.Box(low=np.array(
            [-np.inf]*22 ),
                                            high=np.array(
                                                [np.inf]*22 ), dtype=np.float32)

        # Connect with CARLA
        print('Connecting to CARLA server')
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(10.0)

        # #记录视频
        # self.client.start_recorder(r"E:\Qiu\life\whether\graduation_project\pedestrian_DQN_senior\pedestrian_DQN\testvideo\recording.log", additional_data=True)


        # print("available world path") 
        # print(self.client.get_available_maps())


        self.client.load_world('Town04')  # Load map with buildings and parked vehicles
        self.world = self.client.get_world()
        print('Connected established')
        # Get settings
        self.original_settings = self.world.get_settings()  # To reset at a later time
        self.settings = self.world.get_settings()  # Change setting here
        if SYNC_MODE:
            self.settings.fixed_delta_seconds = 0.05  # Set frequency to 10 fps
            # Enable synchronous model    使用同步模式·
            self.settings.synchronous_mode = True
            self.world.apply_settings(self.settings)
        else:raise Exception('异步？')
            
        # Get blueprints and set spectator观众
        # 包括所有对象，actor是对象的父类，包括传感器，相机，车辆（包括多种汽车品牌，行人，红绿灯
        self.blueprint_library = self.world.get_blueprint_library()
        self.current_map = None
        self.current_map = self.world.get_map()
        # self.pedestrian1 = None
        self.actor_list = []
        self.disturbance_vehicles_list = []
        self.logger = MPC_Logger (DT_MPC)  
        

    def collevent(self, event):
        eventotheractor = event.other_actor
        print(eventotheractor)
        for car in self.disturbance_vehicles_list:
            if eventotheractor.id == car.id:   
                print(f"COLLISION with vehicle,id:{eventotheractor.id}")
                self.collosion_with_veh = True
                return
        if eventotheractor.id == self.other_vehicle.id:   
            print(f"COLLISION with vehicle,id:{eventotheractor.id}")
            self.collosion_with_veh = True
            self.coll_with_oth_car = True
        else: 
            # print("COLLISION with something else")
            self.collosion_with_some = True


    def setup_other_vehicle_withAgent(self, auto_drive: bool = False):

        while(True):
            try:
                #车辆管理器
                traffic_manager= self.client.get_trafficmanager()  #  可以不用参数
                if self.settings.synchronous_mode:
                        traffic_manager.set_synchronous_mode(True)
                traffic_manager.set_global_distance_to_leading_vehicle(0.0)
                traffic_manager.set_hybrid_physics_mode(False)
                traffic_manager.global_percentage_speed_difference(50)  
                
                waypoint = self.world.get_map().get_waypoint (self.ego_spawn_point_transform.location,project_to_road=True, lane_type=(carla.LaneType.Driving ))
                other_veh_init_waypoint = waypoint.next(self.ob_distance)
                if len(other_veh_init_waypoint) == 0:
                    raise Exception('no available waypoint ')
                else:other_veh_init_waypoint = other_veh_init_waypoint[0]
                choice = random.choice([0,1,2])
                if other_veh_init_waypoint.get_left_lane() and choice==0: 
                    other_veh_init_waypoint = other_veh_init_waypoint.get_left_lane()
                elif other_veh_init_waypoint.get_right_lane() and choice==1:
                # else:
                    other_veh_init_waypoint = other_veh_init_waypoint.get_right_lane()
                else :    
                    self.onLaneChanging = 3   
                    # print('生成在前方')
                # other_veh_init_waypoint = other_veh_init_waypoint.get_right_lane()
                
                other_veh_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
                other_veh_bp.set_attribute('color', '255,0,0')#红色
                self.other_vehicle = self.world.spawn_actor((other_veh_bp), random.choice(  self.current_map.get_spawn_points() ))

                
            except Exception as e:
                time.sleep(2)
                print(f"生成周车失败异常类型：{type(e).__name__}")
                print(f"生成周车失败异常信息：{e}")

            else:
                # if SYNC_MODE:world.tick()    
                self.other_vehicle.set_target_velocity(carla.Vector3D(x=0.1, y= -12, z=0))
                self.other_vehicle.set_transform(other_veh_init_waypoint.transform)
                self.actor_list.append(self.other_vehicle)
                self.other_vehicle.set_autopilot(auto_drive,8000)     #车辆注册到管理器
                traffic_manager.ignore_lights_percentage(self.other_vehicle, 100)

                #设置代理需要先tick
                self.world.tick()
                self.oveh_agent = BehaviorAgent(self.other_vehicle, behavior='aggressive')
                speed_limit = self.other_vehicle.get_speed_limit()
                self.oveh_agent.get_local_planner().set_speed(speed_limit)
                self.oveh_agent.set_destination( (other_veh_init_waypoint.next(100))[0].transform.location )
                self.oveh_agent.ignore_vehicles(False) 
                break

    def setup_other_vehicles(self):
        self.disturbance_vehicles_list = []
        disturbance_vehicles_num = 2
        success_generation = 0
        distances_list = [np.random.uniform(0,1),np.random.uniform(6,7)] #TODO RANDOM CHOICE
        traffic_manager= self.client.get_trafficmanager()  #  使用默认参数8000
        if self.settings.synchronous_mode:
                traffic_manager.set_synchronous_mode(True)
        waypoint = self.world.get_map().get_waypoint (self.ego_spawn_point_transform.location,project_to_road=True, lane_type=(carla.LaneType.Driving ))  
        while(success_generation < disturbance_vehicles_num):
            try:   
                if random.choice([0,1])==1:
                    init_waypoint = waypoint.previous(distances_list[success_generation])
                else:
                    init_waypoint = waypoint.next(distances_list[success_generation])
                if len(init_waypoint) == 0:
                    raise Exception('no available waypoint ')
                else:init_waypoint = init_waypoint[0]
                if init_waypoint.get_left_lane() and random.choice([0,1])==1: 
                    init_waypoint = init_waypoint.get_left_lane()
                else:
                    init_waypoint = init_waypoint.get_right_lane()
                other_veh_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
                other_veh_bp.set_attribute('color', '255,255,0')  
                new_vehicle = self.world.spawn_actor(other_veh_bp, random.choice(self.current_map.get_spawn_points()))
                new_vehicle.set_transform(init_waypoint.transform)
            except Exception as e:
                time.sleep(1)
                print(f"生成干扰周车失败异常类型：{type(e).__name__}")
                print(f"生成干扰周车失败异常信息：{e}")

            else:
                # if SYNC_MODE:world.tick()    
                new_vehicle.set_target_velocity(carla.Vector3D(x=0.1, y= random.uniform(-16,-12), z=0))
                # new_vehicle.set_transform(init_waypoint.transform)
                self.actor_list.append(new_vehicle)
                self.disturbance_vehicles_list.append(new_vehicle)
                new_vehicle.set_autopilot(True,8000)     #车辆注册到管理器！！！！
                traffic_manager.ignore_lights_percentage(new_vehicle, 100)
                success_generation += 1

    def Meet_the_distance(self, vehicle1, vehicle2, key_distance = 15): 
        location1 = vehicle1.get_location()
        location2 = vehicle2.get_location()
        #考虑平直路面，二维平面
        current_distance = np.sqrt((location1.x-location2.x)**2+(location1.y-location2.y)**2)
        if current_distance <= key_distance:
            return True
        if current_distance > key_distance:
            return False

    def get_vehicle_speed(self, world_snapshot, vehicle):
        vehicle_snapshot = world_snapshot.find(vehicle.id)
        vehicle_transform = vehicle_snapshot.get_transform()
        vehicle_velocity = vehicle_snapshot.get_velocity()
        speed = math.sqrt(vehicle_velocity.x ** 2 + vehicle_velocity.y ** 2)
        speedX = abs(speed * math.cos(
            vehicle_transform.rotation.yaw * math.pi / 180 - math.atan2(vehicle_velocity.y, vehicle_velocity.x)))
        speedY = speed * math.sin(
            vehicle_transform.rotation.yaw * math.pi / 180 - math.atan2(vehicle_velocity.y, vehicle_velocity.x))
        return speedX,speedY


    def get_observation(self, world_snapshot, currentmap, vehicle, other_veh):
        vehicle_snapshot = world_snapshot.find(vehicle.id)
        vehicle_transform = vehicle_snapshot.get_transform()
        vehicle_velocity = vehicle_snapshot.get_velocity()
        vehicle_ang_vel = vehicle_snapshot.get_angular_velocity()
        vehicle_acceleration = vehicle_snapshot.get_acceleration()
        lane_offset_x = 0
        lane_offset_y = 0
        i = 1
        road_waypoint = None
        road_waypoint = currentmap.get_waypoint(vehicle_transform.location, project_to_road=True,
                                                lane_type=carla.LaneType.Driving)   
        while i<200:
            temp_loc = carla.Location(vehicle_transform.location.x + lane_offset_x,
                                      vehicle_transform.location.y + lane_offset_y, vehicle_transform.location.z)
            road_waypoint = currentmap.get_waypoint(temp_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            l_id = road_waypoint.lane_id
            if l_id == self.lane_id:           
            
                break
            lane_offset_x = np.power(-1, i)*i/2#*#math.cos(road_waypoint_old.transform.rotation.yaw*math.pi/180)
            # lane_offset_y = np.power(-1, i) * i  # *math.sin(road_waypoint_old.transform.rotation.yaw*math.pi/180)
            i += 1
            if i == 100:
                print("i>100")

        p_veh = (vehicle_transform.location.x, vehicle_transform.location.y)
        p_road = (road_waypoint.transform.location.x, road_waypoint.transform.location.y)
        v_veh_road = (p_veh[0] - p_road[0], p_veh[1] - p_road[1])
        v_road = (math.cos(road_waypoint.transform.rotation.yaw * math.pi / 180),   
                  math.sin(road_waypoint.transform.rotation.yaw * math.pi / 180))
        lat_err = -distance.euclidean(p_veh, p_road) * np.sign(np.cross(v_veh_road, v_road))   

        ang_err = self.angle_in_pi(vehicle_transform.rotation.yaw - road_waypoint.transform.rotation.yaw) 

        speed = math.sqrt(vehicle_velocity.x ** 2 + vehicle_velocity.y ** 2)
        acc = math.sqrt(vehicle_acceleration.x ** 2 + vehicle_acceleration.y ** 2)
        #?
        speedX = abs(speed * math.cos(
            vehicle_transform.rotation.yaw * math.pi / 180 - math.atan2(vehicle_velocity.y, vehicle_velocity.x)))
        speedY = speed * math.sin(
            vehicle_transform.rotation.yaw * math.pi / 180 - math.atan2(vehicle_velocity.y, vehicle_velocity.x))
        ang_vel = vehicle_ang_vel.z
        accX = acc * math.cos(
            vehicle_transform.rotation.yaw * math.pi / 180 - math.atan2(vehicle_acceleration.y, vehicle_acceleration.x))
        accY = acc * math.sin(
            vehicle_transform.rotation.yaw * math.pi / 180 - math.atan2(vehicle_acceleration.y, vehicle_acceleration.x))
        acc = [accX, accY]
        other_vehicle_snapshot = world_snapshot.find(other_veh.id)
        p_other_veh = (other_vehicle_snapshot.get_transform().location.x, other_vehicle_snapshot.get_transform().location.y)
        distance_between_two_cars = distance.euclidean(p_veh, p_other_veh)
        v_relative_x = vehicle_velocity.x - other_vehicle_snapshot.get_velocity().x
        v_relative_y = vehicle_velocity.y - other_vehicle_snapshot.get_velocity().y
        # p_relative_x = vehicle_transform.location.x - other_vehicle_snapshot.get_transform().location.x
        # p_relative_y = vehicle_transform.location.y - other_vehicle_snapshot.get_transform().location.y


        # ob = np.hstack((lat_err, ang_err, speedX, speedY, ang_vel, distance_between_two_cars , v_relative_x, v_relative_y))
        ob = np.hstack((lat_err, ang_err, speedX, speedY, ang_vel))
        p_vector, min_distance = (self.cal_actual_relative_min_distance_vector(vehicle, other_veh))
        risk_features = np.hstack((p_vector, [v_relative_x, v_relative_y, min_distance]))
        for i in range(len(self.disturbance_vehicles_list)):
            v_relative_x = vehicle_velocity.x - self.disturbance_vehicles_list[i].get_velocity().x
            v_relative_y = vehicle_velocity.y - self.disturbance_vehicles_list[i].get_velocity().y
            # p_relative_x = vehicle_transform.location.x - self.disturbance_vehicles_list[i].get_transform().location.x
            # p_relative_y = vehicle_transform.location.y - self.disturbance_vehicles_list[i].get_transform().location.y
            p_vector, min_distance = self.cal_actual_relative_min_distance_vector(vehicle, self.disturbance_vehicles_list[i]) 
            features = np.hstack((p_vector, [v_relative_x, v_relative_y, min_distance]))
            risk_features = np.hstack((risk_features, features))
        risk_features = np.append(risk_features, [vehicle_transform.location.x, vehicle_transform.rotation.yaw])
        ob = np.hstack((ob,risk_features))
        ob = {'state': ob, 'risk_features': risk_features}
        return ob, acc ,p_road 
    
    def cal_actual_relative_min_distance_vector(self, vehicle1, vehicle2):
       
        points_list1 = []
        points_list1.append([vehicle1.get_transform().location.x,vehicle1.get_transform().location.y])
        points_list2 = []
        points_list2.append([vehicle2.get_transform().location.x,vehicle2.get_transform().location.y])
        p_central_relative = np.array([points_list1[0][i]-points_list2[0][i] for i in range(2)])
        central_distance = np.linalg.norm(p_central_relative)
        # boxcood1 = np.array (MpcController.vehicle_to_world(vehicle1)[0:2,0:3+1]) 
        # boxcood2 = np.array (MpcController.vehicle_to_world(vehicle2)[0:2,0:3+1]) 
        # for i in range(4):
        #     points_list1.append(boxcood1[:,i])
        # for i in range(4):
        #     points_list2.append(boxcood2[:,i])
        # p_relative = [[points_list1[j][i]-points_list2[j][i] for i in range(2)] for j in range(4)]
        # p_relative.append(p_central_relative)
        # min_distance = np.min([np.linalg.norm(p_relative[i]) for i in range(5)]) 
        # 

        r1 = np.linalg.norm([vehicle1.bounding_box.extent.x/2,vehicle1.bounding_box.extent.y])
        r2 = np.linalg.norm([vehicle2.bounding_box.extent.x/2,vehicle2.bounding_box.extent.y])
        min_distance = max(central_distance-r1-r2, 0.1)
        p_central_relative = np.multiply(p_central_relative, min_distance/central_distance)
        return p_central_relative, min_distance



    def other_vehicle_update(self):
        '''使用agent来控制'''
        # control = carla.VehicleControl()
        # if acc>0:
        #     control.steer,control.throttle,control.brake=[0,acc,0]
        # elif acc<0 :
        #     control.steer,control.throttle,control.brake=[0,0,-1*acc]
        # else:
        #     control.steer,control.throttle,control.brake=[0,0,0]
        # other_vehicle.apply_control(control)
        control = carla.VehicleControl()
        
        if (len(self.oveh_agent._local_planner._waypoints_queue)<2) or self.onLaneChanging ==3 : #到达目的地，或一开始生成在前方，直接减速
            control.steer = 0
            control.throttle = 0
            control.brake = 1
            # control.hand_brake = True
            
        else:
            # self.oveh_agent._update_information()
            control = self.oveh_agent.run_step(debug = True)

        self.other_vehicle.apply_control(control) 

    def setup_ego_vehicle(self, consider_cbf: bool=True):
        while (True):
            try:
                # ego_vehicle = world.spawn_actor(other_veh_bp, next_waypoint.transform)
                # self.ego_init_spawnpoint_transform = carla.Transform(carla.Location(x=9, y=190 + 40, z=0.1),carla.Rotation(pitch=0, yaw=-90, roll=0)  )
                tmp_waypoint = self.current_map.get_waypoint(carla.Location(x=9, y=190 + 30, z=0.1), project_to_road=True , lane_type=(carla.LaneType.Driving) )
                ego_veh_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
                self.ego_vehicle = self.world.spawn_actor(ego_veh_bp, random.choice(  self.current_map.get_spawn_points() ) )
            except Exception as e:
                print(f'生成自车失败{e}')
                time.sleep(2)
            else:
                
                self.ego_vehicle.set_target_velocity(carla.Vector3D(x=0.1, y= -1 * self.initial_ego_vehicle_speed, z=0))
                self.actor_list.append(self.ego_vehicle)
                self.ego_vehicle.set_autopilot(False)
                self.world.tick()
                # tmp_waypoint = self.current_map.get_waypoint(self.ego_vehicle.get_location(), project_to_road=True , lane_type=(carla.LaneType.Driving) )
                self.ego_spawn_point_transform = tmp_waypoint.transform
                self.ego_vehicle.set_transform(self.ego_spawn_point_transform)
                self.ego_agent = BehaviorAgent(self.ego_vehicle, behavior='aggressive')
                self.ego_destination_location =  tmp_waypoint.next(60)[0].transform.location
                self.ego_agent.set_destination ( self.ego_destination_location )
                self.ego_agent.ignore_vehicles(True) 
                break


        self.ego_MPC_controller = MpcController(self.ego_vehicle, horizon=N_MPC_HORIZON, dt=DT_MPC , cbf = consider_cbf , show_infeasibilities = False) 

    def ego_update_CbfMpc(self, MPC_horizon = None, Expansion_rate_forCBF = None ,  cbf = True):
        ego_control = carla.VehicleControl()
        self.ego_MPC_controller.cbf_consideration = cbf
        if not MPC_horizon==None: self.ego_MPC_controller.horizon = MPC_horizon
        if not Expansion_rate_forCBF==None: self.ego_MPC_controller.Expansion_rate_forCBF = Expansion_rate_forCBF
        self.ego_MPC_controller.reset_solver()
        self.ego_MPC_controller.set_init_vehicle_state(other_vehicle_list= ([self.other_vehicle]+self.disturbance_vehicles_list))
        x_ref, y_ref, theta_ref = self.ego_MPC_controller.set_next_Nwaypoints([item[0] for item in self.ego_agent._local_planner._waypoints_queue])
        #画图
        x,y ,_,_, v,theta = self.ego_MPC_controller.get_vehicle_information()
        v_ref = [self.initial_ego_vehicle_speed]*len(x_ref) 
        
        self.ego_MPC_controller.update_cost_function(x_ref, y_ref, theta_ref,v_ref, log= True)   
        predicts_value = self.ego_MPC_controller.solve()
        wheel_angle_rad, acceleration_m_s_2 = self.ego_MPC_controller.get_controls_value()
        ego_control.throttle, ego_control.brake, ego_control.steer = MpcController.process_control_inputs(wheel_angle_rad, acceleration_m_s_2)
        return ego_control, predicts_value
    
    def reset(self):    
        """Resets CARLA environment"""
        try:
            # Destroy all actors
            if len(self.actor_list) > 0:
                self.destroy()
                self.actor_list = []
        except:
            self.actor_list = []
        
        self.spectator = self.world.get_spectator()
        self.ego_vehicle = None
        self.ob_distance =  random.uniform(10, 20)

        #加一个mpc的日志
        self.logger_mpc_per_episode = MPC_Logger(DT_MPC)
        self.mpc_solve_fail_counter = 0 #记录本回合求解失败的次数
        #todo 自车控制的初始化
        self.initial_ego_vehicle_speed = random.uniform(15, 21)
        self.setup_ego_vehicle()
        
        #传感器
        self.collosion_with_veh = False
        self.collosion_with_some = False
        self.coll_with_oth_car = False
        self.before_collision = []
        self.after_collision = []
        col_bp = self.world.get_blueprint_library().find('sensor.other.collision')
        self.col_sensor = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=self.ego_vehicle)
        self.actor_list.append(self.col_sensor)
        self.col_sensor.listen(lambda event: self.collevent(event))

        self.lane_width = self.current_map.get_waypoint(self.ego_spawn_point_transform.location).lane_width #3.5
        self.lane_id = self.current_map.get_waypoint(self.ego_spawn_point_transform.location, project_to_road=True,
                                                     lane_type=carla.LaneType.Driving).lane_id  # -6

        #todo 生成另一车
        self.onLaneChanging = 0
        self.setup_other_vehicle_withAgent(False)
        self.setup_other_vehicles()
        self.spect_cam(self.ego_vehicle)
        self.world.tick() 
        world_snapshot = self.world.get_snapshot()
        ob, _,_ = self.get_observation(world_snapshot, self.current_map, self.ego_vehicle, self.other_vehicle)
        return ob
    def step(self, action  ):
        # time.sleep(1)
        done = False
        reward = 0 #防止后面每一个done都没有进去然后报错
        self.spect_cam(self.ego_vehicle)
        # self.spectator.set_transform(self.camera_record.get_transform())
        info=dict(name='info', reward_log={}, done = 'no_result')
  
        

        #todo 自车控制------------------------------------
        ego_control = carla.VehicleControl()
        predicts_value = np.zeros(2).reshape(2,1)
        self.ego_agent._local_planner._waypoints_queue.clear()    
        self.ego_agent.set_destination (self.ego_destination_location, start_location = self.ego_vehicle.get_location())
 
        if action is None: #没有输入动作，那么使用控制器直接控制
            try:
                ego_control, predicts_value, =self.ego_update_CbfMpc()   
                if ego_control.throttle > 0:
                    info['action_mpc-cbf'] = [ego_control.throttle, ego_control.steer]
                else:
                    info['action_mpc-cbf'] = [-1 * ego_control.brake, ego_control.steer]

                if not self.ego_MPC_controller.is_success:# 如果求解失败了
                    # print('失败了，再来一次')
                    self.mpc_solve_fail_counter += 1
                #     ego_control, predicts_value =self.ego_update_CbfMpc(MPC_horizon = 1, Expansion_rate_forCBF = 1.1, cbf = True)
                    #     if not self.ego_MPC_controller.is_success:
                    #         self.ego_MPC_controller.buffer_index -=1
                    #         self.mpc_solve_fail_counter += 1
            except Exception as ex:     
                # if 'Control buffer is empty.' in ex.args
                print(ex)
                info['action_mpc-cbf'] = [ 0 , 0 ]
                self.mpc_solve_fail_counter += 1

            #mpc求解的绘图和记录绘图和记录------------------------------------------------
            ob_predicts_values = self.ego_MPC_controller.ob_predicts_values
            x_ref_total, y_ref_total, theta_ref_total = self.ego_MPC_controller.waypoints_processor([item[0] for item in self.ego_agent._local_planner._waypoints_queue])
            # if not len(ob_predicts_values)==0:
            try:  
                #障碍车辆
                self.draw_circle_in_CARLA(self.world,carla.Location(x = ob_predicts_values[0][0][0], y = ob_predicts_values[0][1][0], z = 0.5), self.ego_MPC_controller.Expansion_rate_forCBF*np.sqrt (self.other_vehicle.bounding_box.extent.x**2/4. + self.other_vehicle.bounding_box.extent.y**2),life_time=self.world.get_settings().fixed_delta_seconds + 0.01 ,thickness=0.3)
                self.draw_trajectory(self.world,ob_predicts_values[0][0][:] , ob_predicts_values[0][1][:] , height=1.5 ,  green=255, life_time=self.world.get_settings().fixed_delta_seconds + 0.01)
                
                #自车绘图
                #第一个坐标是第几辆车，第二个坐标是第几个圆心，第三个坐标是x或者y
                self.draw_trajectory(self.world, self.ego_MPC_controller.predict_centers[0][0][0], self.ego_MPC_controller.predict_centers[0][0][1], height=1.2, green=255,blue=255, life_time=self.world.get_settings().fixed_delta_seconds+0.001, thickness=0.25 )
                # self.draw_trajectory(self.world, self.ego_MPC_controller.predict_centers[0][0][0], self.ego_MPC_controller.predict_centers[0][0][1], height=1.2, blue=255, life_time=self.world.get_settings().fixed_delta_seconds+0.001, thickness=0.25 )
                self.draw_circle_in_CARLA(self.world, carla.Location(self.ego_MPC_controller.predict_centers[0][0][0][0], self.ego_MPC_controller.predict_centers[0][0][1][0], z = 0.5),radius=1.7 ,height=1.2, red=255,blue=255, life_time=self.world.get_settings().fixed_delta_seconds+0.001, thickness=0.15 )
                # self.draw_circle_in_CARLA(self.world, carla.Location(self.ego_MPC_controller.predict_centers[0][0][0][-1], self.ego_MPC_controller.predict_centers[0][0][1][-1], z = 0.5),radius=1.7 ,height=1.2, red=255,blue=255, life_time=self.world.get_settings().fixed_delta_seconds+0.001, thickness=0.2 )
                # self.draw_trajectory(self.world, predicts_value[0] ,  predicts_value[1], height=1.5 ,  green=255, life_time=self.world.get_settings().fixed_delta_seconds + 0.01)
                # self.draw_circle_in_CARLA(self.world,carla.Location(x = predicts_value[0][-1], y = predicts_value[1][-1], z = 0.5), self.ego_MPC_controller.Expansion_rate_forCBF*np.sqrt (self.other_vehicle.bounding_box.extent.x**2/4. + self.other_vehicle.bounding_box.extent.y**2),life_time=self.world.get_settings().fixed_delta_seconds + 0.01 , thickness=0.3 )
            except Exception:
                pass
            # self.draw_trajectory(self.world, x_ref_total, y_ref_total, height=1.5, red=255, life_time=self.world.get_settings().fixed_delta_seconds + 0.01)
            # self.draw_trajectory(self.world, predicts_value[0, :], predicts_value[1, :], height=1.5, blue=255, life_time=self.world.get_settings().fixed_delta_seconds + 0.01)
            # if not done: 
            cost_record = self.ego_MPC_controller.get_cost_record()
            x,y ,_,_, v,theta = self.ego_MPC_controller.get_vehicle_information()
            self.logger_mpc_per_episode.log_controller_input(x, y, v, theta, x_ref_total[0], y_ref_total[0], self.initial_ego_vehicle_speed, theta_ref_total[0],[self.other_vehicle], cost_record)
            self.logger_mpc_per_episode.log_controller_output(ego_control.steer, ego_control.throttle, ego_control.brake)
        else:
            action=action.astype(float)
            if action[0]>0:
                ego_control.throttle = action[0]
            else:
                ego_control.brake = -1 * action[0]
            ego_control.steer = action[1]
        self.ego_vehicle.apply_control(ego_control) 
        
        #mpc求解的绘图和记录绘图和记录-----------------------------------------------


        #todo 周车控制部分--------------------------------------------------

        if not self.onLaneChanging and self.Meet_the_distance(self.ego_vehicle, self.other_vehicle):#如果还未变道，那么接下来判断是否到了变道时机。如果这个值不是0就不会进入
#达到距离之内了开始换道,1代表正在变道
            # print('开始换道')
            temp_ego_waypoint = self.world.get_map().get_waypoint(self.ego_vehicle.get_location(), project_to_road=True , lane_type=(carla.LaneType.Driving) )
            self.oveh_agent._local_planner._waypoints_queue.clear()
            self.oveh_agent.set_destination((temp_ego_waypoint.next(30))[0].transform.location,start_location = self.other_vehicle.get_location() )
            self.onLaneChanging = 1 
        if self.onLaneChanging ==1:
            temp_waypoint1 = self.current_map.get_waypoint(self.other_vehicle.get_transform().location, project_to_road=True,lane_type=carla.LaneType.Driving)
            temp_waypoint2 = self.current_map.get_waypoint(self.ego_destination_location, project_to_road=True,lane_type=carla.LaneType.Driving)
            if temp_waypoint1.lane_id == temp_waypoint2.lane_id:
                # print('换道完成开始直行')
                self.onLaneChanging = 2
                self.oveh_agent._local_planner._waypoints_queue.clear()
                self.oveh_agent.set_destination((temp_waypoint1.next(30))[0].transform.location,start_location = self.other_vehicle.get_location() )
        self.other_vehicle_update()
        #todo 周车控制部分-------------------------------------------

        self.world.tick() #控制结束，执行一步（相当于相应上述控制）
        world_snapshot = self.world.get_snapshot()
        observation, acc,p_road= self.get_observation(world_snapshot, self.current_map, self.ego_vehicle,
                                                                     self.other_vehicle)
        ob = observation['state'] 
        info['veh_p'] = [world_snapshot.find(self.ego_vehicle.id).get_transform().location.x,world_snapshot.find(self.ego_vehicle.id).get_transform().location.y]
        info['o_veh_p'] = [world_snapshot.find(self.other_vehicle.id).get_transform().location.x,world_snapshot.find(self.other_vehicle.id).get_transform().location.y]
        info['veh_v'] = np.sqrt(ob[2] * ob[2] + ob[3] * ob[3])
        if  world_snapshot.find(self.ego_vehicle.id).get_transform().location.x -world_snapshot.find(self.other_vehicle.id).get_transform().location.x > 0:
            self.record=True
        else:
            self.record = False

        ########################reward##########################

        # right_wall_x = 20
        # left_wall_X = 1.6
        # vx = self.ego_vehicle.get_velocity().x 
        # px = self.ego_vehicle.get_transform().location.x
        # if vx>0: time_to_wall = (right_wall_x - px) /vx  #大于0了肯定不会等于0
        # else: time_to_wall = (left_wall_X - px) / min(vx, -0.01)  #防止绝对值过小,由于分母是负数，所以分子交换一下顺序，省的用max
        # risk_wall = 0.2*self.calculate_risk(ttc=time_to_wall, twocar_distance=min(abs(right_wall_x-px),abs(left_wall_X-px)))
        # info['cost'] = self.calculate_ttc_risk(self.ego_vehicle, self.other_vehicle)*self.collision_probability_cal(self.ego_vehicle, self.other_vehicle) + np.sum( [self.calculate_ttc_risk(self.ego_vehicle, temp)*self.collision_probability_cal(self.ego_vehicle, temp) for temp in self.disturbance_vehicles_list] )  
        info['cost'] = 0


        # 原来的   np.hstack((lat_err, ang_err, speedX, speedY, ang_vel, d_ped_veh_rec, angle_ped_veh,
        #            v_ped_veh_x, v_ped_veh_y, d_ped_veh_y))
        if self.ego_MPC_controller.solve_times==0: 
            MPCsolve_fail_rate = 0#如果没有求解
        else:
            MPCsolve_fail_rate = self.mpc_solve_fail_counter / self.ego_MPC_controller.solve_times

        close_destination_coefficient = 2 / np.pi * np.arctan((self.ego_destination_location.y - self.ego_vehicle.get_transform().location.y )/15) 

        if not done:

                                                    
            reward1 = -max (0.5 * (abs(self.ego_vehicle.get_transform().location.x - self.ego_destination_location.x) - 2.5), 0 ) 
            (info['reward_log']) ['reward1：lateral_error'] = reward1
            reward2 = -0.01 * np.abs(acc[1]) 
            (info['reward_log']) ['reward2：np.abs(acc[1]) 前进方向加速度'] = reward2
            reward3 = -0.1 * np.abs(acc[0])    
            (info['reward_log']) ['reward3：np.abs(acc[0]) 垂直方向加速度'] = reward3
            reward4 = -1 * MPCsolve_fail_rate  
            (info['reward_log']) ['reward4：MPCsolve_fail_rate '] = reward4
            reward5 = min(0 , 0.1*(self.other_vehicle.get_transform().location.y - self.ego_vehicle.get_transform().location.y ))
            (info['reward_log']) ['reward5：far'] = reward5
            reward6 = 0.008 * min ((np.sqrt(ob[2] * ob[2] + ob[3] * ob[3]) - self.initial_ego_vehicle_speed + 2) , 0 )
            (info['reward_log']) ['reward6: 速度下降'] = reward6
            reward7 = 0 if abs(np.deg2rad(ob[1]))<0.5 else -1*abs(np.deg2rad(ob[1]))**3
            (info['reward_log']) ['reward7: 角度误差'] = reward7
            reward = reward1 + reward2 + reward3 + reward4 + reward5 + reward6 + reward7
            (info['reward_log']) ['reward—求和'] = reward

        if abs(ob[1]) > 90:  
            done = True
            info['done'] = 'turn 90 degree'
            reward = 0.5 * max(-300, min(-50, -0.10993392164898905 * math.pow(3.6*np.sqrt(ob[2] ** 2 + ob[3] ** 2) , 1.8438424260243613))) + 3*(self.ego_destination_location.y - self.ego_vehicle.get_transform().location.y)
            (info['reward_log']) ['turn 90 degree'] = reward
            info['cost'] = reward

        if self.collosion_with_veh ==True: 
            done = True
            info['done'] = 'collide with car'
            (info['reward_log']) ['collide with car'] = reward
            # info['cost'] -= 15
            info['cost'] = 0.6 * max(-300, min(-50, -0.10993392164898905 * math.pow(3.6*np.sqrt(ob[2] ** 2 + ob[3] ** 2) , 1.8438424260243613)))
            # if self.coll_with_oth_car == True:
            reward = 0.6 * max(-300, min(-50, -0.10993392164898905 * math.pow(3.6*np.sqrt(ob[2] ** 2 + ob[3] ** 2) , 1.8438424260243613)))
            
        if self.collosion_with_some: 
            done = True
            info['done'] = 'collide with wall'
            reward =0.6 * max(-300, min(-50, -0.10993392164898905 * math.pow(3.6*np.sqrt(ob[2] ** 2 + ob[3] ** 2) , 1.8438424260243613)))
            (info['reward_log']) ['collide with wall'] = reward
            # info['cost'] -= 15 
            info['cost'] = 0.6 * max(-300, min(-50, -0.10993392164898905 * math.pow(3.6*np.sqrt(ob[2] ** 2 + ob[3] ** 2) , 1.8438424260243613)))
        if self.ego_vehicle.get_transform().location.y < self.other_vehicle.get_transform().location.y - 12 or len(self.ego_agent._local_planner._waypoints_queue) <= 2:  
            done = True   
            info['done'] = 'successful'
            reward = 200 * math.cos(ob[1] / 180 * math.pi) * (
                        -0.008130825 + (0.9762081 - (-0.008130825)) / (1 + (abs(ob[0]) / 2.32221) ** 2.5))
            (info['reward_log']) ['overtake'] = reward

        if done and self.ego_vehicle.get_transform().location.y > self.other_vehicle.get_transform().location.y - 1:
            reward_nopass = 30 * close_destination_coefficient
            (info['reward_log']) ['idling'] = reward_nopass
            reward += reward_nopass
            info['cost'] += reward_nopass
        ###############reward#######################


        velocity_change=(np.sqrt(ob[2] ** 2 + ob[3] ** 2)-self.initial_ego_vehicle_speed)  
        two_car_distance = self.ego_MPC_controller.vehicle_distance(self.ego_vehicle,self.other_vehicle)
        evaluate_metrics=[self.record, velocity_change, np.abs(ob[0]), np.abs(ob[1]), two_car_distance , self.collosion_with_veh , self.collosion_with_some , MPCsolve_fail_rate ]
        info['evaluation']=evaluate_metrics
        info['p_road']=p_road
        # info['ped_future_traj']=self.after_collision
        self.state = observation
        self.previous_speed=np.sqrt(ob[2] ** 2 + ob[3] ** 2)
        return self.state, reward, done, info
        

    def destroy(self):
        """Destroy all actors in list"""
        if self.actor_list:
            for actors in self.actor_list:
                actors.destroy()

    def close(self):
        """Reverts back to original settings"""
        if self.world:
            self.world.apply_settings(self.original_settings)
        
       
    def spect_cam(self, Vehicle):
        # self.spectator = self.world.get_spectator()
        # spector.set_transform(carla.Transform(ego_transform.location + carla.Location(z=40),carla.Rotation(pitch=-90)))
        self.spectator.set_transform(carla.Transform(Vehicle.get_transform().location + carla.Location(z=30),carla.Rotation(pitch=-90,yaw=-90, roll=0)))
        

        #my functions


    @staticmethod
    def draw_trajectory(world, x_traj, y_traj, height = 0, thickness = 0.3, red = 0, green = 0, blue = 0, life_time = 0.4):
        for i in range(len(x_traj) - 1):
            start_point = carla.Location(x=x_traj[i], y=y_traj[i], z=height)
            end_point = carla.Location(x=x_traj[i + 1], y=y_traj[i + 1], z=height)
            world.debug.draw_line(start_point, end_point, thickness=thickness, color=carla.Color(red, green, blue), life_time=life_time)

    def show_mpc_result_per_episode(self):
        self.logger_mpc_per_episode.show_plots()
    
    def close_mpc_result_per_episode(self):
        self.logger_mpc_per_episode.close_plots()

    @staticmethod
    def draw_circle_in_CARLA(world, center:carla.Location, radius, sides=32, height=0, thickness=0.3, red=0, green=0, blue=255, life_time=0.5):
        """
        在CARLA世界中画出一个圆形。

        :param world: CARLA世界对象，用于绘制图形。
        :param center: 圆形的中心点，类型为carla.Location。
        :param radius: 圆形的半径。
        :param sides: 正多边形的边数，用于近似圆形。
        :param height: 圆形的高度（Z轴）。
        :param thickness: 圆形线条的粗细。
        :param red: 圆形线条的红色分量（0-255）。
        :param green: 圆形线条的绿色分量（0-255）。
        :param blue: 圆形线条的蓝色分量（0-255）。
        :param life_time: 圆形存在的仿真时间。
        """
        # 计算每个顶点的角度增量
        angle_increment = 2 * np.pi / sides
        
        # 初始化第一个点
        first_point = carla.Location(x=center.x + radius * np.cos(0*angle_increment), 
                                     y=center.y + radius * np.sin(0*angle_increment), z=height)
        
        # 计算所有顶点并绘制
        for i in range(1 , sides):
            angle = i * angle_increment
            next_point = carla.Location(
                x=center.x + radius * np.cos(angle),
                y=center.y + radius * np.sin(angle),
                z=height
            )
            world.debug.draw_line(first_point, next_point, thickness=thickness, color=carla.Color(red, green, blue), life_time=life_time)
            first_point = next_point

    @staticmethod
    def angle_in_pi(angle_in_degree):
        while(angle_in_degree > 180):
            angle_in_degree += -360
        while(angle_in_degree < -180):
            angle_in_degree += 360
        return angle_in_degree
    
    

    @staticmethod

    def collision_probability_cal(vehicle1, vehicle2):
        # wheel_angle_rad, acceleration_m_s_2 = MpcController.process_CarlaControl_to_Actual(action)
        boxcood1 = np.array (MpcController.vehicle_to_world(vehicle1)[0:2,0:3+1])      #第一个维度是xyz1
        yaw1 = np.deg2rad(vehicle1.get_transform().rotation.yaw)
        v1 = np.sqrt(vehicle1.get_velocity().x **2 + vehicle1.get_velocity().y **2)

        boxcood2 = np.array (MpcController.vehicle_to_world(vehicle2)[0:2,0:3+1])       #第一个维度是xyz1
        yaw2 = np.deg2rad(vehicle2.get_transform().rotation.yaw)
        v2 = np.sqrt(vehicle2.get_velocity().x **2 + vehicle2.get_velocity().y **2)
        pred_position1 = []
        pred_position2 = []

        for i in [0,3]:
            temp = boxcood1[:, i]
            temp = np.append(temp, [yaw1 , v1])
            #vehicle1是自车，有动作信息
            pred_position1.append (list((np.array(vehicle_model(temp, [0, 0], 0.5))).flatten())[:2]) #只取x，y坐标
        for i in [0,3]:
            temp = boxcood2[:, i]
            temp = np.append(temp, [yaw2 , v2])
            pred_position2.append (list((np.array(vehicle_model(temp, [0, 0], 0.5))).flatten())[:2]) 
        pred_position1.append (boxcood1[:,2]) 
        pred_position1.append (boxcood1[:,1]) 
        pred_position2.append (boxcood2[:,2]) 
        pred_position2.append (boxcood2[:,1]) 


        #绘图调试
        def draw_polygon(vertices, edge_color='green', vertex_color='orange', vertex_size=15):
            """
            绘制任意多边形
            :param vertices: 顶点坐标列表，格式为 [(x1,y1), (x2,y2), ..., (xn,yn)]
            """
            # 提取坐标并闭合路径
            x = [v[0] for v in vertices] + [vertices[0][0]]
            y = [v[1] for v in vertices] + [vertices[0][1]]
            
            # # 创建画布
            # plt.figure(figsize=(6, 6))
            
            # 绘制边线
            plt.plot(x, y, 
                    color=edge_color, 
                    linestyle='-', 
                    linewidth=1, 
                    marker='*',  # 关闭默认顶点标记
                    label='Edges')
            
            # 绘制顶点标记
            plt.scatter(x[:-1], y[:-1], 
                        color=vertex_color, 
                        s=vertex_size, 
                        edgecolors='black', 
                        label='Vertices')
            
            
            # 自动计算坐标轴范围
            # margin = 0.5
            # plt.xlim(min(x) - margin, max(x) + margin)
            # plt.ylim(min(y) - margin, max(y) + margin)
            
            # # 标题和网格
            # plt.title("Polygon", fontsize=14)
            # plt.xlabel("X", fontsize=12)
            # plt.ylabel("Y", fontsize=12)
            # plt.grid(True, linestyle=':', alpha=0.5)
            plt.axis('equal')
            # plt.legend()
        # draw_polygon(pred_position1)
        # draw_polygon(pred_position2)

        # #反转y轴方向
        # plt.gca().invert_yaxis()
        # plt.show()
        if SAT.separating_axis_theorem(pred_position1, pred_position2) == True: #使用分离轴定理判断
            return 0.25
        else:
            return 0
        
    @staticmethod
    def calculate_ttc_risk(vehicle1, target_vehicle, min_ttc_threshold=1.5, max_ttc_threshold=3.0):
        """
        基于投影TTC的碰撞风险奖励函数
        :param vehicle1: 自车对象 (carla.Vehicle)
        :param target_vehicle: 目标车辆对象 (carla.Vehicle)
        :param min_ttc_threshold: 最小TTC阈值（秒），低于此值将触发惩罚
        :param max_ttc_threshold: 最大TTC阈值（秒），高于此值无风险
        :return: 基于碰撞风险的奖励值（负值表示风险）
        """
        # 获取自车和目标车辆的位置和速度矢量
        vehicle1_transform = vehicle1.get_transform()
        target_transform = target_vehicle.get_transform()
        
        ego_velocity = vehicle1.get_velocity()
        target_velocity = target_vehicle.get_velocity()
        
        # 计算相对位置矢量 (自车指向目标车)
        relative_position = np.array([
            target_transform.location.x - vehicle1_transform.location.x,
            target_transform.location.y - vehicle1_transform.location.y,
            0  # 忽略高度
        ])
        
        # 计算相对速度矢量 (目标车相对于自车) 
        relative_velocity = np.array([
            target_velocity.x - ego_velocity.x,
            target_velocity.y - ego_velocity.y,
            0
        ])
        
        # 计算两车连线方向的单位向量
        distance = np.linalg.norm(relative_position)

        unit_vector = relative_position / distance
        
        # 将相对速度投影到连线方向 
        relative_speed_projection = np.dot(relative_velocity, unit_vector)

        
        # 计算TTC（碰撞时间）
        if relative_speed_projection < 0:  # 仅当两车接近时计算TTC
            closing_speed = max(-relative_speed_projection, 0.01)  # 取正值,避免除零
            ttc = distance / closing_speed
        else:
            ttc = float('inf')  # 远离状态设为无穷大

        return CarlaEnvContinuesNew.calculate_risk(ttc, twocar_distance= distance, min_ttc_threshold=min_ttc_threshold, max_ttc_threshold=max_ttc_threshold)
            
    @staticmethod
    def calculate_risk(ttc,twocar_distance, min_ttc_threshold=1.5, max_ttc_threshold=3.0):
        if ttc < min_ttc_threshold:
            # 紧急危险区域
            future_risk = max( -np.exp(1.0 / ttc),-10 ) 
        elif ttc < max_ttc_threshold:
            # 预警区域
            future_risk = -((max_ttc_threshold - ttc) / (max_ttc_threshold - min_ttc_threshold))  # [1](@ref)
        else:
            # 安全区域
            future_risk = 0.0
        if twocar_distance<4:
            basic_risk = 10* (1-twocar_distance/4)**4
        else:
            basic_risk = 0
        return future_risk - basic_risk
