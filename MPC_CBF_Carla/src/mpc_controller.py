import casadi as ca
import numpy as np
import carla
import warnings
from .help_functions import calculate_lateral_deviation
from .config import MAX_CONTROL_WHEEL_ANGLE_RAD, MAX_CONTROL_ACCELERATION_M_S_2, MAX_CONTROL_BRAKING_M_S_2, \
    PATH_TOLERANCE_M, FINE_X_COEF, FINE_Y_COEF, FINE_V_COEF, FINE_STEER_COEF, FINE_ACC_COEF, FINE_STEER_DOT_COEF, \
    FINE_ACC_DOT_COEF, FINE_THETA_COEF, FINE_LATERAL_COEF, L


from .vehicle_model import vehicle_model
import time

class MpcController:
    def __init__(self, vehicle: carla.Vehicle, horizon = 10, dt = 0.1 , cbf = False, show_infeasibilities = True, slack = False ):
        self.horizon = horizon
        self.opti = None
        self.dt = dt
        self.sol = None
        self.cost = None
        self.is_success = False
        self.X = None
        self.Y = None
        self.control_buffer = {"acceleration": [0] * self.horizon, "wheel_angle": [0] * self.horizon}
        self.buffer_index = 0
        self.ego_vehicle = vehicle
        self.solve_times = 0 
        self.show_infeasibilities = show_infeasibilities
        # self.slack_epsilon = 0.0005
        
        self.cbf_consideration = cbf 
        self.cbf_other_vehicles_list = None
        self.excircle_safe_radius = np.sqrt (vehicle.bounding_box.extent.x**2 + vehicle.bounding_box.extent.y**2) 
        self.gamma_forCBF = 0.4  
        self.Expansion_rate_forCBF = 1.2 
        self.detected_radius_forCBF = 15 #todo radius of detection
        self.slack = slack
                
        # print("Vehicle Physics Information.\n")
        # physics_control = self.ego_vehicle.get_physics_control()
        # print(f" Torque Curve:")
        # for point in physics_control.torque_curve:
        #     print(f"RPM: {point.x}, Torque: {point.y}")
        # print(f" Max RPM: {physics_control.max_rpm}")
        # print(f" Mass: {physics_control.mass}")
        # print(f" Final Ratio: {physics_control.final_ratio}")
        # for i, wheel in enumerate(physics_control.wheels):
        #     print(f" Wheel {i + 1}:")
        #     print(f"   Tire Friction: {wheel.tire_friction}")
        #     print(f"   Max Steer Angle: {wheel.max_steer_angle}")
        #     print(f"   Radius: {wheel.radius}")
        #     print(f"   Max Brake Torque: {wheel.max_brake_torque}")


    def reset_solver(self):
        '''
        # ipopt设置:
        # ipopt.max_iter: 最大迭代次数
        # ipopt.print_level: 输出信息的详细级别，0 表示关闭输出
        # print_time: 控制是否输出求解时间
        # ipopt.acceptable_tol: 接受的KKT值的容忍度
        # ipopt.acceptable_obj_change_tol: 接受的目标函数变化的容忍度
        opts_setting = {'ipopt.max_iter': 1000, 'ipopt.print_level': 0, 'print_time': 0, 'ipopt.acceptable_tol': 1e-8,'ipopt.acceptable_obj_change_tol': 1e-8}
        '''
        opts_setting = {'ipopt.max_iter': 1000, 'ipopt.print_level': 0, 'print_time': 0, 'ipopt.acceptable_tol': 1e-6,'ipopt.acceptable_obj_change_tol': 1e-8, 'tol':1e-7}
    #     opts_setting = {
    # 'ipopt.max_iter': 2000,
    # 'ipopt.tol': 1e-5,          
    # 'ipopt.constr_viol_tol': 1e-4,
    # 'ipopt.alpha_for_y': 'safer',
    # 'ipopt.mu_strategy': 'adaptive',
    # 'ipopt.linear_solver': 'ma57'  
                        # }
        self.opti = ca.Opti()
        opts = {
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.max_cpu_time': 0.05     
        }
        self.opti.solver('ipopt', opts, opts_setting)
        self.is_success = False
        
        self.X = self.opti.variable(4, self.horizon + 1)  # State: (x, y, theta, v)
        self.U = self.opti.variable(2, self.horizon)  # Control (delta, a)
        if self.slack:
            #slack variables setting
            self.slack_epsilon = self.opti.variable()
            # self.opti.subject_to(self.opti.bounded(0 , self.slack_epsilon, 0.0007))
            self.slack_epsilon = 0.0007
            self.slack_variable = self.opti.variable(1, 1)
            self.slack_variable1 = ca.vertcat(self.slack_variable ,self.slack_variable, self.slack_variable, self.slack_variable)
            self.opti.subject_to(self.opti.bounded(0, self.slack_variable, 0.01 ))  #可动的松弛变量，限制在0.01，
        self.ob_predicts_values = []
        self.predict_centers = []
        if not self.slack:
            for k in range(self.horizon):
                self.opti.subject_to(self.X[:, k + 1] == vehicle_model(self.X[:, k], self.U[:, k], self.dt))
        else:
            for k in range(self.horizon):
            # slack variables for dynamics constraints
                slack_lower = -1*self.slack_epsilon * ca.fabs(vehicle_model(self.X[:, k], self.U[:, k], self.dt))
                slack_upper = +1*self.slack_epsilon * ca.fabs(vehicle_model(self.X[:, k], self.U[:, k], self.dt))
                self.opti.subject_to(self.opti.bounded(-self.slack_variable1 + slack_lower+vehicle_model(self.X[:, k], self.U[:, k],self.dt),
                                                    self.X[:, k + 1] ,
                                                    self.slack_variable1 + slack_upper+vehicle_model(self.X[:, k], self.U[:, k],self.dt)
                                                    ))
            
        for k in range(self.horizon):
            self.opti.subject_to(self.U[0, k] <= MAX_CONTROL_WHEEL_ANGLE_RAD)   #最大转角约束
            self.opti.subject_to(self.U[0, k] >= -MAX_CONTROL_WHEEL_ANGLE_RAD)
            self.opti.subject_to(self.U[1, k] <= MAX_CONTROL_ACCELERATION_M_S_2)  #最大加/减速度约束
            self.opti.subject_to(self.U[1, k] >= MAX_CONTROL_BRAKING_M_S_2)


    def set_init_vehicle_state(self, other_vehicle_list: list=None):
        x,y ,_,_, v,theta = self.get_vehicle_information()
        if not self.slack:
            self.opti.subject_to(self.X[:, 0] == ca.vertcat(x, y, theta, v))
        else:
            slack_lower = -1 * self.slack_epsilon * ca.fabs(ca.vertcat(x, y, theta, v)) - self.slack_variable1
            slack_upper = +1 * self.slack_epsilon * ca.fabs(ca.vertcat(x, y, theta, v)) + self.slack_variable1
            self.opti.subject_to(self.opti.bounded(slack_lower+(ca.vertcat(x, y, theta, v)),
                                                self.X[:, 0],
                                                slack_upper+(ca.vertcat(x, y, theta, v))
                                                )
                                )
    # another formulation of initial condition with slack variables
        # self.opti.subject_to(ca.norm_2(self.X[:, 0] - ca.vertcat(x, y, theta, v)) <= +1 * self.slack_epsilon)  
        # self.opti.subject_to(ca.norm_2(self.X[:, 0] - ca.vertcat(x, y, theta, v)) >= -1 * self.slack_epsilon) 

        #initial value is important. we provide two different initial guesses to help solver find feasible solution
        self.initial_guess=[]
        initial_X_guess_left = ca.vertcat(x+0*v * ca.cos(theta) * self.dt, y+0*v * ca.sin(theta) * self.dt, theta-ca.pi/2, v)
        for k in range(1, self.horizon+1): #left turn initial guess
            initial_X_guess_left = ca.horzcat(initial_X_guess_left, ca.vertcat(x+k*v * ca.cos(theta) * self.dt, y+k*v * ca.sin(theta) * self.dt, theta-ca.pi/2, v)) 
        initial_U_guess_left = ca.vertcat(0 , -0.5) 
        for k in range(1,self.horizon):
            initial_U_guess_left = ca.horzcat(initial_U_guess_left, ca.vertcat(0 , -0.5))
        self.initial_guess.append([initial_X_guess_left, initial_U_guess_left])

        initial_X_guess_right = ca.vertcat(x+0*v * ca.cos(theta) * self.dt, y+0*v * ca.sin(theta) * self.dt, theta, v)
        for k in range(1, self.horizon+1): #right turn initial guess
            initial_X_guess_right = ca.horzcat(initial_X_guess_right, ca.vertcat(x+k*v * ca.cos(theta) * self.dt, y+k*v * ca.sin(theta) * self.dt, theta, v)) 
        initial_U_guess_right = ca.vertcat(0 , 0)
        for k in range(1,self.horizon):             
            initial_U_guess_right = ca.horzcat(initial_U_guess_right, ca.vertcat(0 , 0))
        self.initial_guess.append([initial_X_guess_right, initial_U_guess_right])

        if not self.cbf_consideration: 
            if not other_vehicle_list== None:
                warnings.warn('self.cbf_consideration=False, only if self.cbf_consideration = True will take other vehicles into consideration!!')
            return
        if other_vehicle_list==None: 
            warnings.warn('Consider cbf， but no other vehicles information input!!')
            return
        
        
        for temp_vehicle in other_vehicle_list:
            
            if self.vehicle_distance(temp_vehicle, self.ego_vehicle) > self.detected_radius_forCBF: continue
            x_ob,y_ob,v_x_ob,v_y_ob,_,theta_ob = self.get_vehicle_information(temp_vehicle)

            temp_predict_centers = [[[],[]],[[],[]] ]

            radius_temp_vehicle1 = np.sqrt (self.ego_vehicle.bounding_box.extent.x**2/4. + self.ego_vehicle.bounding_box.extent.y**2)
            radius_temp_vehicle2 = np.sqrt (temp_vehicle.bounding_box.extent.x**2/4. + temp_vehicle.bounding_box.extent.y**2)
            centers1 = self.get_two_centers(self.ego_vehicle)
            centers2 = self.get_two_centers(temp_vehicle)
            radius_temp_sum = (radius_temp_vehicle1 + radius_temp_vehicle2) * self.Expansion_rate_forCBF
            temp_ob_predict_values = [[],[]] 

            #the position of center
            temp_predict_centers[0][0] = ca.vertcat (temp_predict_centers[0][0] , centers1[0][0])
            temp_predict_centers[0][1] = ca.vertcat (temp_predict_centers[0][1] , centers1[0][1])
            temp_predict_centers[1][0] = ca.vertcat (temp_predict_centers[1][0] , centers1[1][0])
            temp_predict_centers[1][1] = ca.vertcat (temp_predict_centers[1][1] , centers1[1][1])
            for k in range(self.horizon):

                # radius_temp_vehicle = np.sqrt (temp_vehicle.bounding_box.extent.x**2 + temp_vehicle.bounding_box.extent.y**2)
                
                # x_ob += v_x_ob * self.dt
                # y_ob += v_y_ob * self.dt

                # temp_ob_predict_values[0].append(x_ob)
                # temp_ob_predict_values[1].append(y_ob)

                # self.opti.subject_to(((x_ob-self.X[0, k + 1] )**2 + (y_ob-self.X[1, k + 1] )**2 >=self.Expansion_rate_forCBF* (self.excircle_safe_radius+radius_temp_vehicle)**2))

                '''
                 ___
                /| |\
               / | | \  
              |  | |  |
               \ | | /  
                \|_|/    
                
                '''
                # radius_temp_vehicle = np.sqrt (temp_vehicle.bounding_box.extent.x**2 + temp_vehicle.bounding_box.extent.y**2)
                # barriar_func = (x_ob-self.X[0, k ] )**2 + (y_ob-self.X[1, k ] )**2 - (self.excircle_safe_radius+radius_temp_vehicle)**2
                # # (self.excircle_safe_radius+radius_temp_vehicle)**2
                # x_ob += v_x_ob * self.dt
                # y_ob += v_y_ob * self.dt
                # temp_ob_predict_values.append
                # barriar_func_next = (x_ob-self.X[0, k + 1] )**2 + (y_ob-self.X[1, k + 1] )**2 - (self.excircle_safe_radius+radius_temp_vehicle)**2
                # self.opti.subject_to (barriar_func_next - barriar_func + self.gamma_forCBF * barriar_func >= 0)

                #two circle cbf   
                '''
                 ___
                /| |\
                \| |/  
                /| |\
                \|_|/  
                
                
                '''
                '''

                x' = | cosθ  sinθ| |x|
                y' = |-sinθ  cosθ| |y|
                
                '''
                temp_predict_centers[0][0] = ca.vertcat (temp_predict_centers[0][0] , self.X[0, k+1] +  
                    ca.cos(-self.X[2, k+1]+theta) * (- x + centers1[0][0])+
                    ca.sin(-self.X[2, k+1]+theta) * (- y + centers1[0][1]))
                temp_predict_centers[0][1] = ca.vertcat (temp_predict_centers[0][1] , self.X[1, k+1] -  
                    ca.sin(-self.X[2, k+1]+theta) * (- x + centers1[0][0])+
                    ca.cos(-self.X[2, k+1]+theta) * (- y + centers1[0][1]))
                temp_predict_centers[1][0] = ca.vertcat (temp_predict_centers[1][0] , self.X[0, k+1] +  
                    ca.cos(-self.X[2, k+1]+theta) * (- x + centers1[1][0])+
                    ca.sin(-self.X[2, k+1]+theta) * (- y + centers1[1][1]))
                temp_predict_centers[1][1] = ca.vertcat (temp_predict_centers[1][1] , self.X[1, k+1] -  
                    ca.sin(-self.X[2, k+1]+theta) * (- x + centers1[1][0])+
                    ca.cos(-self.X[2, k+1]+theta) * (- y + centers1[1][1]))
                for cir_cen2 in centers2:
                    barriar_func_1 = (cir_cen2[0]- temp_predict_centers[1][0][k] )**2 \
                        + ( cir_cen2[1]-temp_predict_centers[1][1][k] )**2 -(radius_temp_sum)**2     #正的向量
                    barriar_func_2 = (cir_cen2[0]- temp_predict_centers[0][0][k] )**2 \
                        + ( cir_cen2[1]- temp_predict_centers[0][1][k] )**2 -(radius_temp_sum)**2     #负的向量
                    cir_cen2[0] += v_x_ob * self.dt
                    cir_cen2[1] += v_y_ob * self.dt
                    
                    barriar_func_next_1 = (cir_cen2[0]-temp_predict_centers[1][0][k+1]  )**2 \
                        + ( cir_cen2[1]- temp_predict_centers[1][1][k+1]  )**2 -(radius_temp_sum)**2
                    barriar_func_next_2 = (cir_cen2[0]-temp_predict_centers[0][0][k+1] )**2 \
                        + ( cir_cen2[1]- temp_predict_centers[0][1][k+1] )**2 -(radius_temp_sum)**2
                    
                    #todo 
                    # barriar_func_2 = (cir_cen2[0]- self.X[0, k]  )**2 \
                    #     + ( cir_cen2[1]- self.X[1, k]  )**2 -(radius_temp_sum)**2     #minus
                    # #注意这个速度每个k只更新一次就好,
                    # cir_cen2[0] += v_x_ob * self.dt
                    # cir_cen2[1] += v_y_ob * self.dt
                    # barriar_func_next_2 = (cir_cen2[0]-self.X[0, k + 1]  )**2 \
                    #     + ( cir_cen2[1]- self.X[1, k + 1]  )**2 -(radius_temp_sum)**2
                    #todo 

                    #! set all the constrainst may be too tight to get solution
                    # self.opti.subject_to ( barriar_func_1 >= 0)
                    # self.opti.subject_to ( barriar_func_next_2 >= 0)  
                    # self.opti.subject_to (barriar_func_next_1 - barriar_func_1 + self.gamma_forCBF * barriar_func_1 >= 0 )
                    self.opti.subject_to (barriar_func_next_2 - barriar_func_2 + self.gamma_forCBF * barriar_func_2 >= 0 ) 

                temp_ob_predict_values[0].append(centers2[0][0])  #随便记录一个圆心的都行
                temp_ob_predict_values[1].append(centers2[0][1])

            self.predict_centers.append(temp_predict_centers)
            # if not len(temp_ob_predict_values[0]) == 0:
            self.ob_predicts_values.append(temp_ob_predict_values)


    def update_cost_function(self, x_ref, y_ref, theta_ref, v_ref, log = False):
        

        residual_length = len(x_ref)
        if not (residual_length==len(y_ref) and residual_length==len(theta_ref) and residual_length==len(v_ref)):
            # print(x_ref)
            # print(y_ref)
            # print(theta_ref)
            # print(v_ref)
            raise Exception('dimension error')
           
        
        self.cost = 0
        for k in range(residual_length):
            fine_x = ca.if_else(ca.fabs(self.X[0, k] - x_ref[k]) > PATH_TOLERANCE_M,
                                FINE_X_COEF * (self.X[0, k] - x_ref[k]) ** 2, 0)
            fine_y = ca.if_else(ca.fabs(self.X[1, k] - y_ref[k]) > PATH_TOLERANCE_M,
                                FINE_Y_COEF * (self.X[1, k] - y_ref[k]) ** 2, 0)
            

            fine_v = FINE_V_COEF * (self.X[3, k] - v_ref[k]) ** 2

            # fine_steer = FINE_STEER_COEF * ca.fabs(self.U[0, k])
            fine_steer = FINE_STEER_COEF * self.U[0, k] ** 2
            fine_acc = FINE_ACC_COEF * self.U[1, k] ** 2
            fine_theta = FINE_THETA_COEF * (self.X[2, k] - theta_ref[k]) ** 2

            if k < residual_length - 1:
                lateral_deviation = calculate_lateral_deviation(self.X[0, k], self.X[1, k], x_ref[k], y_ref[k], x_ref[k + 1], y_ref[k + 1])
            else:
                lateral_deviation = 0

            fine_lateral = FINE_LATERAL_COEF * lateral_deviation ** 2

            fine_steer_dot = 0
            fine_acc_dot = 0
            if k > 0:
                # fine_steer_dot += FINE_STEER_DOT_COEF * ca.fabs(self.U[0, k] - self.U[0, k - 1])
                fine_steer_dot += FINE_STEER_DOT_COEF * (self.U[0, k] - self.U[0, k - 1]) ** 2
                fine_acc_dot += FINE_ACC_DOT_COEF * (self.U[1, k] - self.U[1, k - 1]) ** 2

            self.cost += fine_x + fine_y + fine_v + fine_steer + fine_acc + fine_steer_dot + fine_acc_dot + fine_theta + fine_lateral
        if not self.slack:
            self.opti.minimize(self.cost )
        else:
            self.opti.minimize(self.cost + 100* self.slack_variable + 1000* self.slack_epsilon)
        self.logcost = log
        if log:
            self._cost_record = {}
            self._cost_record['fine_x'] = fine_x
            self._cost_record['fine_y'] = fine_y
            self._cost_record['fine_v'] = fine_v
            self._cost_record['fine_steer'] = fine_steer
            self._cost_record['fine_acc'] = fine_acc
            self._cost_record['fine_steer_dot'] = fine_steer_dot
            self._cost_record['fine_acc_dot'] = fine_acc_dot
            self._cost_record['fine_theta'] = fine_theta
            self._cost_record['fine_lateral'] = fine_lateral


    def solve(self):
        self.solve_times += 1
        solutions = []
        cost_values = []
        for guess in self.initial_guess:

            try:
                self.opti.set_initial(self.X,guess[0])
                self.opti.set_initial(self.U,guess[1])
                sol_tmp = self.opti.solve()
                solutions.append(sol_tmp)
                cost_values.append(self.opti.debug.value(self.cost))
   
            except Exception as ex:
# to check debug values
                # self.opti.debug.value(self.X)  
                # vehicle_model(self.opti.debug.value(self.X[:,0]),self.opti.debug.value(self.U) [:,0], 0.05  )
                # self.opti.debug.value((self.ob_predicts_values[0][0][1]-self.X[0,1] )**2 + (self.ob_predicts_values[0][1][1]-self.X[1,1] )**2 )
                # (np.sqrt (self.ego_vehicle.bounding_box.extent.x**2/4. + self.ego_vehicle.bounding_box.extent.y**2)*2* self.Expansion_rate_forCBF)**2
                # self.opti.debug.value(self.predict_centers[0][0][0])
                # self.opti.debug.value(self.predict_centers[0][0][1])
                # self.opti.debug.value(self.X[2,0]) + 10/ 2.875 * np.tan(self.opti.debug.value(self.U[0,0])) * 0.05

                # print(f'error: {ex} occurs when solving mpc')
                # print("Error or delay upon MPC solution calculation. Previous calculated control value will be used")
                # print(self.sol.stats()['iter_count'])  
                if self.show_infeasibilities:
                    self.opti.debug.show_infeasibilities() # 识别有问题的约束
                continue
        if solutions:
            self.is_success = True
            best_index = cost_values.index(min(cost_values)) 
            # if costs are close, ramdomly pick one
            if len(cost_values) == 2:
                if abs(cost_values[0] - cost_values[1]) / min(cost_values) < 0.1: 
                    best_index = 0
            self.sol = solutions[best_index]
            wheel_angle_rad, acceleration_m_s_2 = self.get_controls_value()
            # self.control_buffer["acceleration"] = self.control_buffer["acceleration"][1:] + [acceleration_m_s_2]
            # self.control_buffer["wheel_angle"] = self.control_buffer["wheel_angle"][1:] + [wheel_angle_rad]
            self.control_buffer["acceleration"] = self.sol.value(self.U[0, :])
            self.control_buffer["wheel_angle"] = self.sol.value(self.U[1, :])
            self.buffer_index = 0
        else:
            self.is_success = False
        self.get_predict_centers_values()
        return self.opti.debug.value(self.X)
        
    def get_predict_centers_values(self):
        if self.predict_centers:
            for i,car in enumerate(self.predict_centers):
                for j,center in enumerate(car):
                    for k,cood in enumerate (center):
                        # for t,value in enumerate(cood):
                        self.predict_centers[i][j][k] = self.opti.debug.value(cood)

    def get_cost_record(self):
        if self.logcost and self.is_success:
            record = {}
            for key in self._cost_record.keys():
                record[key] = self.opti.debug.value(self._cost_record[key])
            return record
        else:
            # print('未记录或尚未求解')
            return None
                  # record = {'fine_x':self.opti.debug.value(fine_x), 'fine_y':self.opti.debug.value(fine_y), 'fine_v':self.opti.debug.value(fine_v), 'fine_steer':self.opti.debug.value(fine_steer), 'fine_acc':self.opti.debug.value (fine_acc), 'fine_steer_dot':self.opti.debug.value(fine_steer_dot), 'fine_acc_dot':self.opti.debug.value(fine_acc_dot), 'fine_theta': self.opti.debug.value(fine_theta), 'fine_lateral': self.opti.debug.value(fine_lateral)}

    def get_controls_value(self):
        if self.is_success:
            wheel_angle_rad = self.sol.value(self.U[0, 0])
            acceleration_m_s_2 = self.sol.value(self.U[1, 0])
        else:
            if self.buffer_index < self.horizon:
                acceleration_m_s_2 = self.control_buffer["acceleration"][self.buffer_index]
                wheel_angle_rad = self.control_buffer["wheel_angle"][self.buffer_index]
                self.buffer_index += 1
            else:
                raise Exception("Control buffer is empty.")

        return wheel_angle_rad, acceleration_m_s_2

    def get_optimized_cost(self):
        return self.sol.value(self.cost)
    
    
    def get_vehicle_information(self,vehicle = None):
        if vehicle == None:
            vehicle = self.ego_vehicle
        x = vehicle.get_location().x
        y = vehicle.get_location().y
        vx = vehicle.get_velocity().x
        vy = vehicle.get_velocity().y
        v = np.sqrt(vx**2+vy**2)
        transform = vehicle.get_transform()
        theta = np.deg2rad(transform.rotation.yaw)
        vx = v * np.cos(theta)
        vy = v * np.sin(theta)
        return[x,y,vx,vy,v,theta]
    
    def waypoints_processor(self ,waypoints):
        if len(waypoints)==0: return
        x_ref = [item.transform.location.x for item in waypoints]
        y_ref = [item.transform.location.y for item in waypoints]
        theta_ref = [np.deg2rad(item.transform.rotation.yaw) for item in waypoints]
        return x_ref, y_ref, theta_ref
    
    def set_next_Nwaypoints(self ,waypoints):
        '''if length of waypoints exceed horizon, then cut it to horizon length'''

        if len(waypoints)> self.horizon:
            x_ref = [item.transform.location.x for item in waypoints][0:self.horizon]
            y_ref = [item.transform.location.y for item in waypoints][0:self.horizon]
            theta_ref = [np.deg2rad(item.transform.rotation.yaw) for item in waypoints][0:self.horizon]
        else:
            x_ref = [item.transform.location.x for item in waypoints]
            y_ref = [item.transform.location.y for item in waypoints]
            theta_ref = [np.deg2rad(item.transform.rotation.yaw) for item in waypoints]
        return x_ref, y_ref, theta_ref


    @staticmethod
    def process_control_inputs(wheel_angle_rad, acceleration_m_s_2):
        if acceleration_m_s_2 == 0:
            throttle = 0
            brake = 0
        elif acceleration_m_s_2 < 0:
            throttle = 0
            brake = acceleration_m_s_2 / MAX_CONTROL_BRAKING_M_S_2 
        else:
            throttle = acceleration_m_s_2 / MAX_CONTROL_ACCELERATION_M_S_2
            brake = 0
        steer = wheel_angle_rad / MAX_CONTROL_WHEEL_ANGLE_RAD
        return np.clip(throttle,0.0,1.0), np.clip(brake,0.0,1.0), np.clip(steer,-1.0,1.0)
    
    @staticmethod
    def process_CarlaControl_to_Actual(throttle: float, brake: float, steer: float):
        if throttle == 0:
            acceleration_m_s_2 = MAX_CONTROL_BRAKING_M_S_2 * brake
        if brake == 0:
            acceleration_m_s_2 = throttle * MAX_CONTROL_ACCELERATION_M_S_2
        wheel_angle_rad = steer * MAX_CONTROL_WHEEL_ANGLE_RAD
        return wheel_angle_rad, acceleration_m_s_2
    

    #坐标系转化
    @staticmethod
    def create_bb_points(vehicle):
        """
        创建车辆坐标系下的bounding box顶点。 注意这里的索引是坐标，不是矩阵的第零行
        """
        cords = np.zeros((8, 4))
        extent = vehicle.bounding_box.extent
        cords[0, :] = np.array([extent.x, extent.y, -extent.z, 1])
        cords[1, :] = np.array([-extent.x, extent.y, -extent.z, 1])
        cords[2, :] = np.array([-extent.x, -extent.y, -extent.z, 1])
        cords[3, :] = np.array([extent.x, -extent.y, -extent.z, 1])
        cords[4, :] = np.array([extent.x, extent.y, extent.z, 1])
        cords[5, :] = np.array([-extent.x, extent.y, extent.z, 1])
        cords[6, :] = np.array([-extent.x, -extent.y, extent.z, 1])
        cords[7, :] = np.array([extent.x, -extent.y, extent.z, 1])
        return cords
    @staticmethod
    def get_matrix(transform):
        """
        从carla.Transform对象获取变换矩阵。
        """
        rotation = transform.rotation
        location = transform.location
        c_y = np.cos(np.radians(rotation.yaw))
        s_y = np.sin(np.radians(rotation.yaw))
        c_r = np.cos(np.radians(rotation.roll))
        s_r = np.sin(np.radians(rotation.roll))
        c_p = np.cos(np.radians(rotation.pitch))
        s_p = np.sin(np.radians(rotation.pitch))
        matrix = np.matrix(np.identity(4))
        matrix[0, 3] = location.x
        matrix[1, 3] = location.y
        matrix[2, 3] = location.z
        matrix[0, 0] = c_p * c_y
        matrix[0, 1] = c_y * s_p * s_r - s_y * c_r
        matrix[0, 2] = -c_y * s_p * c_r - s_y * s_r
        matrix[1, 0] = s_y * c_p
        matrix[1, 1] = s_y * s_p * s_r + c_y * c_r
        matrix[1, 2] = -s_y * s_p * c_r + c_y * s_r
        matrix[2, 0] = s_p
        matrix[2, 1] = -c_p * s_r
        matrix[2, 2] = c_p * c_r
        return matrix
    
    @staticmethod 
    def vehicle_to_world(vehicle):
        """
        将车辆坐标系下的bounding box转换到世界坐标系。
        """
        # 获取车辆的bounding box信息
        obj_bbox = vehicle.bounding_box
        bbox_size = [obj_bbox.extent.x, obj_bbox.extent.y, obj_bbox.extent.z]

        # 获取车辆坐标系下的bounding box顶点
        cords = MpcController.create_bb_points(vehicle)

        # 获取车辆的变换矩阵
        obj_transform = vehicle.get_transform()
        obj_world_matrix = MpcController.get_matrix(obj_transform)

        # 将车辆坐标系下的bounding box顶点转换到世界坐标系
        world_cords = np.dot(obj_world_matrix, np.transpose(cords))

        return world_cords


    def get_two_centers (self, vehicle):
        #注意坐标系转化之后坐标轴对应关系也变了，x轴转化过去对应的是y轴
        Extents_in_WordCord = self.vehicle_to_world(vehicle)
        center1 = np.zeros(3)
        center2 = np.zeros(3)
        for i in range(3):
            center1[i] = ((Extents_in_WordCord[i,0] + Extents_in_WordCord[i,3])/2 + ((Extents_in_WordCord[i,5] + Extents_in_WordCord[i,7])/2))/2
            center2[i] = ((Extents_in_WordCord[i,1] + Extents_in_WordCord[i,2])/2 + ((Extents_in_WordCord[i,5] + Extents_in_WordCord[i,7])/2))/2
        return [center1, center2]
    
    def vehicle_distance(self, *vehicles):
        x0, y0, _, _, _, _ = self.get_vehicle_information(vehicles[0])
        x1, y1, _, _, _, _ = self.get_vehicle_information(vehicles[1])
        # if abs(vehicles[0].get_location().z - vehicles[1].get_location().z)>1.5:
        #     raise Exception('two cars may appear in different height')
        return np.sqrt( (x0-x1)**2 + (y0-y1)**2  )