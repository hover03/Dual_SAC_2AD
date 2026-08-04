import numpy as np
from matplotlib import pyplot as plt
plt.switch_backend('agg')
# from src.config import dt


class MPC_Logger:
    def __init__(self,dt):
        self.x_data = []
        self.y_data = []
        self.v_data = []
        self.theta_data = []
        self.x_ref_data = []
        self.y_ref_data = []
        self.v_ref_data = []
        self.theta_ref_data = []
        self.steering_data = []
        self.throttle_data = []
        self.brake_data = []
        self.smallest_distace = []
        self.dt = dt
        self.cost = []
        self.current_figure = None

    def log_controller_input(self, x, y, v, theta, x_ref, y_ref, v_ref, theta_ref, ocars = None, cost=None):
        self.x_data.append(x)
        self.y_data.append(y)
        self.v_data.append(v)
        #注意这里记录的时候又转回角度制了
        self.theta_data.append(theta * 180 / np.pi)
        self.x_ref_data.append(x_ref)
        self.y_ref_data.append(y_ref)
        self.v_ref_data.append(v_ref)
        self.theta_ref_data.append(theta_ref * 180 / np.pi)
        if not ocars==None:
            self.smallest_distace.append( min([np.sqrt((car.get_location().x-x)**2 + (car.get_location().y-y)**2) for car in ocars] ))
        if not cost==None:
            self.cost.append(cost)



    def log_controller_output(self, steering, throttle, brake):
        self.steering_data.append(steering)
        self.throttle_data.append(throttle)
        self.brake_data.append(brake)

    def show_plots(self):
        min_length = min(len(self.x_data), len(self.y_data), len(self.v_data), len(self.theta_data), len(self.x_ref_data), len(self.y_ref_data),
                         len(self.v_ref_data), len(self.theta_ref_data), len(self.steering_data), len(self.throttle_data), len(self.brake_data))
        if min_length == 0: 
            print('日志没有记录')
            return

        self.x_data = self.x_data[:min_length]
        self.y_data = self.y_data[:min_length]
        self.v_data = self.v_data[:min_length]
        self.theta_data = self.theta_data[:min_length]
        self.x_ref_data = self.x_ref_data[:min_length]
        self.y_ref_data = self.y_ref_data[:min_length]
        self.v_ref_data = self.v_ref_data[:min_length]
        self.theta_ref_data = self.theta_ref_data[:min_length]
        self.steering_data = self.steering_data[:min_length]
        self.throttle_data = self.throttle_data[:min_length]
        self.brake_data = self.brake_data[:min_length]


        if not self.smallest_distace==False:
            self.smallest_distace = self.smallest_distace[:min_length]
        if not self.cost==False:
            self.cost = self.cost[:min_length]
            cost_total = {}
            for key in self.cost[0].keys():
                cost_total[key] = 0
            for key in cost_total.keys():
                for item in self.cost:
                    cost_total[key]+=(item[key]) 

        time_axis = np.linspace(0, min_length * self.dt, min_length)

        self.current_figure = plt.figure()
        plt.subplot(241)
        plt.plot(time_axis, self.x_data, label='x (car)')
        plt.plot(time_axis, self.x_ref_data, label='x_ref (reference)', linestyle='--')
        plt.scatter(time_axis, self.x_data, color='blue', s=10)
        plt.scatter(time_axis, self.x_ref_data, color='red', s=10)
        plt.xlabel('Time (s)')
        plt.ylabel('x position (m)')
        plt.legend()
        plt.title('X Position vs Time')

        # plt.figure()
        plt.subplot(242)
        plt.plot(time_axis, self.y_data, label='y (car)')
        plt.plot(time_axis, self.y_ref_data, label='y_ref (reference)', linestyle='--')
        plt.scatter(time_axis, self.y_data, color='blue', s=10)
        plt.scatter(time_axis, self.y_ref_data, color='red', s=10)
        plt.xlabel('Time (s)')
        plt.ylabel('y position (m)')
        plt.legend()
        plt.title('Y Position vs Time')

        # plt.figure()
        plt.subplot(243)
        plt.plot(time_axis, self.v_data, label='v (car)')
        plt.plot(time_axis, self.v_ref_data, label='v_ref (reference)', linestyle='--')
        plt.scatter(time_axis, self.v_data, color='blue', s=10)
        plt.scatter(time_axis, self.v_ref_data, color='red', s=10)
        plt.xlabel('Time (s)')
        plt.ylabel('Speed (m/s)')
        plt.legend()
        plt.title('Speed vs Time')

        # plt.figure()
        plt.subplot(244)
        plt.plot(time_axis, self.theta_data, label='theta (car)')
        plt.plot(time_axis, self.theta_ref_data, label='theta_ref (reference)', linestyle='--')
        plt.scatter(time_axis, self.theta_data, color='blue', s=10)
        plt.scatter(time_axis, self.theta_ref_data, color='red', s=10)
        plt.xlabel('Time (s)')
        plt.ylabel('Theta (deg)')
        plt.legend()
        plt.title('Theta vs Time')

        # plt.figure()
        plt.subplot(245)
        plt.plot(time_axis, self.steering_data, label='Steering Control')
        plt.scatter(time_axis, self.steering_data, color='blue', s=10)
        plt.xlabel('Time (s)')
        plt.ylabel('Steering angle (normalized)')
        plt.legend()
        plt.title('Steering Control vs Time')

        # plt.figure()
        plt.subplot(246)
        plt.plot(time_axis, self.throttle_data, label='Throttle Control')
        plt.plot(time_axis, self.brake_data, label='Brake Control', linestyle='--')
        plt.scatter(time_axis, self.throttle_data, color='blue', s=10)
        plt.scatter(time_axis, self.brake_data, color='red', s=10)
        plt.xlabel('Time (s)')
        plt.ylabel('Throttle/Brake (normalized)')
        plt.legend()
        plt.title('Throttle Control and Brake Control vs Time')

        # plt.figure()
        plt.subplot(247)
        plt.plot(time_axis, self.smallest_distace, label='smallest_distance_with_obstacle')
        plt.scatter(time_axis, self.smallest_distace, color='blue', s=10)
        plt.xlabel('Time (s)')
        plt.ylabel('smallest_distace')
        plt.legend()
        plt.title('smallest_distace vs Time')
        min_indx=np.argmin(self.smallest_distace)#min value index
        plt.plot(time_axis[min_indx],self.smallest_distace[min_indx],'ks')
        show_min='['+str(time_axis[min_indx])+'s,  '+str(self.smallest_distace[min_indx])+']'
        plt.annotate(show_min,xytext=(time_axis[min_indx],self.smallest_distace[min_indx]),xy=(time_axis[min_indx],self.smallest_distace[min_indx]))


        # 获取字典的键和值
        labels = list(cost_total.keys())
        sizes = list(cost_total.values())
        # 绘制饼状图
        # plt.figure(figsize=(8, 8))  # 设置图形大小
        plt.subplot(248)
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, normalize=True)
        plt.title('Pie Chart from Dictionary')  # 添加标题
        plt.axis('equal')  # 确保饼状图是圆形的

        plt.show()
    
    def close_plots(self):
        if self.current_figure:
            plt.close(self.current_figure)