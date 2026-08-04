import casadi as ca
from .config import L
r_len = L/2   #! 大约认为前后轴等长L/2
f_len = L - r_len
def vehicle_model(x, u, dt):
    '''
    x' = v * cosθ
    y' = v * sinθ
    theta' = velocity /L *tan（delta）
    v' = acc
    

         | v * cosθ |   | 0   0 |
    X' = | v * sinθ | + | 0   0 | * |  tanβ/L |
         |    0     |   | v   0 |   |  acc    |
         |    0     |   | 0   1 |
    x' =     f(x)     +     g(x)  *     u
    '''

    x_pos = x[0]
    y_pos = x[1]
    theta = x[2]
    v = x[3]

    delta = u[0]
    a = u[1]

    beta = ca.atan((r_len / (r_len + f_len)) * ca.tan(delta))
    x_pos_next = x_pos + v * ca.cos(theta + beta) * dt
    y_pos_next = y_pos + v * ca.sin(theta + beta) * dt
    theta_next = theta +  v / r_len * ca.sin(beta) * dt    #前悬长度大概是1/3？
    v_next = v + a * dt

    return ca.vertcat(x_pos_next, y_pos_next, theta_next, v_next)



#     x_pos = x[0]
#     y_pos = x[1]
#     theta = x[2]
#     v = x[3]

#     delta = u[0]
#     a = u[1]

#     x_pos_next = x_pos + v * ca.cos(theta) * dt
#     y_pos_next = y_pos + v * ca.sin(theta) * dt
#     theta_next = theta + v / L * ca.tan(delta) * dt
#     v_next = v + a * dt

#     return ca.vertcat(x_pos_next, y_pos_next, theta_next, v_next)

     


