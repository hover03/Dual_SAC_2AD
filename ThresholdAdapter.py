import numpy as np
from scipy.stats import norm, genextreme

class StatisticalThresholdAdapter:
    def __init__(self, current_tao, alpha=0.05, memory_size=1000):
        # 参数设置
        self.alpha = alpha  # 风险容忍水平
        self.memory = []    # 风险记忆窗口
        self.memory_size = memory_size
        self.current_tau = current_tao  # 初始阈值
        self.u_t = 1
        self.v_t = 1
        
    def update_threshold(self, risk_improvement , collision_rate, lambda_):
        """
        基于最新风险序列更新阈值
        :param risk_sequence: 当前场景风险序列 (List[float])
        :return: 更新后的自适应阈值
        """
        delta_tao = risk_improvement   #不要多次一举用符号乘绝对值，不然0的时候会nan
        lambda_term = np.tanh(lambda_)/2. + 0.5   #映射区间到[0,1]
        self.u_t = max(self.u_t * np.exp( -lambda_term ) ,0.01) #lambda低，u-t大，鼓励调整，避免局部收敛
        self.v_t = max(self.v_t * np.exp( -collision_rate) ,0.01) #碰撞率低，v—t大。维持现状，不作调整
        self.u_t = self.u_t/(self.u_t + self.v_t)
        self.v_t = self.v_t/(self.u_t + self.v_t)
        new_tau = self.v_t * self.current_tau + self.u_t * (self.current_tau + delta_tao)  #一部分保留一部分更新，更新的部分应该是原来的加上增量
        self.current_tau = new_tau

    def _update_memory(self, new_risks):
        """更新风险记忆窗口"""
        self.memory.extend(new_risks)
        if len(self.memory) > self.memory_size:
            keep_size = max(self.memory_size, len(new_risks))
            self.memory = self.memory[-keep_size:]