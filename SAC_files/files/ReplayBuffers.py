import random 
import torch
import numpy as np
from collections import namedtuple, deque
import copy

class ReplayBuffer:
    """Fixed-size buffer to store experience tuples."""

    def __init__(self, buffer_size, batch_size, device, seed, gamma, n_step=1, parallel_env=1, ere=False):
        """Initialize a ReplayBuffer object.
        Params
        ======
            buffer_size (int): maximum size of buffer
            batch_size (int): size of each training batch
            seed (int): random seed
        """
        self.device = device
        self.memory = deque(maxlen=buffer_size)  
        self.batch_size = batch_size
        self.n_step = n_step
        self.n_step_buffer = [deque(maxlen=self.n_step) for i in range(parallel_env)]
        self.parallel_env = parallel_env
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        self.seed = random.seed(seed)
        self.gamma = gamma
        self.iter_ = 0
        self.ere = ere
    
    def add(self, state, action, reward, next_state, done):
        """Add a new experience to memory."""
        if self.iter_ == self.parallel_env:
            self.iter_ = 0
        self.n_step_buffer[self.iter_].append((state, action, reward, next_state, done))
        if len(self.n_step_buffer[self.iter_]) == self.n_step:
            state, action, reward, next_state, done = self.calc_multistep_return(self.n_step_buffer[self.iter_])
            e = self.experience(state, action, reward, next_state, done)
            self.memory.append(e)
        self.iter_ += 1

    def calc_multistep_return(self, n_step_buffer):
        Return = 0
        for idx in range(self.n_step):
            Return += self.gamma**idx * n_step_buffer[idx][2]
        
        return n_step_buffer[0][0], n_step_buffer[0][1], Return, n_step_buffer[-1][3], n_step_buffer[-1][4]
        
    
    
    def sample(self):
        """Randomly sample a batch of experiences from memory."""
        experiences = random.sample(self.memory, k=self.batch_size)
        #这里分别用stack和vstack把reward和dones调整和其他一样的维度了【batch-size， feature-size】

        states = torch.from_numpy(np.stack([e.state for e in experiences if e is not None])).float().to(self.device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).float().to(self.device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float().to(self.device)
        next_states = torch.from_numpy(np.stack([e.next_state for e in experiences if e is not None])).float().to(self.device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences if e is not None]).astype(np.uint8)).float().to(self.device)

        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        """Return the current size of internal memory."""
        return len(self.memory)
    
class Sequential_ReplayBuffer(object):
    def __init__(self, buffer_size, batch_size, sequence_length, device, seed, gamma) -> None:
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.temporal_buffer = deque(maxlen=sequence_length)
        self.device = device
        self.experience = namedtuple("Experience", field_names=["state", "action", "risk", "next_state","reward", "done"])  #具名元组，字如其名
        self.seed = random.seed(seed)
        self.gamma = gamma
        
    def add(self, state, action, risk, next_state, reward , done):
        e = self.experience(state, action, risk,  next_state, reward, done)
        self.temporal_buffer.append(e) 
        # 如果当前序列的长度达到了 sequence_length，则将其保存到记忆中
        #! 注意这边要深拷贝
        #! 这里为了保持所有输入量维度统一，给reward和done新增一个维度

        if len(self.temporal_buffer) == self.sequence_length:
            self.memory.append( copy.deepcopy(self.temporal_buffer) )
        if done == 1 : #终止，清空暂存区,避免不同幕的样本连在一起
            self.temporal_buffer.clear()


    def sample(self):
        # 随机采样 batch_size 个序列
        indices = np.random.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[i] for i in indices]
        
        # 将每个序列中的数据解包
        states, actions, risks, next_states, rewards, dones = [], [], [], [], [], []
        for sequence in batch:
            # 这里把具名数组的几个部分按顺序拆开了，每个seq_xxx都是长度为时序的元组
            seq_states, seq_actions, seq_risks, seq_next_states, seq_rewards, seq_dones = zip(*sequence)
            states.append(torch.tensor(np.array(seq_states), dtype=torch.float32))
            actions.append(torch.tensor(np.array(seq_actions), dtype=torch.float32))
            risks.append(torch.tensor(np.array(seq_risks), dtype=torch.float32))
            next_states.append(torch.tensor(np.array(seq_next_states), dtype=torch.float32))
            rewards.append(torch.tensor(np.array(seq_rewards), dtype=torch.float32 ))
            dones.append(torch.tensor(np.array(seq_dones), dtype=torch.int))
        
        # 将列表转换为张量
        # torch.Size([batch, sequence length, features])
        states = torch.stack(states).to(self.device) 
        actions = torch.stack(actions).to(self.device)
        risks = torch.stack(risks).to(self.device).unsqueeze(-1)
        next_states = torch.stack(next_states).to(self.device)
        rewards = torch.stack(rewards).to(self.device).unsqueeze(-1)
        dones = torch.stack(dones).to(self.device).unsqueeze(-1)
        
        return states, actions, risks, next_states, rewards, dones
    
    def __len__(self):
        """Return the current size of internal memory."""
        return len(self.memory)
    
class PrioritizedReplay(object):
    """
    Proportional Prioritization
    """
    def __init__(self, capacity, batch_size, device, seed, gamma=0.99, alpha=0.6, beta_start = 0.4, beta_frames=100000, n_step=1, parallel_env=1, ere=False):
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.device = device
        self.frame = 1 #for beta calculation
        self.batch_size = batch_size
        self.capacity   = capacity
        self.buffer     = []
        self.pos        = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.seed = np.random.seed(seed)
        self.n_step = n_step
        self.parallel_env = parallel_env
        self.n_step_buffer = [deque(maxlen=self.n_step) for i in range(parallel_env)]
        self.iter_ = 0
        self.gamma = gamma
        self.ere = ere
        self.sample = self.sample_
        if ere == False:
            self.sample = self.sample_
        else:
            self.sample = self.sample_ere
    
    def beta_by_frame(self, frame_idx):
        """
        Linearly increases beta from beta_start to 1 over time from 1 to beta_frames.
        
        3.4 ANNEALING THE BIAS (Paper: PER)
        We therefore exploit the flexibility of annealing the amount of importance-sampling
        correction over time, by defining a schedule on the exponent 
        that reaches 1 only at the end of learning. In practice, we linearly anneal from its initial value 0 to 1
        """
        return min(1.0, self.beta_start + frame_idx * (1.0 - self.beta_start) / self.beta_frames)
    
    def calc_multistep_return(self,n_step_buffer):
        Return = 0
        for idx in range(self.n_step):
            Return += self.gamma**idx * n_step_buffer[idx][2]
        
        return n_step_buffer[0][0], n_step_buffer[0][1], Return, n_step_buffer[-1][3], n_step_buffer[-1][4]


    def add(self, state, action, reward, next_state, done):
        if self.iter_ == self.parallel_env:
            self.iter_ = 0
        assert state.ndim == next_state.ndim
        state      = np.expand_dims(state, 0)
        next_state = np.expand_dims(next_state, 0)
        action = torch.from_numpy(action).unsqueeze(0)
        
        # n_step calc
        self.n_step_buffer[self.iter_].append((state, action, reward, next_state, done))
        if len(self.n_step_buffer[self.iter_]) == self.n_step:
            state, action, reward, next_state, done = self.calc_multistep_return(self.n_step_buffer[self.iter_])

        max_prio = self.priorities.max() if self.buffer else 1.0 # gives max priority if buffer is not empty else 1

        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            # puts the new data on the position of the oldes since it circles via pos variable
            # since if len(buffer) == capacity -> pos == 0 -> oldest memory (at least for the first round?) 
            self.buffer[self.pos] = (state, action, reward, next_state, done) 
        
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity # lets the pos circle in the ranges of capacity if pos+1 > cap --> new posi = 0
        self.iter_ += 1
        
    def sample_(self):
        N = len(self.buffer)
        if N == self.capacity:
            prios = self.priorities
        else:
            prios = self.priorities[:self.pos]
            
        # calc P = p^a/sum(p^a)
        probs  = prios ** self.alpha
        P = probs/probs.sum()
        
        #gets the indices depending on the probability p
        indices = np.random.choice(N, self.batch_size, p=P) 
        samples = [self.buffer[idx] for idx in indices]
        
        beta = self.beta_by_frame(self.frame)
        self.frame+=1
                
        #Compute importance-sampling weight
        weights  = (N * P[indices]) ** (-beta)
        # normalize weights
        weights /= weights.max() 
        weights  = np.array(weights, dtype=np.float32) 
        
        states, actions, rewards, next_states, dones = zip(*samples) 

        states      = torch.FloatTensor(np.float32(np.concatenate(states))).to(self.device)
        next_states = torch.FloatTensor(np.float32(np.concatenate(next_states))).to(self.device)
        actions     = torch.cat(actions).to(self.device)
        rewards     = torch.FloatTensor(rewards).to(self.device).unsqueeze(1) 
        dones       = torch.FloatTensor(dones).to(self.device).unsqueeze(1)
        weights    = torch.FloatTensor(weights).unsqueeze(1)

        return states, actions, rewards, next_states, dones, indices, weights
    
    def sample_ere(self, c_k):
            N = len(self.buffer)
            if c_k > N:
                c_k = N
                
            if N == self.capacity:
                prios = np.array(self.priorities)
            else:
                prios = np.array(list(self.priorities)[:c_k])
            
            #(prios)
            # calc P = p^a/sum(p^a)
            probs  = prios ** self.alpha
            P = probs/probs.sum()
            
            #gets the indices depending on the probability p and the c_k range of the buffer
            indices = np.random.choice(c_k, self.batch_size, p=P) 
            samples = [self.buffer[idx] for idx in indices]
            
            beta = self.beta_by_frame(self.frame)
            self.frame+=1
                    
            #Compute importance-sampling weight
            weights  = (c_k * P[indices]) ** (-beta)
            # normalize weights
            weights /= weights.max() 
            weights  = np.array(weights, dtype=np.float32) 
            
            states, actions, rewards, next_states, dones = zip(*samples) 
            states      = torch.FloatTensor(np.float32(np.concatenate(states))).to(self.device)
            next_states = torch.FloatTensor(np.float32(np.concatenate(next_states))).to(self.device)
            actions     = torch.cat(actions).to(self.device)
            rewards     = torch.FloatTensor(rewards).to(self.device).unsqueeze(1) 
            dones       = torch.FloatTensor(dones).to(self.device).unsqueeze(1)
            weights    = torch.FloatTensor(weights).unsqueeze(1)

            return states, actions, rewards, next_states, dones, indices, weights


    def update_priorities(self, batch_indices, batch_priorities):
        for idx, prio in zip(batch_indices, batch_priorities):
            self.priorities[idx] = prio 

    def __len__(self):
        return len(self.buffer)

    