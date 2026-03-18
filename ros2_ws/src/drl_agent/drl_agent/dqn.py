import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DQNetwork(nn.Module):
    def __init__(self, state_dim, num_actions):
        super(DQNetwork, self).__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, num_actions)

    def forward(self, state):
        q = F.relu(self.l1(state))
        q = F.relu(self.l2(q))
        return self.l3(q)

class DQN(object):
    def __init__(self, state_dim, num_actions, discount=0.99, tau=0.005):
        self.q_net = DQNetwork(state_dim, num_actions).to(device)
        self.target_q_net = DQNetwork(state_dim, num_actions).to(device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=3e-4)

        self.num_actions = num_actions
        self.discount = discount
        self.tau = tau

    def select_action(self, state, epsilon=0.1):
        if np.random.uniform(0, 1) < epsilon:
            return np.random.randint(self.num_actions)
        
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            action_values = self.q_net(state)
        return action_values.argmax().item()

    def train(self, replay_buffer, batch_size=256):
        state, action_np, reward, next_state, done = replay_buffer.sample(batch_size)
        
        # Action in ReplayBuffer is continuous shape if shared, but DQN expects discrete indices 
        # Here we assume action contains indices
        action = action_np.long()

        with torch.no_grad():
            target_q_values = self.target_q_net(next_state).max(1, keepdim=True)[0]
            target_q = reward + (1 - done) * self.discount * target_q_values

        q_values = self.q_net(state).gather(1, action)
        loss = F.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update target network
        for param, target_param in zip(self.q_net.parameters(), self.target_q_net.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
