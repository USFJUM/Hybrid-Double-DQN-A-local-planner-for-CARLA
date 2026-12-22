import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, action_dim))

    def forward(self, x):
        return self.net(x)


class DoubleDQN:
    def __init__(self, state_dim, action_dim, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.online = QNetwork(state_dim, action_dim).to(self.device)
        self.target = QNetwork(state_dim, action_dim).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = optim.Adam(self.online.parameters(), lr=cfg.learning_rate)
        self.replay = deque(maxlen=cfg.replay_capacity)
        self.steps = 0
        self.train_steps = 0
        self.loss_value = 0.0

    def epsilon(self):
        frac = min(1.0, self.steps / max(1, self.cfg.epsilon_decay_steps))
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    def act(self, state, mask, training=True):
        self.steps += int(training)
        with torch.no_grad():
            q = self.online(torch.as_tensor(state, device=self.device)[None])[0].cpu().numpy()
        valid = np.flatnonzero(mask > 0.5)
        if len(valid) == 0:
            return None, q
        if training and random.random() < self.epsilon():
            return int(random.choice(valid.tolist())), q
        return int(np.argmax(np.where(mask > 0.5, q, -1e9))), q

    def remember(self, state, action, reward, next_state, next_mask, done):
        self.replay.append((state, action, reward, next_state, next_mask, done))

    def learn(self):
        cfg = self.cfg
        if len(self.replay) < max(cfg.batch_size, cfg.learning_starts):
            return
        if self.steps % cfg.train_every:
            return
        batch = random.sample(self.replay, cfg.batch_size)
        s, a, r, ns, nm, done = (
            torch.as_tensor(np.asarray(col), device=self.device) for col in zip(*batch))
        r, done = r.float(), done.float()
        q = self.online(s).gather(1, a.long()[:, None])[:, 0]
        with torch.no_grad():
            best = self.online(ns).masked_fill(nm < 0.5, -1e9).argmax(1, keepdim=True)
            nxt = self.target(ns).gather(1, best)[:, 0]
            nxt[nm.sum(1) < 0.5] = 0.0
            goal = r + cfg.gamma * (1 - done) * nxt
        loss = nn.functional.smooth_l1_loss(q, goal)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), cfg.gradient_clip)
        self.optimizer.step()
        self.train_steps += 1
        self.loss_value = loss.item()
        if self.train_steps % cfg.target_update_every == 0:
            self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        torch.save({"online": self.online.state_dict(), "target": self.target.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "steps": self.steps, "train_steps": self.train_steps}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ck["online"])
        self.target.load_state_dict(ck["target"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.steps, self.train_steps = ck["steps"], ck["train_steps"]
