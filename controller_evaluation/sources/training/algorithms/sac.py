# Extracted from the archived user algorithm; environment and main intentionally omitted.
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SACConfig:
    seed: int = 42
    max_episodes: int = 300
    max_steps_per_episode: int = 10000
    start_steps: int = 4000
    update_after: int = 2000
    update_every: int = 1
    batch_size: int = 256
    replay_size: int = 300000
    gamma: float = 0.995
    tau: float = 0.005
    actor_lr: float = 0.0003
    critic_lr: float = 0.0003
    alpha_lr: float = 0.0003
    hidden_dim: int = 256
    num_hidden_layers: int = 2
    target_entropy: Optional[float] = None
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    eval_every_episodes: int = 10
    eval_episodes: int = 1
    save_every_episodes: int = 10
    log_interval_steps: int = 1000
    device: str = 'auto'
    show_plots: bool = True

class ReplayBuffer:

    def __init__(self, obs_dim: int, act_dim: int, size: int, seed: int=0):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros((size, 1), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)
        self.size = int(size)
        self.ptr = 0
        self.full = False
        self.rng = np.random.default_rng(seed)

    def add(self, obs: np.ndarray, act: np.ndarray, rew: float, next_obs: np.ndarray, done: float) -> None:
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True

    def __len__(self) -> int:
        return self.size if self.full else self.ptr

    def sample(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        max_n = len(self)
        if max_n <= 0:
            raise RuntimeError('Replay buffer is empty')
        idx = self.rng.integers(0, max_n, size=batch_size)
        return {'obs': torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device), 'act': torch.as_tensor(self.act[idx], dtype=torch.float32, device=device), 'rew': torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device), 'next_obs': torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device), 'done': torch.as_tensor(self.done[idx], dtype=torch.float32, device=device)}

def build_mlp(in_dim: int, out_dim: int, hidden_dim: int, num_hidden_layers: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    last = int(in_dim)
    for _ in range(int(num_hidden_layers)):
        layers += [nn.Linear(last, hidden_dim), nn.ReLU()]
        last = hidden_dim
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)

class SquashedGaussianActor(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, action_low: np.ndarray, action_high: np.ndarray, hidden_dim: int, num_hidden_layers: int, log_std_min: float, log_std_max: float):
        super().__init__()
        self.net = build_mlp(obs_dim, 2 * act_dim, hidden_dim, num_hidden_layers)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        action_low_t = torch.as_tensor(action_low, dtype=torch.float32)
        action_high_t = torch.as_tensor(action_high, dtype=torch.float32)
        self.register_buffer('action_scale', 0.5 * (action_high_t - action_low_t))
        self.register_buffer('action_bias', 0.5 * (action_high_t + action_low_t))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.net(obs)
        (mean, log_std) = torch.chunk(out, 2, dim=-1)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return (mean, log_std)

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (mean, log_std) = self(obs)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = self.action_scale * y_t + self.action_bias
        log_prob = normal.log_prob(x_t) - torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-06)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mean_action = self.action_scale * torch.tanh(mean) + self.action_bias
        return (action, log_prob, mean_action)

class QNetwork(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, num_hidden_layers: int):
        super().__init__()
        self.q = build_mlp(obs_dim + act_dim, 1, hidden_dim, num_hidden_layers)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q(torch.cat([obs, act], dim=-1))

class DoubleQ(nn.Module):

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, num_hidden_layers: int):
        super().__init__()
        self.q1 = QNetwork(obs_dim, act_dim, hidden_dim, num_hidden_layers)
        self.q2 = QNetwork(obs_dim, act_dim, hidden_dim, num_hidden_layers)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.q1(obs, act), self.q2(obs, act))

class SACAgent:

    def __init__(self, obs_dim: int, act_dim: int, action_low: np.ndarray, action_high: np.ndarray, cfg: SACConfig):
        if cfg.device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(cfg.device)
        self.gamma = float(cfg.gamma)
        self.tau = float(cfg.tau)
        self.alpha_lr = float(cfg.alpha_lr)
        self.actor = SquashedGaussianActor(obs_dim=obs_dim, act_dim=act_dim, action_low=action_low, action_high=action_high, hidden_dim=cfg.hidden_dim, num_hidden_layers=cfg.num_hidden_layers, log_std_min=cfg.log_std_min, log_std_max=cfg.log_std_max).to(self.device)
        self.critic = DoubleQ(obs_dim, act_dim, cfg.hidden_dim, cfg.num_hidden_layers).to(self.device)
        self.critic_target = DoubleQ(obs_dim, act_dim, cfg.hidden_dim, cfg.num_hidden_layers).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        target_entropy = -float(act_dim) if cfg.target_entropy is None else float(cfg.target_entropy)
        self.target_entropy = target_entropy
        self.log_alpha = torch.tensor(math.log(0.1), device=self.device, requires_grad=True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def act(self, obs: np.ndarray, deterministic: bool=False) -> np.ndarray:
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            if deterministic:
                (_, _, action) = self.actor.sample(obs_t)
            else:
                (action, _, _) = self.actor.sample(obs_t)
        return action.cpu().numpy().reshape(-1)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        obs = batch['obs']
        act = batch['act']
        rew = batch['rew']
        next_obs = batch['next_obs']
        done = batch['done']
        with torch.no_grad():
            (next_action, next_logp, _) = self.actor.sample(next_obs)
            (q1_targ, q2_targ) = self.critic_target(next_obs, next_action)
            min_q_targ = torch.min(q1_targ, q2_targ) - self.alpha.detach() * next_logp
            target_q = rew + self.gamma * (1.0 - done) * min_q_targ
        (q1, q2) = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optim.step()
        (pi, logp_pi, _) = self.actor.sample(obs)
        (q1_pi, q2_pi) = self.critic(obs, pi)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha.detach() * logp_pi - min_q_pi).mean()
        self.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optim.step()
        alpha_loss = -(self.log_alpha * (logp_pi + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optim.step()
        with torch.no_grad():
            for (p, pt) in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.tau)
                pt.data.add_(self.tau * p.data)
        return {'critic_loss': float(critic_loss.item()), 'actor_loss': float(actor_loss.item()), 'alpha_loss': float(alpha_loss.item()), 'alpha': float(self.alpha.item()), 'q1_mean': float(q1.mean().item()), 'q2_mean': float(q2.mean().item())}

    def save(self, path: str) -> None:
        payload = {'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(), 'critic_target': self.critic_target.state_dict(), 'actor_optim': self.actor_optim.state_dict(), 'critic_optim': self.critic_optim.state_dict(), 'log_alpha': self.log_alpha.detach().cpu(), 'alpha_optim': self.alpha_optim.state_dict()}
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(payload['actor'])
        self.critic.load_state_dict(payload['critic'])
        self.critic_target.load_state_dict(payload['critic_target'])
        if 'actor_optim' in payload:
            self.actor_optim.load_state_dict(payload['actor_optim'])
        if 'critic_optim' in payload:
            self.critic_optim.load_state_dict(payload['critic_optim'])
        self.log_alpha = payload['log_alpha'].to(self.device).requires_grad_(True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=self.alpha_lr)
        if 'alpha_optim' in payload:
            self.alpha_optim.load_state_dict(payload['alpha_optim'])
