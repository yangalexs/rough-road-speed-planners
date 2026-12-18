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
class TD3Config:
    seed: int = 22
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
    hidden_dim: int = 256
    num_hidden_layers: int = 2
    exploration_noise_std: float = 0.5
    target_policy_noise_std: float = 0.2
    target_noise_clip: float = 0.5
    policy_delay: int = 2
    eval_every_episodes: int = 10
    eval_episodes: int = 1
    save_every_episodes: int = 10
    log_interval_steps: int = 1000
    device: str = 'auto'
    show_plots: bool = True
    save_output_files: bool = False
    save_final_checkpoint: bool = False
    show_training_overview_after_training: bool = False
    online_timing_episodes: int = 0
    online_timing_warmup_steps: int = 50
    online_timing_max_steps: Optional[int] = None
    online_timing_control_period_s: Optional[float] = None
    evaluation_metrics_after_training: bool = False
    evaluation_metrics_eval_episodes: int = 5
    evaluation_metrics_include_constant_speed: bool = True
    evaluation_metrics_include_speed_tracking_p: bool = False
    evaluation_metrics_seed_offset: int = 30000
    evaluation_metrics_gamma_low_percentile: float = 25.0
    evaluation_metrics_gamma_high_percentile: float = 75.0
    evaluation_metrics_speed_tolerance_kmh: float = 0.5
    evaluation_metrics_seat_abs_limit: float = 2.5
    evaluation_metrics_jerk_abs_limit: float = 60.0
    evaluation_metrics_action_saturation_eps: float = 0.001
    constant_speed_baseline_kp: float = 0.0
    speed_tracking_baseline_kp: float = 0.8
    road_case_plots_after_training: bool = True
    road_case_plot_max_roads: int = 3
    road_case_plot_include_constant_speed: bool = False
    road_case_plot_seed_offset: int = 40000
    road_case_plot_show: bool = True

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

class DeterministicActor(nn.Module):
    """Deterministic actor used by TD3.

    The network outputs a tanh-normalized action and maps it to the physical
    acceleration range [a_min, a_max].
    """

    def __init__(self, obs_dim: int, act_dim: int, action_low: np.ndarray, action_high: np.ndarray, hidden_dim: int, num_hidden_layers: int):
        super().__init__()
        self.net = build_mlp(obs_dim, act_dim, hidden_dim, num_hidden_layers)
        action_low_t = torch.as_tensor(action_low, dtype=torch.float32)
        action_high_t = torch.as_tensor(action_high, dtype=torch.float32)
        self.register_buffer('action_low', action_low_t)
        self.register_buffer('action_high', action_high_t)
        self.register_buffer('action_scale', 0.5 * (action_high_t - action_low_t))
        self.register_buffer('action_bias', 0.5 * (action_high_t + action_low_t))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        y = torch.tanh(self.net(obs))
        return self.action_scale * y + self.action_bias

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

class TD3Agent:

    def __init__(self, obs_dim: int, act_dim: int, action_low: np.ndarray, action_high: np.ndarray, cfg: TD3Config):
        if cfg.device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(cfg.device)
        self.gamma = float(cfg.gamma)
        self.tau = float(cfg.tau)
        self.policy_delay = int(max(1, cfg.policy_delay))
        self.exploration_noise_std = float(cfg.exploration_noise_std)
        self.target_policy_noise_std = float(cfg.target_policy_noise_std)
        self.target_noise_clip = float(cfg.target_noise_clip)
        self.total_it = 0
        self.action_low_np = np.asarray(action_low, dtype=np.float32).reshape(1, -1)
        self.action_high_np = np.asarray(action_high, dtype=np.float32).reshape(1, -1)
        self.actor = DeterministicActor(obs_dim=obs_dim, act_dim=act_dim, action_low=action_low, action_high=action_high, hidden_dim=cfg.hidden_dim, num_hidden_layers=cfg.num_hidden_layers).to(self.device)
        self.actor_target = DeterministicActor(obs_dim=obs_dim, act_dim=act_dim, action_low=action_low, action_high=action_high, hidden_dim=cfg.hidden_dim, num_hidden_layers=cfg.num_hidden_layers).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic = DoubleQ(obs_dim, act_dim, cfg.hidden_dim, cfg.num_hidden_layers).to(self.device)
        self.critic_target = DoubleQ(obs_dim, act_dim, cfg.hidden_dim, cfg.num_hidden_layers).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

    def act(self, obs: np.ndarray, deterministic: bool=False) -> np.ndarray:
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action = self.actor(obs_t).cpu().numpy().reshape(1, -1)
        if not deterministic and self.exploration_noise_std > 0.0:
            action = action + np.random.normal(0.0, self.exploration_noise_std, size=action.shape).astype(np.float32)
        action = np.clip(action, self.action_low_np, self.action_high_np)
        return action.reshape(-1).astype(np.float32)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.total_it += 1
        obs = batch['obs']
        act = batch['act']
        rew = batch['rew']
        next_obs = batch['next_obs']
        done = batch['done']
        with torch.no_grad():
            next_action = self.actor_target(next_obs)
            if self.target_policy_noise_std > 0.0:
                noise = torch.randn_like(next_action) * self.target_policy_noise_std
                noise = torch.clamp(noise, -self.target_noise_clip, self.target_noise_clip)
                next_action = next_action + noise
            next_action = torch.max(torch.min(next_action, self.actor.action_high), self.actor.action_low)
            (q1_target, q2_target) = self.critic_target(next_obs, next_action)
            target_q = rew + self.gamma * (1.0 - done) * torch.min(q1_target, q2_target)
        (q1, q2) = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optim.step()
        actor_loss_value = float('nan')
        if self.total_it % self.policy_delay == 0:
            pi = self.actor(obs)
            actor_loss = -self.critic.q1(obs, pi).mean()
            self.actor_optim.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optim.step()
            actor_loss_value = float(actor_loss.item())
            with torch.no_grad():
                for (p, pt) in zip(self.actor.parameters(), self.actor_target.parameters()):
                    pt.data.mul_(1.0 - self.tau)
                    pt.data.add_(self.tau * p.data)
                for (p, pt) in zip(self.critic.parameters(), self.critic_target.parameters()):
                    pt.data.mul_(1.0 - self.tau)
                    pt.data.add_(self.tau * p.data)
        return {'critic_loss': float(critic_loss.item()), 'actor_loss': actor_loss_value, 'q1_mean': float(q1.mean().item()), 'q2_mean': float(q2.mean().item())}

    def save(self, path: str) -> None:
        payload = {'actor': self.actor.state_dict(), 'actor_target': self.actor_target.state_dict(), 'critic': self.critic.state_dict(), 'critic_target': self.critic_target.state_dict(), 'actor_optim': self.actor_optim.state_dict(), 'critic_optim': self.critic_optim.state_dict(), 'total_it': int(self.total_it)}
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(payload['actor'])
        self.actor_target.load_state_dict(payload.get('actor_target', payload['actor']))
        self.critic.load_state_dict(payload['critic'])
        self.critic_target.load_state_dict(payload['critic_target'])
        if 'actor_optim' in payload:
            self.actor_optim.load_state_dict(payload['actor_optim'])
        if 'critic_optim' in payload:
            self.critic_optim.load_state_dict(payload['critic_optim'])
        self.total_it = int(payload.get('total_it', self.total_it))
