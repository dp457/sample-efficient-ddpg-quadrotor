# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 14:32:31 2026

@author: Deepak.Panda
"""

"""
Sample-efficient GPU-vectorized DDPG training for EKF-guided quadrotor navigation.

DDPG is kept, but the training pipeline is modified for faster convergence:
1. Demonstration warm-start using a classical goal-seeking + obstacle-avoidance velocity policy.
2. Actor behaviour-cloning pretraining before RL updates.
3. Prioritized replay buffer with importance sampling.
4. N-step Bellman targets for faster reward propagation.
5. Ornstein-Uhlenbeck exploration noise for smoother velocity commands.
6. Curriculum over obstacle difficulty, obstacle speed, and goal threshold.
7. Adaptive exploration decay once recent success improves.
8. Same EKF-guided 12D observation and quadrotor/PID dynamics as the original code.
"""

import os
import math
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Device and reproducibility
# ============================================================

SEED = 5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


# ============================================================
# Hyperparameters
# ============================================================

NUM_ENVS = 256
MAX_EPISODES = 4000
MAX_STEPS_PER_EPISODE = 500

OBS_DIM = 12
ACT_DIM = 3

REPLAY_SIZE = 1_000_000
BATCH_SIZE = 1024
START_TRAINING_AFTER = 10_000
UPDATES_PER_RL_STEP = 4
UPDATE_EVERY = 1

GAMMA = 0.99
N_STEP = 3

POLYAK = 0.995
PI_LR = 7e-4
Q_LR = 1e-3

# Smooth exploration for velocity-reference control.
OU_THETA = 0.15
OU_DT = 1.0
INITIAL_EXPL_NOISE = 0.18
MIN_EXPL_NOISE = 0.015
NOISE_DECAY = 0.99990
SUCCESS_NOISE_DECAY = 0.985

# A small amount of random data is still useful, but the actor is no longer cold-started.
EARLY_RANDOM_STEPS = 10_000
EARLY_RANDOM_ACTION_SCALE = 0.20

# Demonstration warm-start.
DEMO_STEPS = 40_000
BC_PRETRAIN_UPDATES = 2_000
BC_BATCH_SIZE = 1024
BC_LR = 5e-4

# Prioritized replay.
PER_ALPHA = 0.60
PER_BETA_START = 0.40
PER_BETA_FRAMES = 600_000
PER_EPS = 1e-4

V_REF_MAX = 2.5
Z_VEL_LIMIT = 1.0

GOAL_THRESHOLD = 1.5
COLLISION_MARGIN = 0.50
SAFETY_MARGIN = 1.0

PRINT_EVERY_EP = 50
EVAL_EVERY_EP = 500

SAVE_DIR = "gpu_ddpg_quad_logs_sample_efficient"
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# Time scales
# ============================================================

@dataclass
class TimeScale:
    dt_rl: float = 0.10
    dt_gps: float = 0.05
    dt_vel: float = 0.02
    dt_att: float = 0.005

    def __post_init__(self):
        self.vel_steps_per_rl = int(round(self.dt_rl / self.dt_vel))
        self.att_steps_per_vel = int(round(self.dt_vel / self.dt_att))
        self.gps_steps = int(round(self.dt_gps / self.dt_att))


TS = TimeScale()


# ============================================================
# Quadrotor parameters
# ============================================================

@dataclass
class QuadParams:
    m: float = 5.0
    max_tilt_deg: float = 25.0
    acc_noise_std: float = 0.08
    gps_noise_std: float = 0.08

    def __post_init__(self):
        self.I_diag = torch.tensor(
            [0.02, 0.02, 0.04],
            device=DEVICE,
            dtype=DTYPE,
        )
        self.I_inv_diag = 1.0 / self.I_diag

        self.max_tilt = math.radians(self.max_tilt_deg)
        self.max_thrust = 2.5 * self.m * 9.81
        self.min_thrust = 0.1 * self.m * 9.81

        self.max_tau = torch.tensor(
            [2.0, 2.0, 1.0],
            device=DEVICE,
            dtype=DTYPE,
        )


QP = QuadParams()


# ============================================================
# DDPG networks
# ============================================================

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden[0]),
            nn.LayerNorm(hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.LayerNorm(hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], act_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden[0]),
            nn.LayerNorm(hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.LayerNorm(hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


@torch.no_grad()
def classical_guidance_policy(obs):
    """
    Demonstration policy used only to warm-start DDPG.

    obs = [obstacle_relative_vector(3),
           goal_relative_vector(3),
           obstacle_velocity(3),
           EKF_velocity_estimate(3)]

    It returns a normalized action in [-1, 1]^3. The environment multiplies this
    by V_REF_MAX to obtain a velocity reference for the PID controller.
    """
    obs_rel = obs[:, 0:3]
    goal_rel = obs[:, 3:6]
    obs_vel = obs[:, 6:9]
    vel_est = obs[:, 9:12]

    goal_dist = torch.linalg.norm(goal_rel, dim=1, keepdim=True).clamp_min(1e-6)
    goal_dir = goal_rel / goal_dist

    obs_dist = torch.linalg.norm(obs_rel, dim=1, keepdim=True).clamp_min(1e-6)
    away_dir = -obs_rel / obs_dist

    # Repulsion only matters close to the obstacle.
    avoid_radius = 4.0
    repulse_gain = torch.clamp((avoid_radius - obs_dist) / avoid_radius, 0.0, 1.0)

    # Relative-velocity term: move away more if obstacle appears to approach.
    closing_speed = torch.sum((-obs_rel / obs_dist) * obs_vel, dim=1, keepdim=True)
    closing_gain = torch.clamp(closing_speed / 3.0, 0.0, 1.0)

    desired_v = (
        1.7 * goal_dir
        + 1.8 * repulse_gain * away_dir
        + 0.8 * closing_gain * away_dir
        - 0.25 * vel_est / V_REF_MAX
    )

    desired_v[:, 2] = torch.clamp(desired_v[:, 2], -Z_VEL_LIMIT / V_REF_MAX, Z_VEL_LIMIT / V_REF_MAX)

    return torch.clamp(desired_v, -1.0, 1.0)


class OUNoise:
    """
    Ornstein-Uhlenbeck exploration noise.
    This is smoother than independent Gaussian noise and is better matched to
    velocity-reference control of a quadrotor.
    """
    def __init__(self, num_envs, act_dim, theta=OU_THETA, dt=OU_DT):
        self.num_envs = num_envs
        self.act_dim = act_dim
        self.theta = theta
        self.dt = dt
        self.x = torch.zeros((num_envs, act_dim), device=DEVICE, dtype=DTYPE)

    @torch.no_grad()
    def reset(self, mask=None):
        if mask is None:
            self.x.zero_()
        else:
            self.x[mask] = 0.0

    @torch.no_grad()
    def sample(self, sigma):
        dx = self.theta * (-self.x) * self.dt
        dx += sigma * math.sqrt(self.dt) * torch.randn_like(self.x)
        self.x += dx
        return self.x


class PrioritizedGPUReplayBuffer:
    """
    GPU replay buffer with proportional prioritized sampling.

    Each transition stores a potentially multi-step reward R_t^(n), a next state
    s_{t+n}, a done flag, and a discount gamma^n. For one-step demonstration
    data, gamma_n is simply GAMMA.
    """
    def __init__(self, size):
        self.size_max = int(size)
        self.ptr = 0
        self.size = 0

        self.obs = torch.empty((self.size_max, OBS_DIM), device=DEVICE, dtype=DTYPE)
        self.obs2 = torch.empty((self.size_max, OBS_DIM), device=DEVICE, dtype=DTYPE)
        self.act = torch.empty((self.size_max, ACT_DIM), device=DEVICE, dtype=DTYPE)
        self.rew = torch.empty((self.size_max,), device=DEVICE, dtype=DTYPE)
        self.done = torch.empty((self.size_max,), device=DEVICE, dtype=DTYPE)
        self.gamma_n = torch.empty((self.size_max,), device=DEVICE, dtype=DTYPE)
        self.priority = torch.ones((self.size_max,), device=DEVICE, dtype=DTYPE)

    @torch.no_grad()
    def store_batch(self, obs, act, rew, obs2, done, gamma_n=None, priority=None):
        n = obs.shape[0]
        idx = (torch.arange(n, device=DEVICE) + self.ptr) % self.size_max

        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew
        self.obs2[idx] = obs2
        self.done[idx] = done.float()

        if gamma_n is None:
            self.gamma_n[idx] = GAMMA
        else:
            self.gamma_n[idx] = gamma_n

        if priority is None:
            max_prio = self.priority[:max(self.size, 1)].max()
            self.priority[idx] = max_prio
        else:
            self.priority[idx] = priority.clamp_min(PER_EPS)

        self.ptr = (self.ptr + n) % self.size_max
        self.size = min(self.size + n, self.size_max)

    def sample(self, batch_size, beta):
        prios = self.priority[:self.size].clamp_min(PER_EPS)
        probs = prios.pow(PER_ALPHA)
        probs = probs / probs.sum()

        idx = torch.multinomial(probs, batch_size, replacement=True)

        weights = (self.size * probs[idx]).pow(-beta)
        weights = weights / weights.max().clamp_min(1e-6)

        return (
            self.obs[idx],
            self.act[idx],
            self.rew[idx],
            self.obs2[idx],
            self.done[idx],
            self.gamma_n[idx],
            idx,
            weights,
        )

    @torch.no_grad()
    def update_priorities(self, idx, td_error):
        self.priority[idx] = td_error.detach().abs().clamp_min(PER_EPS) + PER_EPS


class NStepCollector:
    """
    Per-environment n-step transition accumulator.
    It converts 1-step vectorized environment transitions into n-step replay items.
    """
    def __init__(self, num_envs, n_step=N_STEP, gamma=GAMMA):
        from collections import deque
        self.num_envs = num_envs
        self.n_step = n_step
        self.gamma = gamma
        self.buffers = [deque(maxlen=n_step) for _ in range(num_envs)]

    @torch.no_grad()
    def _build_transition(self, buf):
        R = torch.zeros((), device=DEVICE, dtype=DTYPE)
        gamma_power = 1.0

        obs0, act0, _, _, _ = buf[0]
        obsn = buf[-1][3]
        donen = buf[-1][4]

        for _, _, r, _, d in buf:
            R = R + gamma_power * r
            gamma_power *= self.gamma
            if bool(d.item()):
                break

        gamma_n = torch.tensor(gamma_power, device=DEVICE, dtype=DTYPE)
        return obs0, act0, R, obsn, donen, gamma_n

    @torch.no_grad()
    def add_batch(self, obs, act, rew, obs2, done):
        out = []

        for i in range(self.num_envs):
            item = (
                obs[i].detach().clone(),
                act[i].detach().clone(),
                rew[i].detach().clone(),
                obs2[i].detach().clone(),
                done[i].detach().clone(),
            )

            buf = self.buffers[i]
            buf.append(item)

            if len(buf) == self.n_step:
                out.append(self._build_transition(buf))

            if bool(done[i].item()):
                # Flush remaining prefixes so terminal rewards are not lost.
                while len(buf) > 0:
                    out.append(self._build_transition(buf))
                    buf.popleft()

        if len(out) == 0:
            return None

        obs_b = torch.stack([x[0] for x in out], dim=0)
        act_b = torch.stack([x[1] for x in out], dim=0)
        rew_b = torch.stack([x[2] for x in out], dim=0)
        obs2_b = torch.stack([x[3] for x in out], dim=0)
        done_b = torch.stack([x[4] for x in out], dim=0)
        gamma_b = torch.stack([x[5] for x in out], dim=0)

        return obs_b, act_b, rew_b, obs2_b, done_b, gamma_b


class DDPGAgent:
    def __init__(self):
        self.actor = Actor(OBS_DIM, ACT_DIM).to(DEVICE)
        self.critic = Critic(OBS_DIM, ACT_DIM).to(DEVICE)

        self.actor_targ = Actor(OBS_DIM, ACT_DIM).to(DEVICE)
        self.critic_targ = Critic(OBS_DIM, ACT_DIM).to(DEVICE)

        self.actor_targ.load_state_dict(self.actor.state_dict())
        self.critic_targ.load_state_dict(self.critic.state_dict())

        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=PI_LR)
        self.q_opt = torch.optim.Adam(self.critic.parameters(), lr=Q_LR)
        self.bc_opt = torch.optim.Adam(self.actor.parameters(), lr=BC_LR)

    @torch.no_grad()
    def act(self, obs, noise=None):
        action = self.actor(obs)

        if noise is not None:
            action = action + noise

        return torch.clamp(action, -1.0, 1.0)

    def behavior_clone_update(self, obs):
        target_action = classical_guidance_policy(obs)
        pred_action = self.actor(obs)
        loss_bc = F.mse_loss(pred_action, target_action)

        self.bc_opt.zero_grad(set_to_none=True)
        loss_bc.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.bc_opt.step()

        self.actor_targ.load_state_dict(self.actor.state_dict())

        return float(loss_bc.item())

    def update(self, replay, beta):
        obs, act, rew, obs2, done, gamma_n, idx, weights = replay.sample(BATCH_SIZE, beta)

        with torch.no_grad():
            act2 = self.actor_targ(obs2)
            q_targ = self.critic_targ(obs2, act2)
            backup = rew + gamma_n * (1.0 - done) * q_targ

        q = self.critic(obs, act)
        td_error = backup - q
        loss_q = (weights * td_error.pow(2)).mean()

        self.q_opt.zero_grad(set_to_none=True)
        loss_q.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.q_opt.step()

        replay.update_priorities(idx, td_error)

        for p in self.critic.parameters():
            p.requires_grad = False

        loss_pi = -self.critic(obs, self.actor(obs)).mean()

        self.pi_opt.zero_grad(set_to_none=True)
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.pi_opt.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        with torch.no_grad():
            for p, p_targ in zip(self.actor.parameters(), self.actor_targ.parameters()):
                p_targ.data.mul_(POLYAK)
                p_targ.data.add_((1.0 - POLYAK) * p.data)

            for p, p_targ in zip(self.critic.parameters(), self.critic_targ.parameters()):
                p_targ.data.mul_(POLYAK)
                p_targ.data.add_((1.0 - POLYAK) * p.data)

        return float(loss_q.item()), float(loss_pi.item()), float(td_error.detach().abs().mean().item())


# ============================================================
# Batched obstacle model
# ============================================================

class BatchedObstacleField:
    def __init__(self, num_envs):
        self.N = num_envs
        self.mode = torch.zeros(
            num_envs,
            device=DEVICE,
            dtype=torch.long,
        )
        self.t = torch.zeros(
            num_envs,
            device=DEVICE,
            dtype=DTYPE,
        )

        self.mode_upper = 8
        self.speed_scale = 1.0

    @torch.no_grad()
    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones(
                self.N,
                device=DEVICE,
                dtype=torch.bool,
            )

        n = int(mask.sum().item())

        if n == 0:
            return

        self.mode[mask] = torch.randint(
            0,
            self.mode_upper,
            (n,),
            device=DEVICE,
        )
        self.t[mask] = 0.0

    def _eval_at(self, t):
        c = torch.zeros(
            (self.N, 3),
            device=DEVICE,
            dtype=DTYPE,
        )
        v = torch.zeros(
            (self.N, 3),
            device=DEVICE,
            dtype=DTYPE,
        )

        m = self.mode

        mask = m == 0
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 5.0 + 2.0 * torch.cos(tt)
            c[mask, 1] = 5.0 + 2.0 * torch.sin(tt)
            c[mask, 2] = 5.0
            v[mask, 0] = -2.0 * torch.sin(tt)
            v[mask, 1] = 2.0 * torch.cos(tt)

        mask = m == 1
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 9.0 - 0.5 * tt
            c[mask, 1] = 9.0 - 0.5 * tt
            c[mask, 2] = 5.5 + torch.sin(2.0 * tt)
            v[mask, 0] = -0.5
            v[mask, 1] = -0.5
            v[mask, 2] = 2.0 * torch.cos(2.0 * tt)

        mask = m == 2
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 5.0
            c[mask, 1] = 10.0 - tt
            c[mask, 2] = 5.5 + torch.sin(2.0 * tt)
            v[mask, 1] = -1.0
            v[mask, 2] = 2.0 * torch.cos(2.0 * tt)

        mask = m == 3
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 6.0 + 3.0 * torch.cos(0.5 * tt)
            c[mask, 1] = 6.0 + 3.0 * torch.sin(0.5 * tt)
            c[mask, 2] = 5.0 + torch.sin(2.0 * tt)
            v[mask, 0] = -1.5 * torch.sin(0.5 * tt)
            v[mask, 1] = 1.5 * torch.cos(0.5 * tt)
            v[mask, 2] = 2.0 * torch.cos(2.0 * tt)

        mask = m == 4
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 5.0 + 3.0 * torch.sin(0.5 * tt)
            c[mask, 1] = 8.0 + 3.0 * torch.cos(0.5 * tt)
            c[mask, 2] = 5.0 + torch.sin(0.5 * tt)
            v[mask, 0] = 1.5 * torch.cos(0.5 * tt)
            v[mask, 1] = -1.5 * torch.sin(0.5 * tt)
            v[mask, 2] = 0.5 * torch.cos(0.5 * tt)

        mask = m == 5
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 5.0 + 3.0 * torch.sin(0.5 * tt)
            c[mask, 1] = 6.0 + torch.cos(0.5 * tt)
            c[mask, 2] = 5.0 + torch.sin(0.5 * tt)
            v[mask, 0] = 1.5 * torch.cos(0.5 * tt)
            v[mask, 1] = -0.5 * torch.sin(0.5 * tt)
            v[mask, 2] = 0.5 * torch.cos(0.5 * tt)

        mask = m == 6
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 10.0 - tt
            c[mask, 1] = 10.0 - tt
            c[mask, 2] = 5.0
            v[mask, 0] = -1.0
            v[mask, 1] = -1.0

        mask = m == 7
        if mask.any():
            tt = t[mask]
            c[mask, 0] = 3.0 + 5.0 * torch.sin(math.pi / 2.0 + 0.3 * tt)
            c[mask, 1] = 10.0 + 5.0 * torch.cos(math.pi / 2.0 + 0.3 * tt)
            c[mask, 2] = 5.0
            v[mask, 0] = 1.5 * torch.cos(math.pi / 2.0 + 0.3 * tt)
            v[mask, 1] = -1.5 * torch.sin(math.pi / 2.0 + 0.3 * tt)

        return c, v * self.speed_scale

    @torch.no_grad()
    def set_curriculum(self, level):
        """
        level 0: easiest, fewer and slower obstacle modes.
        level 1: moderate.
        level 2: harder.
        level 3: full original obstacle diversity and speed.
        """
        if level <= 0:
            self.mode_upper = 3
            self.speed_scale = 0.55
        elif level == 1:
            self.mode_upper = 5
            self.speed_scale = 0.70
        elif level == 2:
            self.mode_upper = 7
            self.speed_scale = 0.85
        else:
            self.mode_upper = 8
            self.speed_scale = 1.00

    @torch.no_grad()
    def current(self):
        return self._eval_at(self.t)

    @torch.no_grad()
    def step(self, dt):
        self.t += dt * self.speed_scale
        return self.current()


# ============================================================
# Batched quadrotor environment
# ============================================================

class BatchedQuadrotorEnv:
    def __init__(self, num_envs):
        self.N = num_envs

        self.start = torch.tensor(
            [0.0, 2.0, 5.0],
            device=DEVICE,
            dtype=DTYPE,
        )
        self.goal = torch.tensor(
            [10.0, 10.0, 5.5],
            device=DEVICE,
            dtype=DTYPE,
        )

        self.obsR = 1.5
        self.threshold = GOAL_THRESHOLD

        self.obstacles = BatchedObstacleField(num_envs)

        self.eye6 = torch.eye(
            6,
            device=DEVICE,
            dtype=DTYPE,
        ).unsqueeze(0).repeat(num_envs, 1, 1)

        self.H = torch.zeros(
            (num_envs, 3, 6),
            device=DEVICE,
            dtype=DTYPE,
        )
        self.H[:, 0, 0] = 1.0
        self.H[:, 1, 1] = 1.0
        self.H[:, 2, 2] = 1.0

        self.Rgps = (
            QP.gps_noise_std ** 2
        ) * torch.eye(
            3,
            device=DEVICE,
            dtype=DTYPE,
        ).unsqueeze(0).repeat(num_envs, 1, 1)

        self.eye3_base = torch.eye(
            3,
            device=DEVICE,
            dtype=DTYPE,
        )
        self.zero_B = torch.zeros(
            (num_envs, 6, 3),
            device=DEVICE,
            dtype=DTYPE,
        )
        self.zero_Q = torch.zeros(
            (num_envs, 6, 6),
            device=DEVICE,
            dtype=DTYPE,
        )

        self.Kp_v = torch.tensor(
            [1.5, 1.5, 2.0],
            device=DEVICE,
            dtype=DTYPE,
        )
        self.Ki_v = torch.tensor(
            [0.05, 0.05, 0.05],
            device=DEVICE,
            dtype=DTYPE,
        )
        self.Kd_v = torch.tensor(
            [0.10, 0.10, 0.10],
            device=DEVICE,
            dtype=DTYPE,
        )

        self.Kp_att = torch.tensor(
            [6.0, 6.0, 2.5],
            device=DEVICE,
            dtype=DTYPE,
        )
        self.Kd_att = torch.tensor(
            [0.8, 0.8, 0.4],
            device=DEVICE,
            dtype=DTYPE,
        )

        self.init_noise = torch.tensor(
            [0.1, -0.1, 0.05],
            device=DEVICE,
            dtype=DTYPE,
        )

        self.dist_start_goal = torch.linalg.norm(self.start - self.goal)

        self.reset_all()

    @torch.no_grad()
    def reset_all(self):
        self.state = torch.zeros(
            (self.N, 12),
            device=DEVICE,
            dtype=DTYPE,
        )
        self.state[:, 0:3] = self.start

        self.xhat = torch.zeros(
            (self.N, 6),
            device=DEVICE,
            dtype=DTYPE,
        )
        self.xhat[:, 0:3] = self.start + self.init_noise

        self.P = 0.5 * self.eye6.clone()

        self.vel_integral = torch.zeros(
            (self.N, 3),
            device=DEVICE,
            dtype=DTYPE,
        )
        self.prev_vel_error = torch.zeros(
            (self.N, 3),
            device=DEVICE,
            dtype=DTYPE,
        )

        self.gps_counter = torch.zeros(
            (self.N,),
            device=DEVICE,
            dtype=torch.long,
        )
        self.episode_step = torch.zeros(
            (self.N,),
            device=DEVICE,
            dtype=torch.long,
        )
        self.episode_return = torch.zeros(
            (self.N,),
            device=DEVICE,
            dtype=DTYPE,
        )

        self.completed_returns = []
        self.completed_success = []
        self.completed_collision = []

        self.obstacles.reset()
        self.obs_center, self.v_obs = self.obstacles.current()

        return self.get_obs()

    @torch.no_grad()
    def reset_mask(self, done_mask):
        n = int(done_mask.sum().item())

        if n == 0:
            return

        self.state[done_mask] = 0.0
        self.state[done_mask, 0:3] = self.start

        self.xhat[done_mask] = 0.0
        self.xhat[done_mask, 0:3] = self.start + self.init_noise

        self.P[done_mask] = 0.5 * self.eye6[done_mask]

        self.vel_integral[done_mask] = 0.0
        self.prev_vel_error[done_mask] = 0.0
        self.gps_counter[done_mask] = 0
        self.episode_step[done_mask] = 0
        self.episode_return[done_mask] = 0.0

        self.obstacles.reset(done_mask)
        self.obs_center, self.v_obs = self.obstacles.current()

    @torch.no_grad()
    def set_curriculum(self, level):
        """
        Curriculum changes only task difficulty, not the DDPG structure.
        It starts with easier obstacle motion and a looser goal threshold,
        then returns to the original task by level 3.
        """
        self.obstacles.set_curriculum(level)

        if level <= 0:
            self.threshold = 2.5
            self.obsR = 1.2
        elif level == 1:
            self.threshold = 2.0
            self.obsR = 1.3
        elif level == 2:
            self.threshold = 1.7
            self.obsR = 1.4
        else:
            self.threshold = GOAL_THRESHOLD
            self.obsR = 1.5

    def get_obs(self):
        pos = self.xhat[:, 0:3]
        vel = self.xhat[:, 3:6]

        d = torch.linalg.norm(
            self.obs_center - pos,
            dim=1,
            keepdim=True,
        ).clamp_min(1e-6)

        s1 = (self.obs_center - pos) * ((d - self.obsR) / d)
        s2 = self.goal.unsqueeze(0) - pos
        s3 = self.v_obs

        return torch.cat([s1, s2, s3, vel], dim=1)

    def velocity_loop(self, v_ref):
        vel_est = self.xhat[:, 3:6]
        err = v_ref - vel_est

        self.vel_integral += err * TS.dt_vel
        self.vel_integral = torch.clamp(self.vel_integral, -2.0, 2.0)

        err_dot = (err - self.prev_vel_error) / TS.dt_vel
        self.prev_vel_error = err

        a_cmd = (
            self.Kp_v * err
            + self.Ki_v * self.vel_integral
            + self.Kd_v * err_dot
        )

        a_cmd[:, 0:2] = torch.clamp(a_cmd[:, 0:2], -3.0, 3.0)
        a_cmd[:, 2] = torch.clamp(a_cmd[:, 2], -2.0, 2.0)

        return a_cmd

    @staticmethod
    def acceleration_to_attitude(a_cmd):
        phi_cmd = -a_cmd[:, 1] / 9.81
        theta_cmd = a_cmd[:, 0] / 9.81

        phi_cmd = torch.clamp(phi_cmd, -QP.max_tilt, QP.max_tilt)
        theta_cmd = torch.clamp(theta_cmd, -QP.max_tilt, QP.max_tilt)

        thrust = QP.m * (9.81 + a_cmd[:, 2])
        thrust = torch.clamp(thrust, QP.min_thrust, QP.max_thrust)

        psi_cmd = torch.zeros_like(phi_cmd)

        return torch.stack(
            [thrust, phi_cmd, theta_cmd, psi_cmd],
            dim=1,
        )

    def attitude_loop(self, attitude_ref):
        thrust = attitude_ref[:, 0]
        att_cmd = attitude_ref[:, 1:4]

        att = self.state[:, 6:9]
        rate = self.state[:, 9:12]

        tau = self.Kp_att * (att_cmd - att) - self.Kd_att * rate
        tau = torch.clamp(tau, -QP.max_tau, QP.max_tau)

        return torch.cat(
            [thrust.unsqueeze(1), tau],
            dim=1,
        )

    def quad_step(self, control):
        dt = TS.dt_att
        x = self.state

        phi = x[:, 6]
        theta = x[:, 7]
        psi = x[:, 8]

        cphi = torch.cos(phi)
        sphi = torch.sin(phi)
        ctheta = torch.cos(theta)
        stheta = torch.sin(theta)
        cpsi = torch.cos(psi)
        spsi = torch.sin(psi)

        T = torch.clamp(control[:, 0], QP.min_thrust, QP.max_thrust)
        tau = torch.clamp(control[:, 1:4], -QP.max_tau, QP.max_tau)

        r13 = cpsi * stheta * cphi + spsi * sphi
        r23 = spsi * stheta * cphi - cpsi * sphi
        r33 = ctheta * cphi

        acc = torch.stack(
            [
                r13 * T / QP.m,
                r23 * T / QP.m,
                r33 * T / QP.m - 9.81,
            ],
            dim=1,
        )

        omega = x[:, 9:12]
        Iomega = omega * QP.I_diag
        cross = torch.cross(omega, Iomega, dim=1)
        omega_dot = (tau - cross) * QP.I_inv_diag

        x[:, 3:6] += acc * dt
        x[:, 0:3] += x[:, 3:6] * dt
        x[:, 9:12] += omega_dot * dt
        x[:, 6:9] += x[:, 9:12] * dt

        return acc

    def ekf_predict(self, acc_meas):
        dt = TS.dt_att

        Fm = self.eye6.clone()
        Fm[:, 0, 3] = dt
        Fm[:, 1, 4] = dt
        Fm[:, 2, 5] = dt

        B = self.zero_B.clone()
        B[:, 0, 0] = 0.5 * dt * dt
        B[:, 1, 1] = 0.5 * dt * dt
        B[:, 2, 2] = 0.5 * dt * dt
        B[:, 3, 0] = dt
        B[:, 4, 1] = dt
        B[:, 5, 2] = dt

        q_acc = QP.acc_noise_std ** 2

        Q = self.zero_Q.clone()
        Q[:, 0:3, 0:3] = (dt ** 3 / 3.0) * q_acc * self.eye3_base
        Q[:, 0:3, 3:6] = (dt ** 2 / 2.0) * q_acc * self.eye3_base
        Q[:, 3:6, 0:3] = (dt ** 2 / 2.0) * q_acc * self.eye3_base
        Q[:, 3:6, 3:6] = dt * q_acc * self.eye3_base

        self.xhat = (
            torch.bmm(Fm, self.xhat.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(B, acc_meas.unsqueeze(-1)).squeeze(-1)
        )

        self.P = torch.bmm(
            torch.bmm(Fm, self.P),
            Fm.transpose(1, 2),
        ) + Q

    def ekf_update(self, z_gps, mask=None):
        if mask is None:
            mask = torch.ones(
                self.N,
                device=DEVICE,
                dtype=torch.bool,
            )

        if not mask.any():
            return

        H = self.H[mask]
        P = self.P[mask]
        xhat = self.xhat[mask]
        Rgps = self.Rgps[mask]

        y = z_gps[mask] - torch.bmm(
            H,
            xhat.unsqueeze(-1),
        ).squeeze(-1)

        S = torch.bmm(
            torch.bmm(H, P),
            H.transpose(1, 2),
        ) + Rgps

        PHt = torch.bmm(P, H.transpose(1, 2))

        Kt = torch.linalg.solve(
            S,
            PHt.transpose(1, 2),
        )
        K = Kt.transpose(1, 2)

        xhat_new = xhat + torch.bmm(
            K,
            y.unsqueeze(-1),
        ).squeeze(-1)

        P_new = torch.bmm(
            self.eye6[mask] - torch.bmm(K, H),
            P,
        )

        self.xhat[mask] = xhat_new
        self.P[mask] = P_new

    @torch.no_grad()
    def reward_done(self, q_est_prev, q_next_est, q_true, v_ref):
        dist_obs_true = torch.linalg.norm(
            q_true - self.obs_center,
            dim=1,
        )

        collision_obs = dist_obs_true <= (self.obsR + COLLISION_MARGIN)

        unstable = (
            (self.state[:, 2] < 0.1)
            | (
                torch.linalg.norm(
                    self.state[:, 0:3] - self.goal.unsqueeze(0),
                    dim=1,
                ) > 50.0
            )
            | (self.state[:, 6].abs() > math.radians(80.0))
            | (self.state[:, 7].abs() > math.radians(80.0))
        )

        collision = collision_obs | unstable

        dist_obs_est = torch.linalg.norm(
            q_next_est - self.obs_center,
            dim=1,
        )

        clearance = dist_obs_est - self.obsR

        dist_goal = torch.linalg.norm(
            q_next_est - self.goal.unsqueeze(0),
            dim=1,
        )

        reward = -dist_goal / self.dist_start_goal
        reward = torch.where(
            dist_goal < self.threshold,
            reward + 3.0,
            reward,
        )

        reward = reward + torch.where(
            clearance <= 0.0,
            -50.0 * torch.ones_like(reward),
            torch.zeros_like(reward),
        )

        soft = torch.clamp(SAFETY_MARGIN - clearance, min=0.0)
        reward = reward - 50.0 * soft

        reward = reward - 0.05 * torch.sum(v_ref * v_ref, dim=1)
        reward = reward - 0.02 * torch.sum(
            self.state[:, 6:9] * self.state[:, 6:9],
            dim=1,
        )

        prev_goal = torch.linalg.norm(
            q_est_prev - self.goal.unsqueeze(0),
            dim=1,
        )
        reward = reward + 2.0 * (prev_goal - dist_goal)

        reward = torch.where(
            collision,
            reward - 50.0,
            reward,
        )

        done_goal = dist_goal < self.threshold
        timeout = (self.episode_step + 1) >= MAX_STEPS_PER_EPISODE

        done = done_goal | collision | timeout

        return reward, done, done_goal, collision

    @torch.no_grad()
    def step(self, action):
        obs = self.get_obs()
        q_est_prev = self.xhat[:, 0:3].clone()

        action = torch.clamp(action, -1.0, 1.0)

        v_ref = V_REF_MAX * action
        v_ref[:, 2] = torch.clamp(
            v_ref[:, 2],
            -Z_VEL_LIMIT,
            Z_VEL_LIMIT,
        )

        for _ in range(TS.vel_steps_per_rl):
            a_cmd = self.velocity_loop(v_ref)
            att_ref = self.acceleration_to_attitude(a_cmd)

            for _ in range(TS.att_steps_per_vel):
                control = self.attitude_loop(att_ref)

                true_acc = self.quad_step(control)

                acc_meas = true_acc + QP.acc_noise_std * torch.randn_like(true_acc)

                self.ekf_predict(acc_meas)

                self.gps_counter += 1

                gps_mask = self.gps_counter >= TS.gps_steps

                if gps_mask.any():
                    self.gps_counter[gps_mask] = 0

                    z = self.state[:, 0:3] + QP.gps_noise_std * torch.randn(
                        (self.N, 3),
                        device=DEVICE,
                        dtype=DTYPE,
                    )

                    self.ekf_update(z, gps_mask)

        self.obstacles.step(TS.dt_rl)
        self.obs_center, self.v_obs = self.obstacles.current()

        q_next_est = self.xhat[:, 0:3].clone()
        q_true = self.state[:, 0:3].clone()

        reward, done, done_goal, collision = self.reward_done(
            q_est_prev,
            q_next_est,
            q_true,
            v_ref,
        )

        self.episode_return += reward
        self.episode_step += 1

        obs2 = self.get_obs()

        if done.any():
            ret_cpu = self.episode_return[done].detach().cpu().numpy().tolist()
            suc_cpu = done_goal[done].float().detach().cpu().numpy().tolist()
            col_cpu = collision[done].float().detach().cpu().numpy().tolist()

            self.completed_returns.extend(ret_cpu)
            self.completed_success.extend(suc_cpu)
            self.completed_collision.extend(col_cpu)

        self.reset_mask(done)

        return obs, action, reward, obs2, done


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate_policy(agent, num_eval_envs=128, max_steps=500, curriculum_level=3):
    env = BatchedQuadrotorEnv(num_eval_envs)
    env.set_curriculum(curriculum_level)

    obs = env.get_obs()

    total_done = 0
    total_success = 0.0
    total_collision = 0.0

    for _ in range(max_steps):
        action = agent.act(obs, noise=None)
        _, _, _, _, _ = env.step(action)
        obs = env.get_obs()

        if len(env.completed_success) > total_done:
            new_s = env.completed_success[total_done:]
            new_c = env.completed_collision[total_done:]

            total_success += sum(new_s)
            total_collision += sum(new_c)
            total_done = len(env.completed_success)

        if total_done >= num_eval_envs:
            break

    success_rate = total_success / max(total_done, 1)
    collision_rate = total_collision / max(total_done, 1)

    return success_rate, collision_rate


# ============================================================
# Demonstration collection and actor warm-start
# ============================================================

@torch.no_grad()
def collect_demonstrations(replay, num_steps=DEMO_STEPS):
    """
    Fill replay with classical-guidance demonstrations. These transitions are
    not a different algorithm; they simply give DDPG a useful initial data
    distribution and avoid a cold random start.
    """
    demo_env = BatchedQuadrotorEnv(NUM_ENVS)
    demo_env.set_curriculum(0)

    obs = demo_env.get_obs()
    steps = 0

    while steps < num_steps:
        action = classical_guidance_policy(obs)
        obs_t, act_t, rew_t, obs2_t, done_t = demo_env.step(action)

        # Demonstrations are stored as one-step transitions.
        gamma_t = GAMMA * torch.ones_like(rew_t)
        prio_t = 5.0 * torch.ones_like(rew_t)

        replay.store_batch(
            obs_t,
            act_t,
            rew_t,
            obs2_t,
            done_t,
            gamma_n=gamma_t,
            priority=prio_t,
        )

        obs = demo_env.get_obs()
        steps += NUM_ENVS

    print(f"Collected {min(num_steps, steps)} demonstration transitions.")


def pretrain_actor_from_guidance(agent, replay, updates=BC_PRETRAIN_UPDATES):
    """
    Behaviour cloning warm-start:
    actor(obs) is trained to imitate the classical guidance action.
    After this phase, DDPG still learns from critic gradients.
    """
    losses = []

    for i in range(updates):
        beta = 1.0
        obs, *_ = replay.sample(BC_BATCH_SIZE, beta)
        loss_bc = agent.behavior_clone_update(obs)
        losses.append(loss_bc)

        if (i + 1) % 250 == 0:
            print(f"BC update {i + 1:04d}/{updates} | loss_bc {np.mean(losses[-250:]):.5f}")

    return float(np.mean(losses)) if losses else np.nan


# ============================================================
# Curriculum schedule
# ============================================================

def curriculum_level_from_episodes(n_done):
    """
    You can tune these thresholds after one run.
    The important idea is to avoid showing the hardest moving-obstacle task
    before the actor/critic have learned basic goal-directed control.
    """
    if n_done < 1000:
        return 0
    if n_done < 2500:
        return 1
    if n_done < 4000:
        return 2
    return 3


def beta_by_step(global_step):
    frac = min(1.0, global_step / PER_BETA_FRAMES)
    return PER_BETA_START + frac * (1.0 - PER_BETA_START)


# ============================================================
# Training
# ============================================================

print(f"Using device: {DEVICE}")
print(f"Parallel environments: {NUM_ENVS}")
print("Training mode: sample-efficient DDPG with BC warm-start + PER + n-step targets + OU noise + curriculum")

env = BatchedQuadrotorEnv(NUM_ENVS)
agent = DDPGAgent()
replay = PrioritizedGPUReplayBuffer(REPLAY_SIZE)
nstep = NStepCollector(NUM_ENVS, n_step=N_STEP, gamma=GAMMA)
ou_noise = OUNoise(NUM_ENVS, ACT_DIM)

# 1. Demonstration data and actor warm-start.
collect_demonstrations(replay, DEMO_STEPS)
mean_bc_loss = pretrain_actor_from_guidance(agent, replay, BC_PRETRAIN_UPDATES)
print(f"Finished BC warm-start | mean BC loss: {mean_bc_loss:.6f}")

# 2. Main DDPG training.
obs = env.get_obs()

noise_sigma = INITIAL_EXPL_NOISE
global_step = 0

logs = []
loss_q = np.nan
loss_pi = np.nan
td_abs = np.nan

last_logged_done = 0
last_eval_ep = 0
current_curriculum_level = -1

while len(env.completed_returns) < MAX_EPISODES:
    n_done = len(env.completed_returns)
    new_level = curriculum_level_from_episodes(n_done)

    if new_level != current_curriculum_level:
        current_curriculum_level = new_level
        env.set_curriculum(current_curriculum_level)
        print(f"Curriculum level changed to {current_curriculum_level} at episode {n_done}")

    global_step += NUM_ENVS

    if global_step < EARLY_RANDOM_STEPS:
        action = EARLY_RANDOM_ACTION_SCALE * (
            2.0 * torch.rand((NUM_ENVS, ACT_DIM), device=DEVICE, dtype=DTYPE) - 1.0
        )
    else:
        noise_tensor = ou_noise.sample(noise_sigma)
        action = agent.act(obs, noise=noise_tensor)

    obs_t, act_t, rew_t, obs2_t, done_t = env.step(action)

    # Reset OU state for newly terminated environments.
    if done_t.any():
        ou_noise.reset(done_t)

    # Convert vectorized one-step transitions into n-step transitions.
    packed = nstep.add_batch(obs_t, act_t, rew_t, obs2_t, done_t)
    if packed is not None:
        ns_obs, ns_act, ns_rew, ns_obs2, ns_done, ns_gamma = packed
        replay.store_batch(ns_obs, ns_act, ns_rew, ns_obs2, ns_done, gamma_n=ns_gamma)

    obs = env.get_obs()

    beta = beta_by_step(global_step)

    if replay.size >= START_TRAINING_AFTER and global_step % UPDATE_EVERY == 0:
        for _ in range(UPDATES_PER_RL_STEP):
            loss_q, loss_pi, td_abs = agent.update(replay, beta)

    n_done = len(env.completed_returns)

    if n_done > last_logged_done and (n_done - last_logged_done) >= PRINT_EVERY_EP:
        new_returns = env.completed_returns[last_logged_done:n_done]
        new_success = env.completed_success[last_logged_done:n_done]
        new_collision = env.completed_collision[last_logged_done:n_done]

        recent_success = float(np.mean(new_success))
        recent_collision = float(np.mean(new_collision))

        # Adaptive exploration: once learning begins to work, reduce noise faster.
        if recent_success >= 0.70:
            noise_sigma = max(MIN_EXPL_NOISE, noise_sigma * SUCCESS_NOISE_DECAY)
        else:
            noise_sigma = max(MIN_EXPL_NOISE, noise_sigma * NOISE_DECAY)

        row = {
            "episodes_done": n_done,
            "global_env_steps": global_step,
            "recent_return_mean": float(np.mean(new_returns)),
            "recent_success_rate": recent_success,
            "recent_collision_rate": recent_collision,
            "noise_sigma": float(noise_sigma),
            "curriculum_level": int(current_curriculum_level),
            "loss_q": float(loss_q),
            "loss_pi": float(loss_pi),
            "td_abs": float(td_abs),
            "beta": float(beta),
            "replay_size": replay.size,
        }

        logs.append(row)
        last_logged_done = n_done

        print(
            f"Ep {n_done:05d} | "
            f"Return {row['recent_return_mean']: .2f} | "
            f"Succ {row['recent_success_rate']:.2f} | "
            f"Coll {row['recent_collision_rate']:.2f} | "
            f"Noise {noise_sigma:.3f} | "
            f"Curr {current_curriculum_level} | "
            f"Q {loss_q:.3f} | "
            f"Pi {loss_pi:.3f} | "
            f"|TD| {td_abs:.3f}"
        )

    if n_done - last_eval_ep >= EVAL_EVERY_EP:
        last_eval_ep = n_done
        eval_success, eval_collision = evaluate_policy(agent, curriculum_level=3)
        print(
            f"[Eval full task] Ep {n_done:05d} | "
            f"Success {eval_success:.3f} | Collision {eval_collision:.3f}"
        )

# ============================================================
# Saving
# ============================================================

torch.save(agent.actor.state_dict(), os.path.join(SAVE_DIR, "ddpg_actor_sample_efficient.pt"))
torch.save(agent.critic.state_dict(), os.path.join(SAVE_DIR, "ddpg_critic_sample_efficient.pt"))
torch.save(agent.actor_targ.state_dict(), os.path.join(SAVE_DIR, "ddpg_actor_target_sample_efficient.pt"))
torch.save(agent.critic_targ.state_dict(), os.path.join(SAVE_DIR, "ddpg_critic_target_sample_efficient.pt"))

log_df = pd.DataFrame(logs)
log_path = os.path.join(SAVE_DIR, "training_log_sample_efficient_ddpg.csv")
log_df.to_csv(log_path, index=False)

if len(log_df) > 0:
    plt.figure(figsize=(10, 5))
    plt.plot(log_df["episodes_done"], log_df["recent_return_mean"])
    plt.xlabel("Completed episodes")
    plt.ylabel("Recent mean return")
    plt.title("Sample-efficient DDPG quadrotor training")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "training_return_sample_efficient.png"), dpi=200)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(log_df["episodes_done"], log_df["recent_success_rate"])
    plt.xlabel("Completed episodes")
    plt.ylabel("Recent success rate")
    plt.title("Sample-efficient DDPG success rate")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "training_success_sample_efficient.png"), dpi=200)
    plt.show()

success_rate, collision_rate = evaluate_policy(agent, curriculum_level=3)

print(f"Final deterministic eval success rate: {success_rate:.3f}")
print(f"Final deterministic eval collision rate: {collision_rate:.3f}")
print(f"Training log saved to: {log_path}")
