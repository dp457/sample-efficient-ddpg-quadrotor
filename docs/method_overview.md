# Method Overview

The environment models a quadrotor with 6-DOF dynamics, PID-based velocity tracking, and an EKF that fuses noisy acceleration and GNSS-like position observations. The reinforcement learning policy observes a 12-dimensional vector:

```text
[obstacle_relative_vector(3), goal_relative_vector(3), obstacle_velocity(3), EKF_velocity_estimate(3)]
```

The DDPG actor outputs a normalized 3D action in `[-1, 1]^3`. This is scaled into a velocity reference, which is tracked by the low-level PID controller.

## Sample-efficiency additions

### Demonstration warm-start

A classical guidance policy generates early transitions using goal attraction and obstacle repulsion. These transitions fill the replay buffer before RL updates begin.

### Behaviour cloning

The actor is first trained to imitate the classical guidance action. This prevents pure random cold-start exploration.

### Prioritized replay

Transitions with larger temporal-difference error are sampled more often. Importance weights reduce sampling bias.

### Multi-step targets

The critic uses n-step returns to propagate reward information faster:

```text
R_t^(n) = r_t + gamma r_{t+1} + ... + gamma^(n-1) r_{t+n-1}
```

The target is:

```text
y_t = R_t^(n) + gamma^n (1 - done) Q_target(s_{t+n}, pi_target(s_{t+n}))
```

### OU exploration

Ornstein-Uhlenbeck noise creates temporally smoother exploration than independent Gaussian noise, which is better matched to velocity-reference control.

### Curriculum learning

Training begins with easier obstacle patterns, slower obstacle motion, and a looser goal threshold. The task is gradually restored to the full dynamic obstacle environment.
