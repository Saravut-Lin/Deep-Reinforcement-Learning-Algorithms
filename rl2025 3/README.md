# Reinforcement Learning 2025 - Coursework

**University of Edinburgh | School of Informatics**

A progressive implementation of reinforcement learning algorithms, from classical dynamic programming to deep actor-critic methods for continuous control. Each exercise builds on the previous, culminating in a tuned DDPG agent that drives a simulated racetrack.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Exercise 1 - MDP Solvers](#exercise-1---mdp-solvers)
- [Exercise 2 - Tabular RL](#exercise-2---tabular-rl)
- [Exercise 3 - Deep Q-Networks](#exercise-3---deep-q-networks)
- [Exercise 4 - DDPG for Continuous Control](#exercise-4---ddpg-for-continuous-control)
- [Exercise 5 - Enhanced DDPG & Hyperparameter Tuning](#exercise-5---enhanced-ddpg--hyperparameter-tuning)
- [Algorithms at a Glance](#algorithms-at-a-glance)
- [Key Results](#key-results)
- [Technologies](#technologies)

---

## Project Structure

```
rl2025/
├── exercise1/               # Value Iteration & Policy Iteration
│   ├── mdp.py               # MDP representation (transition & reward matrices)
│   └── mdp_solver.py        # VI and PI solvers
├── exercise2/               # Tabular Q-Learning & Monte Carlo
│   ├── agents.py            # QLearningAgent, MonteCarloAgent
│   ├── train_q_learning.py  # Q-Learning training loop
│   ├── train_monte_carlo.py # Every-Visit MC training loop
│   └── utils.py             # Evaluation utilities
├── exercise3/               # DQN & Discretised Q-Learning
│   ├── agents.py            # DQN agent, DiscreteRL agent
│   ├── networks.py          # FCNetwork (fully connected with ReLU)
│   ├── replay.py            # Experience replay buffer
│   ├── train_dqn.py         # DQN training with epsilon decay sweeps
│   └── train_discreterl.py  # DiscreteRL training with LR sweeps
├── exercise4/               # DDPG (Deep Deterministic Policy Gradient)
│   ├── agents.py            # DDPG with actor-critic architecture
│   ├── train_ddpg.py        # Training on Racetrack-v0
│   └── racetrack_latest.pt  # Saved model weights
├── exercise5/               # Enhanced DDPG + Hyperparameter Sweep
│   ├── enhanced_ddpg.py     # PER, parameter noise, orthogonal init
│   ├── train_ddpg.py        # Sweep across architectures & tau values
│   └── *.pt                 # 60+ saved models from sweep
├── util/
│   ├── hparam_sweeping.py   # Grid search utilities
│   └── result_processing.py # Run aggregation across seeds
├── constants.py             # All hyperparameter configs
└── answer_sheet.py          # Written answers to assignment questions
```

---

## Setup & Installation

```bash
# Clone the repository
git clone <repo-url>
cd rl2025

# Create a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install gymnasium numpy torch highway-env
```

> **Note:** Exercise 4 & 5 require the `highway-env` package for the Racetrack-v0 environment.

---

## Exercise 1 - MDP Solvers

**Goal:** Solve a finite Markov Decision Process exactly using dynamic programming.

### Algorithms

| Algorithm | Description |
|---|---|
| **Value Iteration** | Iteratively applies the Bellman optimality equation until the value function converges, then extracts the greedy policy |
| **Policy Iteration** | Alternates between full policy evaluation (solving a linear system) and policy improvement until the policy stabilises |

### Environment

Custom "rock jumping" MDP with states `{rock0, rock1, land}` and actions `{jump0, jump1, stay}`, using a discount factor of gamma = 0.85.

### Run

```bash
python -m rl2025.exercise1.mdp_solver
```

---

## Exercise 2 - Tabular RL

**Goal:** Learn policies in stochastic environments without access to the transition model.

### Algorithms

| Algorithm | Update Rule | Episodes |
|---|---|---|
| **Q-Learning** | `Q(s,a) += alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]` | 10,000 |
| **Every-Visit Monte Carlo** | `Q(s,a) += (G - Q(s,a)) / N(s,a)` | 300,000 |

Both agents use **epsilon-greedy** exploration with linear decay schedules.

### Environment

**FrozenLake8x8-v1** (Gymnasium) -- tested in both slippery (stochastic transitions) and non-slippery (deterministic) variants.

### Key Findings

- **gamma = 0.99** outperforms **gamma = 0.8** for both algorithms
- Monte Carlo is **more sensitive** to gamma because it accumulates returns over entire episodes, whereas Q-Learning bootstraps from single-step estimates
- The slippery variant is significantly harder due to stochastic transitions disrupting learned paths

### Run

```bash
python -m rl2025.exercise2.train_q_learning
python -m rl2025.exercise2.train_monte_carlo
```

---

## Exercise 3 - Deep Q-Networks

**Goal:** Scale RL to continuous state spaces using function approximation.

### Algorithms

| Algorithm | Approach | Environments |
|---|---|---|
| **DQN** | Neural network Q-function with experience replay and target network | CartPole-v1, MountainCar-v0 |
| **DiscreteRL** | Tabular Q-Learning over a discretised state space (8x8 bins) | CartPole-v1, MountainCar-v0 |

### DQN Architecture

- Fully connected network with ReLU activations
- **Experience replay** buffer (capacity: 1M transitions)
- **Target network** hard-updated every 2,000 timesteps
- Three epsilon-decay strategies explored: **constant**, **linear**, **exponential**

### Key Findings

- **DiscreteRL:** learning rate `2e-2` achieves the best final returns on MountainCar
- **DQN linear decay:** exploration fraction `0.01` (fast decay) works best
- **DQN exponential decay:** decay factor `0.5` is optimal
- Linear exploration fraction generalises better across environments because it scales with the total training budget
- DQN loss does **not** decrease monotonically like supervised learning -- targets shift as the policy improves, and periodic target network updates cause visible loss spikes

### Run

```bash
python -m rl2025.exercise3.train_dqn
python -m rl2025.exercise3.train_discreterl
```

---

## Exercise 4 - DDPG for Continuous Control

**Goal:** Control a vehicle on a racetrack with continuous steering and throttle.

### Algorithm: Deep Deterministic Policy Gradient (DDPG)

An actor-critic method for continuous action spaces:

| Component | Role | Details |
|---|---|---|
| **Actor** | Deterministic policy pi(s) -> a | FC network with Tanh output (actions in [-1, 1]) |
| **Critic** | Q-function Q(s, a) -> R | FC network, takes (state, action) concatenated as input |
| **Target Networks** | Stabilise training | Soft-updated with tau = 0.005 |
| **Exploration** | Gaussian noise | std = 0.1 added to actor output |

### Environment

**Racetrack-v0** (`highway-env`) -- the agent must navigate a multi-lane racetrack, maximising speed while staying on track. Episode length: 200 steps.

### Hyperparameters

| Parameter | Value |
|---|---|
| gamma | 0.95 |
| Actor LR | 1e-3 |
| Critic LR | 1e-3 |
| tau | 0.005 |
| Batch size | 64 |
| Buffer capacity | 1,000,000 |
| Target return | 500.0 |

### Run

```bash
python -m rl2025.exercise4.train_ddpg
```

---

## Exercise 5 - Enhanced DDPG & Hyperparameter Tuning

**Goal:** Push DDPG performance further with architectural and algorithmic improvements.

### Enhancements over Exercise 4

1. **Prioritised Experience Replay (PER)**
   - Samples transitions proportional to their TD-error magnitude
   - Importance sampling correction with beta annealing to 1.0

2. **Adaptive Noise Scheduling**
   - Starts with high exploration noise (0.8) that decays over training
   - Periodic "exploration bursts" to escape local optima

3. **Orthogonal Weight Initialisation**
   - Critic gain: 1.0 | Actor gain: 0.1
   - Improves gradient flow in early training

4. **Gradient Clipping** (max norm = 1.0)

### Hyperparameter Sweep

Swept over network architectures and target update rates across 3 seeds each:

| Parameter | Values Tested |
|---|---|
| Critic hidden sizes | [256, 256], [512, 256] |
| Policy hidden sizes | [128, 128], [256, 128] |
| tau | 0.01, 0.1 |

### Best Configuration

| Parameter | Value |
|---|---|
| Critic hidden size | [512, 256] |
| Policy hidden size | [128, 128] |
| tau | 0.1 |
| **Mean return** | **374.86 +/- 52.78** |

A larger critic network improved value estimation accuracy, while a compact actor maintained training stability. The higher tau (0.1) enabled faster propagation of learned values to the target network.

### Run

```bash
python -m rl2025.exercise5.train_ddpg
```

---

## Algorithms at a Glance

| # | Algorithm | Type | State Space | Action Space | Environment |
|---|---|---|---|---|---|
| 1 | Value Iteration | Dynamic Programming | Discrete | Discrete | Custom MDP |
| 1 | Policy Iteration | Dynamic Programming | Discrete | Discrete | Custom MDP |
| 2 | Q-Learning | Tabular | Discrete | Discrete | FrozenLake8x8 |
| 2 | Every-Visit MC | Tabular | Discrete | Discrete | FrozenLake8x8 |
| 3 | DQN | Deep RL | Continuous | Discrete | CartPole, MountainCar |
| 3 | DiscreteRL | Tabular (binned) | Continuous | Discrete | CartPole, MountainCar |
| 4 | DDPG | Actor-Critic | Continuous | Continuous | Racetrack |
| 5 | Enhanced DDPG | Actor-Critic + PER | Continuous | Continuous | Racetrack |

---

## Key Results

| Exercise | Best Algorithm | Environment | Result |
|---|---|---|---|
| 2 | Q-Learning (gamma=0.99) | FrozenLake8x8 | Converges in 10K episodes |
| 2 | Monte Carlo (gamma=0.99) | FrozenLake8x8 | Converges in 300K episodes |
| 3 | DQN (linear, frac=0.01) | CartPole-v1 | Solves within 50K steps |
| 3 | DiscreteRL (lr=2e-2) | MountainCar-v0 | Best tabular baseline |
| 4 | DDPG | Racetrack-v0 | Target: 500.0 |
| 5 | Enhanced DDPG | Racetrack-v0 | **374.86 +/- 52.78** |

---

## Technologies

- **Python 3.10+**
- **PyTorch** -- neural networks and autograd
- **Gymnasium** -- RL environments (FrozenLake, CartPole, MountainCar)
- **highway-env** -- Racetrack-v0 driving simulation
- **NumPy** -- numerical computation

---

## License

This project was completed as part of the Reinforcement Learning course (2025) at the University of Edinburgh.
