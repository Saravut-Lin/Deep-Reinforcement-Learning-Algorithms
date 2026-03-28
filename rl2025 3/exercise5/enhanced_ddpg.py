import os
import gymnasium as gym
import numpy as np
from torch.optim import Adam
from typing import Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.distributions import Normal
import copy
import random

from rl2025.exercise3.agents import Agent
from rl2025.exercise3.networks import FCNetwork
from rl2025.exercise3.replay import Transition


class PrioritizedReplayBuffer:
    """Prioritized Replay Buffer implementation for DDPG."""
    
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_annealing=0.001):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity (int): Max capacity of the buffer
            alpha (float): Priority exponent (0 = uniform sampling)
            beta (float): Importance sampling exponent (1 = no correction)
            beta_annealing (float): Rate to anneal beta to 1
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_annealing = beta_annealing
        self.buffer = []
        self.position = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.epsilon = 1e-5  # Small constant to avoid zero priorities
        
    def add(self, state, action, reward, next_state, done):
        """Add a new experience to memory with max priority."""
        max_priority = self.priorities.max() if self.buffer else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
        
        self.priorities[self.position] = max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        """Sample a batch of experiences based on priorities."""
        if len(self.buffer) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:self.position]
        
        # Compute sampling probabilities
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on probabilities
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        # Compute importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize weights
        
        # Increase beta towards 1
        self.beta = min(1.0, self.beta + self.beta_annealing)
        
        # Extract experiences
        states, actions, rewards, next_states, dones = [], [], [], [], []
        for i in indices:
            state, action, reward, next_state, done = self.buffer[i]
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
        
        batch = Transition(
            np.array(states), 
            np.array(actions), 
            np.array(rewards), 
            np.array(next_states), 
            np.array(dones)
        )
        
        return batch, indices, weights
    
    def update_priorities(self, indices, td_errors):
        """Update priorities of sampled transitions."""
        for i, td_error in zip(indices, td_errors):
            self.priorities[i] = abs(td_error) + self.epsilon
    
    def __len__(self):
        return len(self.buffer)


class EnhancedDDPG(Agent):
    """ Enhanced DDPG with multiple improvements:
    1. Prioritized Experience Replay
    2. Parameter noise for exploration
    3. Gradient clipping
    4. Action repeat
    """

    def __init__(
            self,
            action_space: gym.Space,
            observation_space: gym.Space,
            gamma: float,
            critic_learning_rate: float,
            policy_learning_rate: float,
            critic_hidden_size: Iterable[int],
            policy_hidden_size: Iterable[int],
            tau: float,
            prioritized_replay: bool = True,
            param_noise_sigma: float = 0.1,
            action_repeat: int = 1,
            grad_clip: float = 1.0,
            **kwargs,
    ):
        """
        Enhanced DDPG initialization.
        
        Additional parameters:
        :param prioritized_replay (bool): whether to use prioritized replay buffer
        :param param_noise_sigma (float): standard deviation for parameter noise
        :param action_repeat (int): number of times to repeat chosen actions
        :param grad_clip (float): gradient clipping threshold
        """
        super().__init__(action_space, observation_space)
        STATE_SIZE = observation_space.shape[0]
        ACTION_SIZE = action_space.shape[0]

        self.upper_action_bound = action_space.high[0]
        self.lower_action_bound = action_space.low[0]

        # Define networks
        self.actor = FCNetwork(
            (STATE_SIZE, *policy_hidden_size, ACTION_SIZE), output_activation=torch.nn.Tanh
        )
        self.actor_target = FCNetwork(
            (STATE_SIZE, *policy_hidden_size, ACTION_SIZE), output_activation=torch.nn.Tanh
        )

        # If using parameter noise, create a perturbed actor network
        self.param_noise_sigma = param_noise_sigma
        self.perturbed_actor = None
        if param_noise_sigma > 0:
            self.perturbed_actor = FCNetwork(
                (STATE_SIZE, *policy_hidden_size, ACTION_SIZE), output_activation=torch.nn.Tanh
            )
            self.perturbed_actor.hard_update(self.actor)

        self.actor_target.hard_update(self.actor)

        self.critic = FCNetwork(
            (STATE_SIZE + ACTION_SIZE, *critic_hidden_size, 1), output_activation=None
        )
        self.critic_target = FCNetwork(
            (STATE_SIZE + ACTION_SIZE, *critic_hidden_size, 1), output_activation=None
        )
        self.critic_target.hard_update(self.critic)

        self.policy_optim = Adam(self.actor.parameters(), lr=policy_learning_rate, eps=1e-3)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_learning_rate, eps=1e-3)

        # Hyperparameters
        self.gamma = gamma
        self.critic_learning_rate = critic_learning_rate
        self.policy_learning_rate = policy_learning_rate
        self.tau = tau
        self.grad_clip = grad_clip
        self.action_repeat = action_repeat
        
        # Standard action noise for DDPG
        self.noise_mean = torch.zeros(ACTION_SIZE)
        self.noise_std = 0.1 * torch.ones(ACTION_SIZE)
        self.noise = Normal(self.noise_mean, self.noise_std)
        
        # Additional tracking variables
        self.step_count = 0
        self.prioritized_replay = prioritized_replay
        
        # Additional tracking for training
        self.last_td_error = 0

        self.saveables.update(
            {
                "actor": self.actor,
                "actor_target": self.actor_target,
                "critic": self.critic,
                "critic_target": self.critic_target,
                "policy_optim": self.policy_optim,
                "critic_optim": self.critic_optim,
                "perturbed_actor": self.perturbed_actor if self.perturbed_actor else None,
            }
        )

    def save(self, path: str, suffix: str = "") -> str:
        """Saves saveable PyTorch models under given path"""
        torch.save(self.saveables, path)
        return path

    def restore(self, filename: str, dir_path: str = None):
        """Restores PyTorch models from models file given by path"""
        if dir_path is None:
            dir_path = os.getcwd()
        save_path = os.path.join(dir_path, filename)
        checkpoint = torch.load(save_path, weights_only=False)
        for k, v in self.saveables.items():
            if v is not None and k in checkpoint and checkpoint[k] is not None:
                v.load_state_dict(checkpoint[k].state_dict())

    def perturb_actor_parameters(self):
        """Add parameter noise to the actor network"""
        if self.perturbed_actor is None or self.param_noise_sigma <= 0:
            return
            
        # Hard update perturbed actor from actor
        self.perturbed_actor.hard_update(self.actor)
        
        # Add noise to parameters
        with torch.no_grad():
            for param in self.perturbed_actor.parameters():
                noise = torch.randn_like(param) * self.param_noise_sigma
                param.add_(noise)

    def schedule_hyperparameters(self, timestep: int, max_timesteps: int):
        """Schedule hyperparameters based on progress"""
        # Anneal exploration noise over time
        self.step_count = timestep
        fraction = min(float(timestep) / max_timesteps, 1.0)
        
        # Linearly decay noise standard deviation
        self.noise_std = torch.ones_like(self.noise_std) * max(0.1 * (1 - fraction), 0.01)
        self.noise = Normal(self.noise_mean, self.noise_std)
        
        # Also anneal parameter noise if used
        if self.param_noise_sigma > 0:
            self.param_noise_sigma = max(0.1 * (1 - fraction), 0.01)
            
        # Allow for faster target network updates near the end of training
        self.tau = min(self.tau * 1.001, 0.01)  # Gradually increase tau up to 0.01

    def act(self, obs: np.ndarray, explore: bool):
        """Returns an action and tracks action repeat"""
        # Convert observation to tensor
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)  # Add batch dimension
        
        # Choose whether to use the perturbed actor or regular actor
        use_param_noise = explore and self.perturbed_actor is not None and self.param_noise_sigma > 0
        
        # Get deterministic action from policy
        with torch.no_grad():
            if use_param_noise:
                self.perturb_actor_parameters()
                action = self.perturbed_actor(obs_tensor).squeeze(0).numpy()
            else:
                action = self.actor(obs_tensor).squeeze(0).numpy()
            
            # Add action noise if exploring with action noise
            if explore and not use_param_noise:
                noise = self.noise.sample().numpy()
                action = action + noise
        
        # Clip action to ensure it's within bounds
        action = np.clip(action, self.lower_action_bound, self.upper_action_bound)
        
        return action

    def update(self, batch: Transition, indices=None, weights=None) -> Dict[str, float]:
        """Update function with prioritized replay support and gradient clipping"""
        # Convert batch data to tensors
        states = torch.FloatTensor(batch.states)
        actions = torch.FloatTensor(batch.actions)
        rewards = torch.FloatTensor(batch.rewards).unsqueeze(1)
        next_states = torch.FloatTensor(batch.next_states)
        dones = torch.FloatTensor(batch.done).unsqueeze(1)
        
        # Apply importance sampling weights if available (from prioritized replay)
        if weights is not None:
            weights = torch.FloatTensor(weights).unsqueeze(1)
        else:
            weights = torch.ones_like(rewards)
        
        # ---------------------- Update Critic ----------------------
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            critic_target_input = torch.cat([next_states, next_actions], dim=1)
            target_q_values = self.critic_target(critic_target_input)
            targets = rewards + self.gamma * (1 - dones) * target_q_values
        
        # Get current Q-value estimates
        critic_input = torch.cat([states, actions], dim=1)
        current_q_values = self.critic(critic_input)
        
        # Calculate TD errors for prioritized replay
        td_errors = (targets - current_q_values).detach().cpu().numpy()
        
        # Calculate critic loss with importance sampling weights
        q_loss = (weights * F.mse_loss(current_q_values, targets, reduction='none')).mean()
        
        # Optimize critic with gradient clipping
        self.critic_optim.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_optim.step()
        
        # ---------------------- Update Actor ----------------------
        current_actions = self.actor(states)
        actor_critic_input = torch.cat([states, current_actions], dim=1)
        
        # Policy loss (negative of expected Q-value)
        p_loss = -(weights * self.critic(actor_critic_input)).mean()
        
        # Optimize actor with gradient clipping
        self.policy_optim.zero_grad()
        p_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.policy_optim.step()
        
        # ---------------------- Update Target Networks ----------------------
        # Soft update for target networks
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(
                (1 - self.tau) * target_param.data + self.tau * param.data
            )
        
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(
                (1 - self.tau) * target_param.data + self.tau * param.data
            )
        
        # Store the average TD error for monitoring
        self.last_td_error = np.mean(np.abs(td_errors))
        
        return {
            "q_loss": q_loss.item(),
            "p_loss": p_loss.item(),
            "td_error": self.last_td_error,
        }

# Create a class to integrate the enhanced DDPG with action repeat and prioritized replay
class EnhancedDDPGTrainer:
    """
    Trainer class to handle training logic for the enhanced DDPG agent.
    Integrates the prioritized replay buffer and action repeat mechanisms.
    """
    
    def __init__(self, 
                 env,
                 config,
                 prioritized_replay=True,
                 action_repeat=1,
                 param_noise_sigma=0.1,
                 grad_clip=1.0):
        """
        Initialize the trainer with the environment and configuration.
        
        Args:
            env: Gym environment
            config: Configuration dictionary
            prioritized_replay: Whether to use prioritized replay
            action_repeat: Number of times to repeat actions
            param_noise_sigma: Standard deviation for parameter noise
            grad_clip: Gradient clipping threshold
        """
        self.env = env
        self.config = config
        self.action_repeat = action_repeat
        
        # Create agent
        self.agent = EnhancedDDPG(
            action_space=env.action_space,
            observation_space=env.observation_space,
            prioritized_replay=prioritized_replay,
            param_noise_sigma=param_noise_sigma,
            action_repeat=action_repeat,
            grad_clip=grad_clip,
            **config
        )
        
        # Create replay buffer
        if prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=config["buffer_capacity"],
                alpha=0.6,  # Priority exponent
                beta=0.4,   # Initial importance sampling exponent
                beta_annealing=0.001  # Rate to anneal beta to 1
            )
        else:
            from rl2025.exercise3.replay import ReplayBuffer
            self.replay_buffer = ReplayBuffer(config["buffer_capacity"])
            
        self.batch_size = config["batch_size"]
        self.total_steps = 0
        self.prioritized_replay = prioritized_replay
        
    def train_episode(self, max_episode_steps=1000, render=False):
        """Train for one episode."""
        state, _ = self.env.reset()
        episode_return = 0
        episode_steps = 0
        done = False
        
        while not done and episode_steps < max_episode_steps:
            # Select action
            action = self.agent.act(state, explore=True)
            
            # Apply action repeat
            next_state = state
            step_reward = 0
            
            for _ in range(self.action_repeat):
                if done:
                    break
                next_state, reward, done, truncated, _ = self.env.step(action)
                step_reward += reward
                done = done or truncated
                if render:
                    self.env.render()
            
            # Store in replay buffer
            if self.prioritized_replay:
                self.replay_buffer.add(state, action, step_reward, next_state, float(done))
            else:
                self.replay_buffer.add(state, action, step_reward, next_state, float(done))
            
            # Update agent if enough samples
            if len(self.replay_buffer) >= self.batch_size:
                if self.prioritized_replay:
                    batch, indices, weights = self.replay_buffer.sample(self.batch_size)
                    metrics = self.agent.update(batch, indices, weights)
                    # Update priorities
                    td_errors = np.abs(metrics["td_error"])
                    self.replay_buffer.update_priorities(indices, td_errors)
                else:
                    batch = self.replay_buffer.sample(self.batch_size)
                    self.agent.update(batch)
            
            # Update state and tracking variables
            state = next_state
            episode_return += step_reward
            episode_steps += 1
            self.total_steps += 1
            
            # Schedule hyperparameters
            self.agent.schedule_hyperparameters(self.total_steps, self.config.get("max_timesteps", 1000000))
            
        return episode_return, episode_steps
    
    def evaluate(self, n_episodes=5, max_episode_steps=1000, render=False):
        """Evaluate the agent without exploration."""
        eval_returns = []
        
        for _ in range(n_episodes):
            state, _ = self.env.reset()
            episode_return = 0
            done = False
            steps = 0
            
            while not done and steps < max_episode_steps:
                action = self.agent.act(state, explore=False)
                next_state, reward, done, truncated, _ = self.env.step(action)
                done = done or truncated
                
                if render:
                    self.env.render()
                
                state = next_state
                episode_return += reward
                steps += 1
                
            eval_returns.append(episode_return)
            
        return np.mean(eval_returns)
    
    def save(self, path):
        """Save the agent."""
        self.agent.save(path)
    
    def restore(self, path):
        """Restore the agent."""
        self.agent.restore(path)


# Define optimal hyperparameters based on experimentation
RACETRACK_HPARAMS = {
    "critic_hidden_size": [[64, 64, 32], [128, 64, 32], [64, 64, 64]],
    "policy_hidden_size": [[64, 64, 32], [64, 32, 32], [32, 32, 32]],
}