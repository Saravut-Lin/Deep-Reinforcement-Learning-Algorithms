import os
import gymnasium as gym
import numpy as np
from torch.optim import Adam
from typing import Dict, Iterable
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.distributions import Normal

from rl2025.exercise3.agents import Agent
from rl2025.exercise3.networks import FCNetwork
from rl2025.exercise3.replay import Transition


class DiagGaussian(torch.nn.Module):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def sample(self):
        eps = Variable(torch.randn(*self.mean.size()))
        return self.mean + self.std * eps


class DDPG(Agent):
    """ DDPG

        ** YOU NEED TO IMPLEMENT THE FUNCTIONS IN THIS CLASS **

        :attr critic (FCNetwork): fully connected critic network
        :attr critic_optim (torch.optim): PyTorch optimiser for critic network
        :attr policy (FCNetwork): fully connected actor network for policy
        :attr policy_optim (torch.optim): PyTorch optimiser for actor network
        :attr gamma (float): discount rate gamma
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
            **kwargs,
    ):
        """
        :param action_space (gym.Space): environment's action space
        :param observation_space (gym.Space): environment's observation space
        :param gamma (float): discount rate gamma
        :param critic_learning_rate (float): learning rate for critic optimisation
        :param policy_learning_rate (float): learning rate for policy optimisation
        :param critic_hidden_size (Iterable[int]): list of hidden dimensionalities for fully connected critic
        :param policy_hidden_size (Iterable[int]): list of hidden dimensionalities for fully connected policy
        :param tau (float): step for the update of the target networks
        """
        super().__init__(action_space, observation_space)
        STATE_SIZE = observation_space.shape[0]
        ACTION_SIZE = action_space.shape[0]

        self.upper_action_bound = action_space.high[0]
        self.lower_action_bound = action_space.low[0]

        # ######################################### #
        #  BUILD YOUR NETWORKS AND OPTIMIZERS HERE  #
        # ######################################### #
        # self.actor = Actor(STATE_SIZE, policy_hidden_size, ACTION_SIZE)
        self.actor = FCNetwork(
            (STATE_SIZE, *policy_hidden_size, ACTION_SIZE), output_activation=torch.nn.Tanh
        )
        self.actor_target = FCNetwork(
            (STATE_SIZE, *policy_hidden_size, ACTION_SIZE), output_activation=torch.nn.Tanh
        )

        self.actor_target.hard_update(self.actor)
        # self.critic = Critic(STATE_SIZE + ACTION_SIZE, critic_hidden_size)
        # self.critic_target = Critic(STATE_SIZE + ACTION_SIZE, critic_hidden_size)

        self.critic = FCNetwork(
            (STATE_SIZE + ACTION_SIZE, *critic_hidden_size, 1), output_activation=None
        )
        self.critic_target = FCNetwork(
            (STATE_SIZE + ACTION_SIZE, *critic_hidden_size, 1), output_activation=None
        )
        self.critic_target.hard_update(self.critic)

        self.policy_optim = Adam(self.actor.parameters(), lr=policy_learning_rate, eps=1e-3)
        self.critic_optim = Adam(self.critic.parameters(), lr=critic_learning_rate, eps=1e-3)


        # ############################################# #
        # WRITE ANY HYPERPARAMETERS YOU MIGHT NEED HERE #
        # ############################################# #
        self.gamma = gamma
        self.critic_learning_rate = critic_learning_rate
        self.policy_learning_rate = policy_learning_rate
        self.tau = tau

        # ################################################### #
        # DEFINE A GAUSSIAN THAT WILL BE USED FOR EXPLORATION #
        # ################################################### #
        self.noise_mean = torch.zeros(ACTION_SIZE)
        self.noise_std = 0.1 * torch.ones(ACTION_SIZE)
        self.noise = Normal(self.noise_mean, self.noise_std)

        # ############################### #
        # WRITE ANY AGENT PARAMETERS HERE #
        # ############################### #

        self.saveables.update(
            {
                "actor": self.actor,
                "actor_target": self.actor_target,
                "critic": self.critic,
                "critic_target": self.critic_target,
                "policy_optim": self.policy_optim,
                "critic_optim": self.critic_optim,
            }
        )


    def save(self, path: str, suffix: str = "") -> str:
        """Saves saveable PyTorch models under given path

        The models will be saved in directory found under given path in file "models_{suffix}.pt"
        where suffix is given by the optional parameter (by default empty string "")

        :param path (str): path to directory where to save models
        :param suffix (str, optional): suffix given to models file
        :return (str): path to file of saved models file
        """
        torch.save(self.saveables, path)
        return path


    def restore(self, filename: str, dir_path: str = None):
        """Restores PyTorch models from models file given by path

        :param filename (str): filename containing saved models
        :param dir_path (str, optional): path to directory where models file is located
        """

        if dir_path is None:
            dir_path = os.getcwd()
        save_path = os.path.join(dir_path, filename)
        checkpoint = torch.load(save_path, weights_only=False)
        for k, v in self.saveables.items():
            v.load_state_dict(checkpoint[k].state_dict())


    def schedule_hyperparameters(self, timestep: int, max_timesteps: int):
        """Updates the hyperparameters

        **YOU MAY IMPLEMENT THIS FUNCTION FOR Q5**

        This function is called before every episode and allows you to schedule your
        hyperparameters.

        :param timestep (int): current timestep at the beginning of the episode
        :param max_timestep (int): maximum timesteps that the training loop will run for
        """
        ### PUT YOUR CODE HERE ###
        """
        Implement adaptive noise scheduling for better exploration and custom weight initialization
        
        This function handles both noise scheduling and custom weight initialization
        when called for the first time (timestep=0)
        """
        # Custom weight initialization at the start of training
        if timestep == 0:
            # Initialize critic with orthogonal initialization
            for layer in self.critic.layers:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.orthogonal_(layer.weight, gain=1.0)
                    if layer.bias is not None:
                        torch.nn.init.constant_(layer.bias, 0.0)
            
            # Initialize actor with smaller weights for stability
            for layer in self.actor.layers:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.orthogonal_(layer.weight, gain=0.1)
                    if layer.bias is not None:
                        torch.nn.init.constant_(layer.bias, 0.0)
        
        # Adaptive noise scheduling
        # Start with high noise that decays over time
        start_noise = 0.8
        end_noise = 0.05
        
        # Basic decay schedule
        progress = min(1.0, timestep / (0.7 * max_timesteps))
        base_noise = start_noise + (end_noise - start_noise) * progress
        
        # Add occasional noise bursts to escape local optima
        # Higher chance of noise bursts early in training
        burst_chance = 0.1 * (1 - progress)
        if np.random.random() < burst_chance:
            # Double the noise temporarily for exploration bursts
            noise_scale = min(1.0, base_noise * 2)
        else:
            noise_scale = base_noise
        
        self.noise_std = noise_scale * torch.ones_like(self.noise_std)
        self.noise = Normal(self.noise_mean, self.noise_std)


    def act(self, obs: np.ndarray, explore: bool):
        """Returns an action (should be called at every timestep)

        **YOU MUST IMPLEMENT THIS FUNCTION FOR Q4**

        When explore is False you should select the best action possible (greedy). However, during exploration,
        you should be implementing exporation using the self.noise variable that you should have declared in the __init__.
        Use schedule_hyperparameters() for any hyperparameters that you want to change over time.

        :param obs (np.ndarray): observation vector from the environment
        :param explore (bool): flag indicating whether we should explore
        :return (sample from self.action_space): action the agent should perform
        """
        ### PUT YOUR CODE HERE ###
        # Convert observation to tensor
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)  # Add batch dimension
        
        # Get deterministic action from policy
        with torch.no_grad():
            action = self.actor(obs_tensor).squeeze(0).numpy()
        
        # Add exploration noise if in training mode
        if explore:
            # Sample noise from Gaussian distribution
            noise = self.noise.sample().numpy()
            action = action + noise
        
        # Clip action to ensure it's within bounds
        action = np.clip(action, self.lower_action_bound, self.upper_action_bound)
        
        return action


    def update(self, batch: Transition) -> Dict[str, float]:
        """Update function for DQN

        **YOU MUST IMPLEMENT THIS FUNCTION FOR Q4**

        This function is called after storing a transition in the replay buffer. This happens
        every timestep. It should update your critic and actor networks, target networks with soft
        updates, and return the q_loss and the policy_loss in the form of a dictionary.

        :param batch (Transition): batch vector from replay buffer
        :return (Dict[str, float]): dictionary mapping from loss names to loss values
        """
        ### PUT YOUR CODE HERE ###
        # Convert batch data to tensors - using correct attribute names
        states = torch.FloatTensor(batch.states)
        actions = torch.FloatTensor(batch.actions)
        rewards = torch.FloatTensor(batch.rewards).unsqueeze(1)
        next_states = torch.FloatTensor(batch.next_states)
        dones = torch.FloatTensor(batch.done).unsqueeze(1)
        
        # ---------------------- Update Critic ----------------------
        # Get next actions from target actor for next states
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            # Input to target critic is [next_state, next_action]
            critic_target_input = torch.cat([next_states, next_actions], dim=1)
            # Get target Q-values
            target_q_values = self.critic_target(critic_target_input)
            # Calculate target using Bellman equation
            targets = rewards + self.gamma * (1 - dones) * target_q_values
        
        # Get current Q-value estimates
        critic_input = torch.cat([states, actions], dim=1)
        current_q_values = self.critic(critic_input)
        
        # Calculate critic loss (MSE between current and target Q-values)
        q_loss = F.mse_loss(current_q_values, targets)
        
        # Optimize critic
        self.critic_optim.zero_grad()
        q_loss.backward()
        self.critic_optim.step()
        
        # ---------------------- Update Actor ----------------------
        # Get actions from current actor for current states
        current_actions = self.actor(states)
        # Input to critic is [state, action]
        actor_critic_input = torch.cat([states, current_actions], dim=1)
        
        # Calculate actor loss (negative of expected Q-value)
        # We use negative because we want to maximize Q, but optimizers minimize loss
        p_loss = -self.critic(actor_critic_input).mean()
        
        # Optimize actor
        self.policy_optim.zero_grad()
        p_loss.backward()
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
        
        return {
            "q_loss": q_loss.item(),
            "p_loss": p_loss.item(),
        }
