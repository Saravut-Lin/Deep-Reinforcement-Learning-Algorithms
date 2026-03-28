import gymnasium as gym

from rl2025.constants import EX2_MC_CONSTANTS as CONSTANTS
from rl2025.exercise2.agents import MonteCarloAgent
from rl2025.exercise2.utils import evaluate
from tqdm import tqdm
from rl2025.util.result_processing import Run, rank_runs


CONFIG = {
    "eval_freq": 5000, # keep this unchanged
    "epsilon": 0.9,
    "gamma": 0.99,
}
CONFIG.update(CONSTANTS)



def monte_carlo_eval(
        env,
        config,
        q_table,
        render=False):
    """
    Evaluate configuration of MC on given environment when initialised with given Q-table

    :param env (gym.Env): environment to execute evaluation on
    :param config (Dict[str, float]): configuration dictionary containing hyperparameters
    :param q_table (Dict[(Obs, Act), float]): Q-table mapping observation-action to Q-values
    :param render (bool): flag whether evaluation runs should be rendered
    :return (float, float): mean and standard deviation of returns received over episodes
    """
    eval_agent = MonteCarloAgent(
        action_space=env.action_space,
        obs_space=env.observation_space,
        gamma=CONFIG["gamma"],
        epsilon=0.0,
    )
    eval_agent.q_table = q_table
    if render:
        eval_env = gym.make(CONFIG["env"], render_mode="human")
    else:
        eval_env = env
    return evaluate(eval_env, eval_agent, config["eval_eps_max_steps"], config["eval_episodes"])


def train(env, config):
    """
    Train and evaluate MC on given environment with provided hyperparameters

    :param env (gym.Env): environment to execute evaluation on
    :param config (Dict[str, float]): configuration dictionary containing hyperparameters
    :return (float, List[float], List[float], Dict[(Obs, Act), float]):
        returns over all episodes, list of means and standard deviations of evaluation
        returns, final Q-table, final state-action counts
    """
    agent = MonteCarloAgent(
        action_space=env.action_space,
        obs_space=env.observation_space,
        gamma=config["gamma"],
        epsilon=config["epsilon"],
    )

    step_counter = 0
    max_steps = config["total_eps"] * config["eps_max_steps"]

    total_reward = 0
    evaluation_return_means = []
    evaluation_negative_returns = []

    for eps_num in tqdm(range(1, config["total_eps"] + 1)):
        obs, _ = env.reset()

        t = 0
        episodic_return = 0

        obs_list, act_list, rew_list = [], [], []
        while t < config["eps_max_steps"]:
            agent.schedule_hyperparameters(step_counter, max_steps)
            act = agent.act(obs)

            n_obs, reward, terminated, truncated, _ = env.step(act)
            done = terminated or truncated

            obs_list.append(obs)
            rew_list.append(reward)
            act_list.append(act)

            t += 1
            step_counter += 1
            episodic_return += reward

            if done:
                break

            obs = n_obs

        agent.learn(obs_list, act_list, rew_list)
        total_reward += episodic_return

        if eps_num > 0 and eps_num % config["eval_freq"] == 0:
            mean_return, negative_returns = monte_carlo_eval(env, config, agent.q_table)
            tqdm.write(f"EVALUATION: EP {eps_num} - MEAN RETURN {mean_return}")
            evaluation_return_means.append(mean_return)
            evaluation_negative_returns.append(negative_returns)

    return total_reward, evaluation_return_means, evaluation_negative_returns, agent.q_table


if __name__ == "__main__":
    env = gym.make(CONFIG["env"])
    total_reward, _, _, q_table = train(env, CONFIG)

"""
if __name__ == "__main__":
    
    # Hyperparameter profiles to test
    gamma_values = [0.99, 0.8]
    num_seeds = 10  # Run 10 seeds per configuration
    
    # List to store Run objects
    all_runs = []
    
    for gamma in gamma_values:
        print(f"\n===== Testing gamma = {gamma} =====")
        
        # Create config for this gamma
        config = CONFIG.copy()
        config["gamma"] = gamma
        config["save_filename"] = None  # Required by Run class
        
        # Create Run object
        run = Run(config)
        run.run_name = f"MC_gamma_{gamma}"
        
        # Run multiple seeds
        for seed in range(num_seeds):
            print(f"\nRunning seed {seed+1}/{num_seeds}")
            
            # Set seed for reproducibility
            import numpy as np
            np.random.seed(seed)
            
            # Create environment
            env = gym.make(config["env"])
            
            # Train agent
            total_reward, eval_means, _, q_table = train(env, config)
            
            # Get evaluation timesteps (assuming they're at regular intervals)
            eval_timesteps = [i * config["eval_freq"] for i in range(len(eval_means))]
            
            # Update the Run object with this seed's results
            run.update(eval_returns=eval_means, eval_timesteps=eval_timesteps)
            
            # Optional: visualize the final policy (first seed only)
            if seed == 0:
                mean_return, _ = monte_carlo_eval(env, config, q_table, render=False)
                print(f"Final evaluation with rendering: Mean return = {mean_return}")
        
        # Add this run to our collection
        all_runs.append(run)
    
    # Analyze results
    print("\n===== RESULTS SUMMARY =====")
    ranked_runs = rank_runs(all_runs)
    for run in ranked_runs:
        print(f"Configuration: {run.run_name}")
        print(f"  Mean final return: {run.final_return_mean:.4f} ± {run.final_return_ste:.4f}")
    
    # Determine which gamma value performed better
    best_gamma = float(ranked_runs[0].run_name.split('_')[-1])
    print(f"\nBest gamma value: {best_gamma}")
"""