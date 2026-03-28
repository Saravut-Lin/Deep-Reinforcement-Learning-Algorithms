
############################################################################################################
##########################            RL2023 Assignment Answer Sheet              ##########################
############################################################################################################

# **PROVIDE YOUR ANSWERS TO THE ASSIGNMENT QUESTIONS IN THE FUNCTIONS BELOW.**

############################################################################################################
# Question 2
############################################################################################################

def question2_1() -> str:
    """
    (Multiple choice question):
    For the Q-learning algorithm, which value of gamma leads to the best average evaluation return?
    a) 0.99
    b) 0.8
    return: (str): your answer as a string. accepted strings: "a" or "b"
    """
    answer = "a"  # TYPE YOUR ANSWER HERE "a" or "b"
    return answer


def question2_2() -> str:
    """
    (Multiple choice question):
    For the Every-visit Monte Carlo algorithm, which value of gamma leads to the best average evaluation return?
    a) 0.99
    b) 0.8
    return: (str): your answer as a string. accepted strings: "a" or "b"
    """
    answer = "a"  # TYPE YOUR ANSWER HERE "a" or "b"
    return answer


def question2_3() -> str:
    """
    (Multiple choice question):
    Between the two algorithms (Q-Learning and Every-Visit MC), whose average evaluation return is impacted by gamma in
    a greater way?
    a) Q-Learning
    b) Every-Visit Monte Carlo
    return: (str): your answer as a string. accepted strings: "a" or "b"
    """
    answer = "b"  # TYPE YOUR ANSWER HERE "a" or "b"
    return answer


def question2_4() -> str:
    """
    (Short answer question):
    Provide a short explanation (<100 words) as to why the value of gamma affects more the evaluation returns achieved
    by [Q-learning / Every-Visit Monte Carlo] when compared to the other algorithm.
    return: answer (str): your answer as a string (100 words max)
    """
    answer = "Every-Visit Monte Carlo is more sensitive to gamma because it sums returns over entire episodes, so changes in gamma significantly shift the weighting of future rewards across the entire trajectory. Q-learning, on the other hand, updates each state-action pair with a bootstrapped estimate that depends less drastically on gamma. As a result, a small difference in gamma can produce a bigger shift in how Monte Carlo estimates returns for each visited state-action pair, leading to a more sensitive effect on its final evaluation returns."  # TYPE YOUR ANSWER HERE (100 words max)
    return answer

def question2_5() -> str:
    """
    (Short answer question):
    Provide a short explanation (<100 words) on the differences between the non-slippery and the slippery varian of the problem.
    by [Q-learning / Every-Visit Monte Carlo].
    return: answer (str): your answer as a string (100 words max)
    """
    answer = "In the non-slippery version, the agent’s chosen action always moves it in the intended direction, making navigation straightforward once a successful path is discovered. As soon as either Q-learning or Monte Carlo finds that path, it can consistently achieve a 100 percent success rate (mean return = 1.0) because there is no randomness to disrupt the chosen moves. In contrast, the slippery version introduces stochastic transitions: even if the agent selects the correct action, it might slip sideways. This makes it harder for the agent to follow an optimal path, and thus, learning takes longer, and performance often stabilises below 100%. Both Q-learning and Monte Carlo can still learn policies that navigate the ice effectively, but they exhibit more variability in returns and require more exploration and training episodes to compensate for the inherent slip probability in the environment."  # TYPE YOUR ANSWER HERE (100 words max)
    return answer


############################################################################################################
# Question 3
############################################################################################################

def question3_1() -> str:
    """
    (Multiple choice question):
    In the DiscreteRL algorithm, which learning rate achieves the highest mean returns at the end of training?
    a) 2e-2
    b) 2e-3
    c) 2e-4
    return: (str): your answer as a string. accepted strings: "a", "b" or "c"
    """
    answer = "a"  # TYPE YOUR ANSWER HERE "a", "b" or "c"
    return answer


def question3_2() -> str:
    """
    (Multiple choice question):
    When training DQN using a linear decay strategy for epsilon, which exploration fraction achieves the highest mean
    returns at the end of training?
    a) 0.99
    b) 0.75
    c) 0.01
    return: (str): your answer as a string. accepted strings: "a", "b" or "c"
    """
    answer = "c"  # TYPE YOUR ANSWER HERE "a", "b" or "c"
    return answer


def question3_3() -> str:
    """
    (Multiple choice question):
    When training DQN using an exponential decay strategy for epsilon, which epsilon decay achieves the highest
    mean returns at the end of training?
    a) 1.0
    b) 0.5
    c) 1e-5
    return: (str): your answer as a string. accepted strings: "a", "b" or "c"
    """
    answer = "b"  # TYPE YOUR ANSWER HERE "a", "b" or "c"
    return answer


def question3_4() -> str:
    """
    (Multiple choice question):
    What would the value of epsilon be at the end of training when employing an exponential decay strategy
    with epsilon decay set to 1.0?
    a) 0.0
    b) 1.0
    c) epsilon_min
    d) approximately 0.0057
    e) it depends on the number of training timesteps
    return: (str): your answer as a string. accepted strings: "a", "b", "c", "d" or "e"
    """
    answer = "b"  # TYPE YOUR ANSWER HERE "a", "b", "c", "d" or "e"
    return answer


def question3_5() -> str:
    """
    (Multiple choice question):
    What would the value of epsilon be at the end of  training when employing an exponential decay strategy
    with epsilon decay set to 0.95?
    a) 0.95
    b) 1.0
    c) epsilon_min
    d) approximately 0.0014
    e) it depends on the number of training timesteps
    return: (str): your answer as a string. accepted strings: "a", "b", "c", "d" or "e"
    """
    answer = "e"  # TYPE YOUR ANSWER HERE "a", "b", "c", "d" or "e"
    return answer


def question3_6() -> str:
    """
    (Short answer question):
    Based on your answer to question3_5(), briefly  explain why a decay strategy based on an exploration fraction
    parameter (such as in the linear decay strategy you implemented) may be more generally applicable across
    different environments  than a decay strategy based on a decay rate parameter (such as in the exponential decay
    strategy you implemented).
    return: answer (str): your answer as a string (100 words max)
    """
    answer = "A decay strategy based on an exploration fraction is often more generally applicable because it scales with the total training duration. It decays epsilon over a fixed fraction of the overall timesteps, ensuring consistent behavior regardless of the environment’s length of training. In contrast, an exponential decay strategy uses a fixed decay rate that might be too rapid or too slow depending on the number of updates, making it less flexible across different tasks. Thus, using an exploration fraction adapts better to varying training conditions."  # TYPE YOUR ANSWER HERE (100 words max)
    return answer


def question3_7() -> str:
    """
    (Short answer question):
    In DQN, explain why the loss is not behaving as in typical supervised learning approaches
    (where we usually see a fairly steady decrease of the loss throughout training)
    return: answer (str): your answer as a string (150 words max)
    """
    answer = "In DQN, the loss does not steadily decrease as in supervised learning because the targets continuously change. Unlike in supervised tasks, where fixed labels guide training, in DQN the targets depend on the network’s evolving estimates and rewards from the environment. As the agent learns and its policy improves, the target values shift, creating a moving target problem. Additionally, experience replay introduces high variance since samples come from different time steps. Moreover, bootstrapping from the target network adds further instability and causes significant oscillations. Overall, the non-stationary nature of reinforcement learning prevents the loss from exhibiting a smooth decline seen in supervised learning. This dynamic target and high variance make DQN training unstable."  # TYPE YOUR ANSWER HERE (150 words max)
    return answer


def question3_8() -> str:
    """
    (Short answer question):
    Provide an explanation for the spikes which can be observed at regular intervals throughout
    the DQN training process.
    return: answer (str): your answer as a string (100 words max)
    """
    answer = "During training, the DQN agent updates its target network. When this update occurs, the network’s Q-values can shift, leading to a sudden mismatch between the primary network’s predictions and the newly updated targets. This mismatch inflates the Temporal-Difference errors, causing noticeable spikes in the loss. Additionally, as the agent’s policy evolves, new transitions with large rewards or unexpected states can also cause abrupt changes in the target values. Hence, these factors produce the recurring spikes observed at regular intervals in the DQN loss."  # TYPE YOUR ANSWER HERE (100 words max)
    return answer


############################################################################################################
# Question 5
############################################################################################################

def question5_1() -> str:
    """
    (Short answer question):
    Provide a short description (200 words max) describing your hyperparameter turning and scheduling process to get
    the best performance of your agents
    return: answer (str): your answer as a string (200 words max)
    """
    answer = "For Question 5, I implemented several enhancements to maximize DDPG performance on the Racetrack environment, achieving best results with configuration #6 (critic_hidden_size:[512, 256], policy_hidden_size:[128, 128], tau:0.1) which scored 374.86 ± 52.78. My improvements focused on three critical areas. First, I developed an adaptive noise scheduling system with exploration bursts, starting with high exploration noise (0.8) that gradually decreased while occasionally spiking to help escape local optima. Second, I modified the neural network architecture, finding that a larger critic network improved value estimation while a more modest policy network maintained training stability. The higher tau value of 0.1 enabled faster target network updates, which proved beneficial in this environment. Third, I implemented custom weight initialization using orthogonal initialization with different gain values (1.0 for critic, 0.1 for actor). These modifications addressed the core challenges in continuous control: maintaining effective exploration-exploitation balance, maximizing learning efficiency from each experience, and ensuring training stability. This approach significantly enhanced performance without changing the fundamental DDPG algorithm, demonstrating practical applications of advanced reinforcement learning techniques."  # TYPE YOUR ANSWER HERE (200 words max)
    return answer
