import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import logging
import wandb
import os
from time import time

# Set WandB API key (replace with your own if needed)
os.environ["WANDB_API_KEY"] = "48952c3367532c5bfc6daca63d282ce4b0d7a0e6"

# Configure logging
logging.basicConfig(
    filename=f'taxi_rl_{int(time())}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.info("Starting Hierarchical Reinforcement Learning Assignment for Taxi-v3")

# Initialize environment
env = gym.make('Taxi-v3')
n_states = env.observation_space.n  # 500
n_actions = env.action_space.n     # 6
n_options = 4                      # Options to R, G, Y, B

# Decode state for logging and options
def decode_state(state):
    taxi_row, taxi_col, pass_loc, dest_idx = env.get_wrapper_attr('decode')(state)
    return taxi_row, taxi_col, pass_loc, dest_idx

# Define options
def get_option_action(state, option):
    taxi_row, taxi_col, pass_loc, dest_idx = decode_state(state)
    target_locs = [(0, 0), (0, 4), (4, 0), (4, 4)]  # R, G, Y, B
    target_row, target_col = target_locs[option]
    
    if (taxi_row, taxi_col) == (target_row, target_col):
        return None  # Terminate if at target
    elif taxi_row < target_row:
        return 0  # South
    elif taxi_row > target_row:
        return 1  # North
    elif taxi_col < target_col:
        return 2  # East
    elif taxi_col > target_col:
        return 3  # West
    return None

# Epsilon-greedy with decay
def epsilon_greedy(q_table, state, epsilon, n_choices):
    if np.random.random() < epsilon:
        return np.random.randint(n_choices)
    return np.argmax(q_table[state])

# SMDP Q-Learning
def smdp_q_learning(config):
    q_smdp = np.zeros((n_states, n_options))
    rewards = []
    alpha = config['option_alpha']
    epsilon = config['option_epsilon_initial']
    epsilon_decay = config['option_epsilon_decay']
    gamma = config['gamma']
    episodes = int(config['episodes'])
    max_steps = int(config['max_steps'])
    
    for episode in range(episodes):
        state = env.reset()[0]
        total_reward = 0
        steps = 0
        
        while steps < max_steps:
            option = epsilon_greedy(q_smdp, state, epsilon, n_options)
            option_reward = 0
            option_steps = 0
            next_state = state
            
            while option_steps < max_steps:
                action = get_option_action(next_state, option)
                if action is None:
                    break
                next_state, reward, done, truncated, _ = env.step(action)
                option_reward += reward
                option_steps += 1
                steps += 1
                if done or truncated:
                    break
            
            q_smdp[state, option] += alpha * (
                option_reward + gamma ** option_steps * np.max(q_smdp[next_state]) - q_smdp[state, option]
            )
            total_reward += option_reward
            state = next_state
            if done or truncated:
                break
        
        epsilon = max(epsilon * epsilon_decay, 0.01)  # Decay epsilon
        rewards.append(total_reward)
        wandb.log({"episode": episode + 1, "total_reward_smdp": total_reward})
    
    avg_reward = np.mean(rewards[-100:])
    wandb.log({"average_reward": avg_reward})
    return q_smdp, rewards

# Intra-option Q-Learning (Corrected)
def intra_option_q_learning(config):
    q_intra = np.zeros((n_states, n_actions + n_options))
    rewards = []
    alpha = config['option_alpha']
    epsilon = config['option_epsilon_initial']
    epsilon_decay = config['option_epsilon_decay']
    gamma = config['gamma']
    episodes = int(config['episodes'])
    max_steps = int(config['max_steps'])
    
    for episode in range(episodes):
        state = env.reset()[0]
        total_reward = 0
        steps = 0
        
        while steps < max_steps:
            choice = epsilon_greedy(q_intra, state, epsilon, n_actions + n_options)
            
            if choice < n_actions:  # Primitive action
                next_state, reward, done, truncated, _ = env.step(choice)
                q_intra[state, choice] += alpha * (
                    reward + gamma * np.max(q_intra[next_state]) - q_intra[state, choice]
                ) if not (done or truncated) else alpha * (reward - q_intra[state, choice])
                total_reward += reward
                state = next_state
                steps += 1
            else:  # Option
                option = choice - n_actions
                option_steps_count = 0
                next_state = state
                
                while option_steps_count < max_steps:
                    action = get_option_action(next_state, option)
                    if action is None:
                        break
                    next_state, reward, done, truncated, _ = env.step(action)
                    # Corrected intra-option update
                    if get_option_action(next_state, option) is None or done or truncated:
                        q_intra[state, choice] += alpha * (
                            reward + gamma * np.max(q_intra[next_state]) - q_intra[state, choice]
                        ) if not (done or truncated) else alpha * (reward - q_intra[state, choice])
                    else:
                        q_intra[state, choice] += alpha * (
                            reward + gamma * q_intra[next_state, choice] - q_intra[state, choice]
                        )
                    total_reward += reward
                    state = next_state
                    option_steps_count += 1
                    steps += 1
                    if done or truncated:
                        break
            
            if done or truncated:
                break
        
        epsilon = max(epsilon * epsilon_decay, 0.01)
        rewards.append(total_reward)
        wandb.log({"episode": episode + 1, "total_reward_intra": total_reward})
    
    avg_reward = np.mean(rewards[-100:])
    wandb.log({"average_reward": avg_reward})
    return q_intra, rewards

# Visualization and Analysis
def visualize_and_analyze(q_smdp, q_intra, smdp_rewards, intra_rewards):
    # Reward curves
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, len(smdp_rewards) + 1), smdp_rewards, label='SMDP Q-Learning')
    plt.plot(range(1, len(intra_rewards) + 1), intra_rewards, label='Intra-option Q-Learning')
    plt.title('Total Reward per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig('total_rewards.png')
    plt.close()
    
    # Q-value heatmaps
    plt.figure(figsize=(10, 8))
    plt.imshow(q_smdp, cmap='viridis', aspect='auto')
    plt.colorbar(label='Q-value')
    plt.title('SMDP Q-Learning Q-values')
    plt.xlabel('Option')
    plt.ylabel('State')
    plt.savefig('smdp_q_values.png')
    plt.close()
    
    plt.figure(figsize=(10, 8))
    plt.imshow(q_intra[:, :n_options + n_actions], cmap='viridis', aspect='auto')
    plt.colorbar(label='Q-value')
    plt.title('Intra-option Q-Learning Q-values')
    plt.xlabel('Action/Option')
    plt.ylabel('State')
    plt.savefig('intra_q_values.png')
    plt.close()
    
    # Policy analysis
    with open('policy_analysis.txt', 'w') as f:
        f.write("SMDP Q-Learning Policy Analysis:\n")
        smdp_policy = np.argmax(q_smdp, axis=1)
        for state in range(min(10, n_states)):  # Sample first 10 states
            tr, tc, pl, di = decode_state(state)
            option = smdp_policy[state]
            f.write(f"State {state} (Taxi: ({tr},{tc}), Pass: {pl}, Dest: {di}): Option {option} (Move to {['R', 'G', 'Y', 'B'][option]})\n")
        f.write("\nReasoning: SMDP learns to select options that maximize cumulative reward over multiple steps, favoring direct navigation to key locations.\n")
        
        f.write("\nIntra-option Q-Learning Policy Analysis:\n")
        intra_policy = np.argmax(q_intra, axis=1)
        for state in range(min(10, n_states)):
            tr, tc, pl, di = decode_state(state)
            choice = intra_policy[state]
            action = f"Primitive {choice}" if choice < n_actions else f"Option {choice - n_actions}"
            f.write(f"State {state} (Taxi: ({tr},{tc}), Pass: {pl}, Dest: {di}): {action}\n")
        f.write("\nReasoning: Intra-option updates Q-values at each step, allowing flexible switching between actions and options, potentially learning faster.\n")
        
        f.write("\nComparison:\n")
        smdp_avg = np.mean(smdp_rewards[-100:])
        intra_avg = np.mean(intra_rewards[-100:])
        f.write(f"SMDP Avg Reward (last 100): {smdp_avg:.2f}\n")
        f.write(f"Intra-option Avg Reward (last 100): {intra_avg:.2f}\n")
        f.write("Intra-option often improves over SMDP due to more frequent updates, enabling quicker adaptation to the environment.\n")

# Sweep configuration
sweep_config = {
    'method': 'random',
    'metric': {'name': 'average_reward', 'goal': 'maximize'},
    'parameters': {
        'gamma': {'value': 0.9},
        'episodes': {'distribution': 'q_uniform', 'min': 5000, 'max': 15000, 'q': 500},
        'max_steps': {'distribution': 'q_uniform', 'min': 400, 'max': 600, 'q': 50},
        'algorithm': {'values': ['smdp_q_learning', 'intra_option_q_learning']},
        'option_alpha': {'distribution': 'uniform', 'min': 0.05, 'max': 0.3},
        'option_epsilon_initial': {'distribution': 'uniform', 'min': 0.1, 'max': 0.5},
        'option_epsilon_decay': {'distribution': 'uniform', 'min': 0.99, 'max': 0.999}
    }
}

# Training function for sweep
def train():
    run = wandb.init()
    config = wandb.config
    
    if config.algorithm == 'smdp_q_learning':
        q_smdp, smdp_rewards = smdp_q_learning(config)
        q_intra, intra_rewards = None, None
    else:  # intra_option_q_learning
        q_intra, intra_rewards = intra_option_q_learning(config)
        q_smdp, smdp_rewards = None, None
    
    run.finish()
    return q_smdp, smdp_rewards, q_intra, intra_rewards

# Main execution
if __name__ == "__main__":
    wandb.login()
    sweep_id = wandb.sweep(sweep_config, project="taxi_rl_sweep2")
    best_smdp_reward = float('-inf')
    best_intra_reward = float('-inf')
    best_smdp_results = None
    best_intra_results = None
    
    def sweep_wrapper():
        global best_smdp_reward, best_intra_reward, best_smdp_results, best_intra_results
        q_smdp, smdp_rewards, q_intra, intra_rewards = train()
        if smdp_rewards:
            avg = np.mean(smdp_rewards[-100:])
            if avg > best_smdp_reward:
                best_smdp_reward = avg
                best_smdp_results = (q_smdp, smdp_rewards)
        if intra_rewards:
            avg = np.mean(intra_rewards[-100:])
            if avg > best_intra_reward:
                best_intra_reward = avg
                best_intra_results = (q_intra, intra_rewards)
    
    wandb.agent(sweep_id, function=sweep_wrapper, count=70)  # Adjust count as needed
    
    # Analyze best runs
    if best_smdp_results and best_intra_results:
        q_smdp, smdp_rewards = best_smdp_results
        q_intra, intra_rewards = best_intra_results
        visualize_and_analyze(q_smdp, q_intra, smdp_rewards, intra_rewards)
        logging.info("Training completed with best configurations.")