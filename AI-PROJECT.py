import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

env = gym.make("CartPole-v1")

# Neural Network (4 → 8 → 1) with bias
def init_weights():
    return {
        "W1": np.random.randn(4, 8),
        "b1": np.random.randn(8),      # hidden bias
        "W2": np.random.randn(8, 1),
        "b2": np.random.randn(1)       # output bias
    }

def forward(state, weights):
    z1 = np.dot(state, weights["W1"]) + weights["b1"]
    a1 = np.tanh(z1)
    z2 = np.dot(a1, weights["W2"]) + weights["b2"]
    return 1 if z2 > 0 else 0

# Fitness
def evaluate(weights):
    total_reward = 0
    state, _ = env.reset()

    for _ in range(500):
        action = forward(state, weights)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break   

    return total_reward

# Genetic operators
def mutate(weights, rate=0.05):
    new_weights = {}
    for k in weights:
        new_weights[k] = weights[k] + np.random.randn(*weights[k].shape) * rate
    return new_weights

def crossover(w1, w2):
    child = {}
    for k in w1:
        mask = np.random.rand(*w1[k].shape) > 0.5
        child[k] = np.where(mask, w1[k], w2[k])
    return child

# Hyperparameters
population_size = 30
generations = 40
elite_size = 5

# Init population
population = [init_weights() for _ in range(population_size)]

best_rewards = []
avg_rewards = []

for gen in range(generations):
    scores = [(evaluate(w), w) for w in population]
    scores.sort(reverse=True, key=lambda x: x[0])

    best = scores[0][0]
    avg = np.mean([s for s, _ in scores])

    best_rewards.append(best)
    avg_rewards.append(avg)

    print(f"Gen {gen}: Best = {best}, Avg = {avg:.2f}")

    # Selection
    elites = [w for _, w in scores[:elite_size]]

    # New population
    new_population = elites.copy()

    while len(new_population) < population_size:
        p1 = elites[np.random.randint(elite_size)]
        p2 = elites[np.random.randint(elite_size)]
        child = crossover(p1, p2)
        child = mutate(child, rate=0.1)
        new_population.append(child)

    population = new_population

# Plot
plt.plot(best_rewards, label="Best Reward")
plt.plot(avg_rewards, label="Average Reward")
plt.xlabel("Generation")
plt.ylabel("Reward")
plt.title("Improved Neuroevolution")
plt.legend()
plt.show()