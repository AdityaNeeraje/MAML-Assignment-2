import numpy as np
from  matplotlib import pyplot as plt

n=1000
mu_values=np.linspace(0, 1-1/n, n)
mean_mu=np.mean(mu_values)
print(mu_values)

def return_value(action):
    return np.random.binomial(1, mu_values[action])

horizon=10000*n
def epsilon_greedy(n, horizon, epsilon=0.1):
    means=np.zeros(n)
    counts=np.zeros(n)
    rewards=[]
    for arm in range(n):
        means[arm]=return_value(arm)
        rewards.append(means[arm])
        counts[arm]=1
    for t in range(n, horizon):
        if np.random.rand()<epsilon:
            chosen_arm=np.random.choice(n)
        else:
            chosen_arm=np.argmax(means)
        reward=return_value(chosen_arm)
        rewards.append(reward)
        counts[chosen_arm]+=1
        means[chosen_arm]+=(reward-means[chosen_arm])/counts[chosen_arm]
    return rewards

def upper_confidence_bound(n, horizon):
    means=np.zeros(n)
    counts=np.zeros(n)
    rewards=[]
    for arm in range(n):
        means[arm]=return_value(arm)
        rewards.append(means[arm])
        counts[arm]=1
    for t in range(n, horizon):
        ucb_values=means + np.sqrt(2*np.log(t)/counts)
        chosen_arm=np.argmax(ucb_values)
        reward=return_value(chosen_arm)
        rewards.append(reward)
        counts[chosen_arm]+=1
        means[chosen_arm]+=(reward-means[chosen_arm])/counts[chosen_arm]
    return rewards

max_reward=np.max(mu_values)


ucb_rewards=np.array(upper_confidence_bound(n, horizon))
optimal_rewards=np.array([return_value(np.argmax(mu_values)) for _ in range(horizon)])
cum_regret=np.cumsum(optimal_rewards-ucb_rewards)
epsilon_rewards1=np.array(epsilon_greedy(n, horizon, epsilon=0.1))
# epsilon_rewards1=np.ones(horizon)*mean_mu*0.1+max_reward*0.9
cum_regret1=np.cumsum(optimal_rewards-epsilon_rewards1)
epsilon_rewards2=np.array(epsilon_greedy(n, horizon, epsilon=0.05))
# epsilon_rewards2=np.ones(horizon)*mean_mu*0.01+max_reward*0.99
cum_regret2=np.cumsum(optimal_rewards-epsilon_rewards2)
time_array=np.log(np.arange(1, horizon+1))*sum([2/(max_reward-mu) for mu in mu_values if mu<max_reward])
plt.plot(cum_regret1, label="Epsilon-Greedy (epsilon=0.1)")
plt.plot(cum_regret2, label="Epsilon-Greedy (epsilon=0.05)")
plt.plot(cum_regret, label="UCB")
# plt.plot(time_array, label="Logarithmic Bound")
plt.legend()
# plt.plot(cum_regret)
plt.xlabel("Time")
plt.ylabel("Cumulative Regret")
# plt.title("Cumulative Regret vs Time for UCB")
plt.savefig("ucb_regret.png")    
    