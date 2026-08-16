import numpy as np
from typing import List, Optional, Dict, Tuple
global total_health
# =========================================================
# ===============   ENVIRONMENT (Poisson)   ===============
# =========================================================
health_copy = None  # global variable to store health copy for debugging
class PoissonDoorsEnv:
    """
    This creates a Poisson environment. There are K doors and each has an associated mean.
    In each step you pick an arm i. Damage to a door is drawn from its corresponding
    Poisson Distribution. Initial health of each door is H0 and decreases by damage in each step.
    Game ends when any door's health < 0.
    """
    def __init__(self, mus: List[float], H0: int = 100, rng: Optional[np.random.Generator] = None):
        self.mus = np.array(mus, dtype=float)
        assert np.all(self.mus > 0), "Poisson means must be > 0"
        global total_health
        self.K = len(mus)
        self.H0 = H0
        total_health = H0
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def reset(self):
        self.health = np.full(self.K, self.H0, dtype=float)
        global health_copy
        health_copy = self.health.copy()  # store initial health for debugging
        self.t = 0
        return self.health.copy()

    def step(self, arm: int) -> Tuple[float, bool, Dict]:
        global health_copy
        global total_health
        reward = float(self.rng.poisson(self.mus[arm]))
        self.health[arm] -= reward
        health_copy = self.health.copy()  # update health copy for debugging
        self.t += 1
        done = np.any(self.health < 0.0)
        return reward, done, {"reward": reward, "health": self.health.copy(), "t": self.t}


# =========================================================
# =====================   POLICIES   ======================
# =========================================================

class Policy:
    """
    Base Policy interface.
    - Implement select_arm(self, t) to return an int in [0, K-1] to choose an arm.
    - Optionally override update(...) for custom learning.
    """
    def __init__(self, K: int, rng: Optional[np.random.Generator] = None):
        self.K = K
        self.rng = rng if rng is not None else np.random.default_rng()
        self.counts = np.zeros(K, dtype=int)
        self.sums   = np.zeros(K, dtype=float)

    def reset_stats(self):
        self.counts[:] = 0
        self.sums[:]   = 0.0

    def update(self, arm: int, reward: float):
        self.counts[arm] += 1
        self.sums[arm]   += reward

    @property
    def means(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sums / np.maximum(self.counts, 1)

    def select_arm(self, t: int) -> int:
        raise NotImplementedError

## TASK 2: Make changes here to implement your policy ###
class StudentPolicy(Policy):
    """
    Implement your own algorithm here.
    Replace select_arm with your strategy.
    Currently it has a simple implementation of the epsilon greedy strategy.
    Change this to implement your algorithm for the problem.
    """
    def __init__(self, K: int, rng: Optional[np.random.Generator] = None):
        self.samples = np.zeros(K)
        self.eps=0.00
        super().__init__(K, rng)

    def scale_to_unit(arr):
        min_val = np.min(arr)
        max_val = np.max(arr)
        if max_val > min_val:
            return (arr - min_val) / (max_val - min_val)
        else:
            return np.zeros_like(arr)
    def select_arm(self, t: int) -> int:
        import statistics
        global total_health
        global health_copy
        if self.K<0:
            for k in range(self.K):
                if self.counts[k] <= 1:
                    return k
        else:
            for k in range(self.K):
                if self.counts[k] == 0:
                    return k
        self.samples = np.zeros(self.K)
        means = self.means


        # # n/lambda method
        sorted_health = sorted(health_copy)
        sorted_means = sorted(means)
        mean_health = statistics.mean(health_copy)
        mean_means = statistics.mean(means)
        dev_health = np.log(1+abs(mean_health - sorted_health[0]))
        dev_means = np.log(1+abs(sorted_means[-1] - mean_means))


        for k in range(self.K):
            self.samples[k] = ((((health_copy[k] / total_health )**dev_health)/(( means[k] / 3)**dev_means))) if means[k] > 0 else float('inf')
            # if t<=25:
            #     print(health_copy)
        # # # self.samples = StudentPolicy.scale_to_unit(self.samples)
        if self.rng.random() < self.eps:
            return int(np.argmin(self.counts))
        else:
            return int(np.argmin(self.samples))


    def update(self, arm: int, reward: float):
        super().update(arm, reward)

