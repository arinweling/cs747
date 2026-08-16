"""
Task 3: Optimized KL-UCB Implementation

This file implements both standard and optimized KL-UCB algorithms for multi-armed bandits.
The optimized version aims to reduce computational overhead while maintaining good regret performance.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Base Algorithm Class ------------------

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# ------------------ KL-UCB utilities ------------------
## You can define other helper functions here if needed

# ------------------ Optimized KL-UCB Algorithm ------------------

class KL_UCB_Optimized(Algorithm):
    """
    Optimized KL-UCB algorithm that reduces computation while maintaining identical regret.
    This implements a batched KL-UCB with exponential+binary search for safe pulls of the current best arm.
    """
    ## You can define other functions also in the class if needed
    
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
        self.num_pulls = 0
        self.klucb_values = np.ones(num_arms)
        self.batch_size = 8  # Update KL-UCB values every 10 pulls
        self.binary_search_steps = 50  # Number of steps for binary search in KL-UCB calculation
        self.c_var = -1.5  # Constant c in KL-UCB formula
        self.h_l_diff=1e-4
        #END EDITING HERE
    def calc_klucb(self):

        t = self.num_pulls
        c = self.c_var
        for k in range(self.num_arms):
            if self.counts[k] > 0:
                emp_mean = self.values[k]
                bonus = (math.log(max(t, 1)) + c * math.log((math.log(max(t, 1+1e-12))))) / self.counts[k]
                lo, hi = emp_mean, 1.0
                for _ in range(self.binary_search_steps):
                    mid = 0.5 * (lo + hi)
                    p = min(max(emp_mean, 1e-12), 1 - 1e-12)
                    q = min(max(mid, 1e-12), 1 - 1e-12)
                    kl = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
                    if kl > bonus:
                        hi = mid
                    else:
                        lo = mid
                    if hi - lo < self.h_l_diff:
                        break
                self.klucb_values[k] = 0.5 * (lo + hi)
    def give_pull(self):
        #START EDITING HERE
        self.num_pulls += 1
        return int(np.argmax(self.klucb_values))
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = (((n - 1) / n) * value + (1 / n) * reward)
        self.values[arm_index] = new_value

        if self.num_pulls % self.batch_size == 0:  # Update KL-UCB values every 10 pulls
            self.calc_klucb()
        #END EDITING HERE

# ------------------ Bonus KL-UCB Algorithm (Optional - 1 bonus mark) ------------------

class KL_UCB_Bonus(Algorithm):
    """
    BONUS ALGORITHM (Optional - 1 bonus mark)
    
    This algorithm must produce EXACTLY IDENTICAL regret trajectories to KL_UCB_Standard
    while achieving significant speedup. Students implementing this will earn 1 bonus mark.
    
    Requirements for bonus:
    - Must produce identical regret trajectories (checked with strict tolerance)
    - Must achieve specified speedup thresholds on bonus testcases
    - Must include detailed explanation in report
    """
    # You can define other functions also in the class if needed

    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # can initialize member variables here
        #START EDITING HERE
        #END EDITING HERE
    
    def give_pull(self):
        #START EDITING HERE
        pass
        #END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        #START EDITING HERE
        pass
        #END EDITING HERE
