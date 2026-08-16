#!/usr/bin/env python3

import argparse
import numpy as np
import sys

class MDP:
    def __init__(self, filepath):
        self.num_states = 0
        self.num_actions = 0
        self.end_states = []
        self.transitions = {}
        self.mdp_type = ""
        self.gamma = 0.0
        
        self._parse_mdp_file(filepath)
    
    def _parse_mdp_file(self, filepath):
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                
                if parts[0] == 'numStates':
                    self.num_states = int(parts[1])
                
                elif parts[0] == 'numActions':
                    self.num_actions = int(parts[1])
                
                elif parts[0] == 'end':
                    if len(parts) > 1:
                        self.end_states = [int(x) for x in parts[1:] if x != '-1']
                    else:
                        self.end_states = []
                
                elif parts[0] == 'transition':
                    s1 = int(parts[1])
                    action = int(parts[2])
                    s2 = int(parts[3])
                    reward = float(parts[4])
                    prob = float(parts[5])
                    
                    if (s1, action) not in self.transitions:
                        self.transitions[(s1, action)] = []
                    self.transitions[(s1, action)].append((s2, reward, prob))
                
                elif parts[0] == 'mdptype':
                    self.mdp_type = parts[1]
                
                elif parts[0] == 'discount':
                    self.gamma = float(parts[1])
    
    def solve_hpi(self):
        policy = np.zeros(self.num_states, dtype=int)
        
        iteration = 0
        max_iterations = 1000
        
        while iteration < max_iterations:
            V = self._policy_evaluation(policy)
            
            policy_stable = True
            new_policy = policy.copy()
            
            for s in range(self.num_states):
                old_action = policy[s]
                
                q_values = np.zeros(self.num_actions)
                for a in range(self.num_actions):
                    q_values[a] = self._compute_q_value(s, a, V)
                
                best_action = np.argmax(q_values)
                best_value = q_values[best_action]
                old_value = q_values[old_action]
                
                if best_value > old_value + 1e-9:
                    new_policy[s] = best_action
                    policy_stable = False
            
            policy = new_policy
            
            if policy_stable:
                break
            
            iteration += 1
        
        V = self._policy_evaluation(policy)
        
        return V, policy
    
    def _policy_evaluation(self, policy):
        A = np.eye(self.num_states)
        b = np.zeros(self.num_states)
        
        for s in range(self.num_states):
            action = policy[s]
            
            if (s, action) in self.transitions:
                for (s_next, reward, prob) in self.transitions[(s, action)]:
                    A[s][s_next] -= self.gamma * prob
                    b[s] += prob * reward
        
        V = np.linalg.solve(A, b)
        
        return V
    
    def _compute_q_value(self, state, action, V):
        q_value = 0.0
        
        if (state, action) in self.transitions:
            for (s_next, reward, prob) in self.transitions[(state, action)]:
                q_value += prob * (reward + self.gamma * V[s_next])
        
        return q_value
    
    def solve_lp(self):
        try:
            from pulp import LpProblem, LpMinimize, LpVariable, lpSum, LpStatus, PULP_CBC_CMD
        except ImportError:
            print("Error: PuLP library not found. Please install it using: pip install pulp", file=sys.stderr)
            sys.exit(1)
        
        prob = LpProblem("MDP_Solver", LpMinimize)
        
        V_vars = [LpVariable(f"V_{s}", lowBound=None) for s in range(self.num_states)]
        
        prob += lpSum(V_vars)
        
        for s in range(self.num_states):
            for a in range(self.num_actions):
                expected_reward = 0.0
                expected_future_value = 0
                
                if (s, a) in self.transitions:
                    for (s_next, reward, prob_trans) in self.transitions[(s, a)]:
                        expected_reward += prob_trans * reward
                        expected_future_value += prob_trans * V_vars[s_next]
                
                prob += V_vars[s] >= expected_reward + self.gamma * expected_future_value
        
        prob.solve(PULP_CBC_CMD(msg=0))
        
        if LpStatus[prob.status] != 'Optimal':
            print(f"Warning: LP solver status: {LpStatus[prob.status]}", file=sys.stderr)
        
        V = np.array([V_vars[s].varValue for s in range(self.num_states)])
        
        policy = np.zeros(self.num_states, dtype=int)
        
        for s in range(self.num_states):
            best_action = 0
            best_value = float('-inf')
            
            for a in range(self.num_actions):
                q_value = self._compute_q_value(s, a, V)
                if q_value > best_value:
                    best_value = q_value
                    best_action = a
            
            policy[s] = best_action
        
        return V, policy
    
    def evaluate_policy(self, policy_file):
        policy = []
        with open(policy_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    policy.append(int(line))
        
        policy = np.array(policy, dtype=int)
        
        V = self._policy_evaluation(policy)
        
        return V, policy


def main():
    parser = argparse.ArgumentParser(description='MDP Planner')
    parser.add_argument('--mdp', type=str, required=True)
    parser.add_argument('--algorithm', type=str, default='lp', 
                        choices=['hpi', 'lp'])
    parser.add_argument('--policy', type=str, default=None)
    
    args = parser.parse_args()
    
    mdp = MDP(args.mdp)
    
    if args.policy:
        V, policy = mdp.evaluate_policy(args.policy)
    else:
        if args.algorithm == 'hpi':
            V, policy = mdp.solve_hpi()
        elif args.algorithm == 'lp':
            V, policy = mdp.solve_lp()
        else:
            V, policy = mdp.solve_lp()
    
    for s in range(mdp.num_states):
        print(f"{V[s]:.6f}\t{policy[s]}")


if __name__ == "__main__":
    main()
