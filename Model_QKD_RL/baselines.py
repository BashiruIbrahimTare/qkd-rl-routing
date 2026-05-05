"""
baselines.py
------------
Classical QKD routing baselines to benchmark against the RL agent.

  1. ShortestPathAgent  – always picks the fewest-hop route
  2. WidestPathAgent    – picks the route maximising minimum per-link SKR
  3. RandomAgent        – random route selection (lower bound)
  4. QBERAdaptiveAgent  – greedy: pick route with minimum max-QBER

These are evaluated in train.py alongside the PPO agent.
"""

import numpy as np
from qkd_env import QKDNetworkEnv


class ShortestPathAgent:
    """Always selects route index 0 (fewest hops, by Yen's ordering)."""
    def __init__(self, env: QKDNetworkEnv):
        self.env = env

    def predict(self, obs: np.ndarray) -> int:
        return 0   # route 0 = shortest path


class WidestPathAgent:
    """
    Picks the route whose bottleneck SKR (minimum per-link SKR) is highest.
    Reads SKR values directly from the environment for evaluation purposes.
    """
    def __init__(self, env: QKDNetworkEnv):
        self.env = env

    def predict(self, obs: np.ndarray) -> int:
        routes  = self.env._routes
        best_a  = 0
        best_skr = -1.0

        for a, route in enumerate(routes):
            bottleneck = float("inf")
            for k in range(len(route) - 1):
                u, v = route[k], route[k + 1]
                bottleneck = min(bottleneck, self.env.skr[u, v])
            if bottleneck == float("inf"):
                bottleneck = 0.0
            if bottleneck > best_skr:
                best_skr = bottleneck
                best_a   = a

        return best_a


class QBERAdaptiveAgent:
    """
    Picks the route with the minimum maximum per-link QBER.
    Security-aware greedy heuristic.
    """
    def __init__(self, env: QKDNetworkEnv):
        self.env = env

    def predict(self, obs: np.ndarray) -> int:
        routes   = self.env._routes
        best_a   = 0
        best_qber = float("inf")

        for a, route in enumerate(routes):
            max_qber = 0.0
            for k in range(len(route) - 1):
                u, v = route[k], route[k + 1]
                max_qber = max(max_qber, self.env.qber[u, v])
            if max_qber < best_qber:
                best_qber = max_qber
                best_a    = a

        return best_a


class RandomAgent:
    """Random route selection — lower-bound baseline."""
    def __init__(self, env: QKDNetworkEnv):
        self.env = env
        self.rng = np.random.default_rng(0)

    def predict(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, self.env.k_routes))


def evaluate_agent(agent, env: QKDNetworkEnv, n_episodes: int = 30) -> dict:
    """
    Run agent for n_episodes and return aggregate statistics.

    Returns
    -------
    dict with keys: mean_reward, std_reward, mean_qber, mean_skr_norm,
                    qber_violation_rate, mean_hops
    """
    rewards, qbers, skrs, hops, violations = [], [], [], [], []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            action = agent.predict(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward  += reward
            qbers.append(info["path_qber"])
            skrs.append(info["skr_norm"])
            hops.append(info["hops"])
            violations.append(1 if info["path_qber"] >= 0.11 else 0)

        rewards.append(ep_reward)

    return {
        "mean_reward":         round(float(np.mean(rewards)), 3),
        "std_reward":          round(float(np.std(rewards)),  3),
        "mean_qber":           round(float(np.mean(qbers)),   4),
        "mean_skr_norm":       round(float(np.mean(skrs)),    4),
        "qber_violation_rate": round(float(np.mean(violations)), 4),
        "mean_hops":           round(float(np.mean(hops)),    2),
    }
