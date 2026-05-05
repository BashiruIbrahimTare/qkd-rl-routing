"""
train.py
--------
PPO training loop for adaptive QKD routing.

Usage:
    python train.py

Outputs (saved to ./results/):
    - ppo_qkd_model.zip          trained Stable-Baselines3 model
    - training_curves.png        reward / QBER / SKR learning curves
    - baseline_comparison.png    bar chart comparing all agents
    - results_summary.json       numeric results for the paper table

Dependencies:
    pip install stable-baselines3 gymnasium matplotlib numpy
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from qkd_env import QKDNetworkEnv
from baselines import (
    ShortestPathAgent, WidestPathAgent,
    QBERAdaptiveAgent, RandomAgent, evaluate_agent,
)

os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Callback: record episode metrics during training
# ─────────────────────────────────────────────────────────────────────────────

class MetricsCallback(BaseCallback):
    """Records per-episode reward, QBER, SKR from Monitor wrapper."""

    def __init__(self, eval_env: QKDNetworkEnv, eval_freq: int = 2000):
        super().__init__()
        self.eval_env   = eval_env
        self.eval_freq  = eval_freq
        self.timesteps  = []
        self.rewards    = []
        self.qbers      = []
        self.skrs       = []
        self.violations = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            r, q, s, v = self._quick_eval(n_ep=10)
            self.timesteps.append(self.num_timesteps)
            self.rewards.append(r)
            self.qbers.append(q)
            self.skrs.append(s)
            self.violations.append(v)
            print(f"  [{self.num_timesteps:>8,} steps] "
                  f"reward={r:+.3f}  QBER={q:.4f}  SKR_norm={s:.4f}  "
                  f"violation_rate={v:.3f}")
        return True

    def _quick_eval(self, n_ep: int = 10):
        rewards, qbers, skrs, viols = [], [], [], []
        for _ in range(n_ep):
            obs, _ = self.eval_env.reset()
            ep_r = 0.0
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, r, terminated, truncated, info = self.eval_env.step(action)
                done = terminated or truncated
                ep_r += r
                qbers.append(info["path_qber"])
                skrs.append(info["skr_norm"])
                viols.append(1 if info["path_qber"] >= 0.11 else 0)
            rewards.append(ep_r)
        return (np.mean(rewards), np.mean(qbers),
                np.mean(skrs),   np.mean(viols))


# ─────────────────────────────────────────────────────────────────────────────
# Curriculum training: progressively harder network conditions
# ─────────────────────────────────────────────────────────────────────────────

CURRICULUM = [
    # (n_nodes, total_timesteps, description)
    (4,  40_000,  "Phase 1 – small, stable network (4 nodes)"),
    (6,  60_000,  "Phase 2 – medium network with QBER fluctuations (6 nodes)"),
    (8, 100_000,  "Phase 3 – full network, dynamic demand (8 nodes)"),
]


def train_curriculum() -> tuple:
    """
    Train PPO agent through curriculum phases.
    Each phase loads the model from the previous phase (transfer learning).
    Returns: (trained model, callback with metrics, eval_env)
    """
    model    = None
    callback = None

    all_timesteps  = []
    all_rewards    = []
    all_qbers      = []
    all_skrs       = []
    all_violations = []
    ts_offset      = 0

    for phase, (n_nodes, n_steps, desc) in enumerate(CURRICULUM):
        print(f"\n{'='*60}")
        print(f"  {desc}")
        print(f"{'='*60}")

        # Create fresh envs for this curriculum phase
        train_env = make_vec_env(
            lambda nn=n_nodes: Monitor(QKDNetworkEnv(n_nodes=nn, seed=phase)),
            n_envs=2,
        )
        eval_env = QKDNetworkEnv(n_nodes=n_nodes, seed=99 + phase)

        cb = MetricsCallback(eval_env=eval_env, eval_freq=2000)

        if model is None:
            # Phase 1: create fresh PPO model
            model = PPO(
                policy           = "MlpPolicy",
                env              = train_env,
                learning_rate    = 3e-4,
                n_steps          = 512,
                batch_size       = 64,
                n_epochs         = 10,
                gamma            = 0.99,
                gae_lambda       = 0.95,
                clip_range       = 0.2,
                ent_coef         = 0.01,
                vf_coef          = 0.5,
                max_grad_norm    = 0.5,
                policy_kwargs    = dict(net_arch=[128, 128]),
                verbose          = 0,
            )
        else:
            # Later phases: transfer weights, swap environment
            model.set_env(train_env)

        model.learn(total_timesteps=n_steps, callback=cb, reset_num_timesteps=(phase == 0))

        # Collect metrics with phase offset for continuous x-axis
        for i, ts in enumerate(cb.timesteps):
            all_timesteps.append(ts + ts_offset)
            all_rewards.append(cb.rewards[i])
            all_qbers.append(cb.qbers[i])
            all_skrs.append(cb.skrs[i])
            all_violations.append(cb.violations[i])

        ts_offset += n_steps
        callback   = cb   # keep last phase's callback for eval_env

    # Save model
    model.save("results/ppo_qkd_model")
    print("\n✓ Model saved to results/ppo_qkd_model.zip")

    # Package metrics
    metrics = {
        "timesteps":  all_timesteps,
        "rewards":    all_rewards,
        "qbers":      all_qbers,
        "skrs":       all_skrs,
        "violations": all_violations,
    }
    return model, metrics, eval_env


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {
    "PPO (RL agent)":     "#534AB7",
    "QBER-Adaptive":      "#0F6E56",
    "Widest-Path":        "#185FA5",
    "Shortest-Path":      "#BA7517",
    "Random":             "#993C1D",
}

def smooth(y, window=5):
    if len(y) <= window:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="same")


def plot_training_curves(metrics: dict):
    ts = metrics["timesteps"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "PPO Training Curves – Adaptive QKD Routing\n"
        "(AI-Driven Quantum-Safe Key Management)",
        fontsize=13, fontweight="bold", y=1.01
    )

    plot_cfg = [
        (axes[0, 0], metrics["rewards"],    "Episode Reward",          COLORS["PPO (RL agent)"], True),
        (axes[0, 1], metrics["qbers"],      "Mean Path QBER",          "#D85A30",                False),
        (axes[1, 0], metrics["skrs"],       "Mean SKR (normalised)",   COLORS["PPO (RL agent)"], False),
        (axes[1, 1], metrics["violations"], "QBER Violation Rate",     "#A32D2D",                False),
    ]

    phase_boundaries = [
        CURRICULUM[0][1],
        CURRICULUM[0][1] + CURRICULUM[1][1],
    ]

    for ax, data, title, color, show_zero in plot_cfg:
        y = smooth(data, window=4)
        ax.plot(ts, y, color=color, linewidth=1.8, label="PPO agent")
        ax.fill_between(ts, y, alpha=0.15, color=color)
        for pb in phase_boundaries:
            ax.axvline(pb, color="#888780", linestyle="--", linewidth=0.8, alpha=0.6)
        if show_zero:
            ax.axhline(0, color="#888780", linewidth=0.6, alpha=0.4)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Training timesteps")
        ax.set_ylabel(title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)

    # Phase labels on reward plot
    axes[0, 0].text(CURRICULUM[0][1] / 2, axes[0, 0].get_ylim()[0],
                    "Phase 1", fontsize=8, color="#5F5E5A", ha="center")
    axes[0, 0].text(CURRICULUM[0][1] + CURRICULUM[1][1] / 2, axes[0, 0].get_ylim()[0],
                    "Phase 2", fontsize=8, color="#5F5E5A", ha="center")
    axes[0, 0].text(CURRICULUM[0][1] + CURRICULUM[1][1] + CURRICULUM[2][1] / 2,
                    axes[0, 0].get_ylim()[0],
                    "Phase 3", fontsize=8, color="#5F5E5A", ha="center")

    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Training curves saved to results/training_curves.png")


def plot_baseline_comparison(results: dict):
    agents  = list(results.keys())
    metrics = ["mean_reward", "mean_skr_norm", "mean_qber", "qber_violation_rate", "mean_hops"]
    labels  = ["Mean Reward", "Mean SKR (norm.)", "Mean QBER", "Violation Rate", "Mean Hops"]

    fig, axes = plt.subplots(1, 5, figsize=(16, 5))
    fig.suptitle(
        "Agent Comparison – Adaptive QKD Routing\n"
        "(PPO vs. Classical Baselines)",
        fontsize=13, fontweight="bold"
    )

    for ax, metric, label in zip(axes, metrics, labels):
        values = [results[a][metric] for a in agents]
        colors = [COLORS.get(a, "#888780") for a in agents]
        bars   = ax.bar(range(len(agents)), values, color=colors, width=0.6, edgecolor="none")

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_title(label, fontsize=10)
        ax.set_xticks(range(len(agents)))
        ax.set_xticklabels([a.replace(" ", "\n") for a in agents], fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)

    # Highlight PPO bar with a border
    for ax in axes:
        ax.patches[0].set_linewidth(2)
        ax.patches[0].set_edgecolor(COLORS["PPO (RL agent)"])

    plt.tight_layout()
    plt.savefig("results/baseline_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ Baseline comparison saved to results/baseline_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  AI-Driven QKD Routing — PPO Training")
    print("  Paper: AI-Driven Quantum-Safe Key Management")
    print("="*60)

    # ── curriculum training ────────────────────────────────────────────────
    model, metrics, eval_env = train_curriculum()

    # ── plot training curves ───────────────────────────────────────────────
    plot_training_curves(metrics)

    # ── evaluate all agents on final environment ───────────────────────────
    final_env = QKDNetworkEnv(n_nodes=8, seed=42)

    class PPOWrapper:
        def __init__(self, m): self.model = m
        def predict(self, obs):
            a, _ = self.model.predict(obs, deterministic=True)
            return int(a)

    agents_to_eval = {
        "PPO (RL agent)":  PPOWrapper(model),
        "QBER-Adaptive":   QBERAdaptiveAgent(final_env),
        "Widest-Path":     WidestPathAgent(final_env),
        "Shortest-Path":   ShortestPathAgent(final_env),
        "Random":          RandomAgent(final_env),
    }

    print("\n── Evaluating all agents (30 episodes each) ──")
    comparison = {}
    for name, agent in agents_to_eval.items():
        res = evaluate_agent(agent, final_env, n_episodes=30)
        comparison[name] = res
        print(f"  {name:<22}: reward={res['mean_reward']:+.3f}  "
              f"QBER={res['mean_qber']:.4f}  SKR={res['mean_skr_norm']:.4f}  "
              f"violations={res['qber_violation_rate']:.3f}")

    # ── save results ───────────────────────────────────────────────────────
    plot_baseline_comparison(comparison)

    summary = {
        "training_metrics": {
            "final_mean_reward":    round(float(np.mean(metrics["rewards"][-5:])), 3),
            "final_mean_qber":      round(float(np.mean(metrics["qbers"][-5:])),   4),
            "final_skr_norm":       round(float(np.mean(metrics["skrs"][-5:])),    4),
            "final_violation_rate": round(float(np.mean(metrics["violations"][-5:])), 4),
            "total_timesteps":      sum(c[1] for c in CURRICULUM),
        },
        "agent_comparison": comparison,
        "environment_config": {
            "n_nodes_final": 8,
            "k_routes":      5,
            "episode_len":   200,
            "reward_weights": {"lambda_skr": 1.0, "lambda_qber": 5.0, "lambda_hop": 0.3},
        },
    }

    with open("results/results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n✓ Numeric results saved to results/results_summary.json")

    # Print paper-ready table
    print("\n── Paper results table ──")
    print(f"{'Agent':<22} {'Reward':>9} {'QBER':>8} {'SKR(n)':>8} {'Violations':>12} {'Hops':>6}")
    print("-" * 68)
    for name, res in comparison.items():
        tag = " ← RL" if "PPO" in name else ""
        print(f"{name:<22} {res['mean_reward']:>+9.3f} {res['mean_qber']:>8.4f} "
              f"{res['mean_skr_norm']:>8.4f} {res['qber_violation_rate']:>12.4f} "
              f"{res['mean_hops']:>6.2f}{tag}")

    print("\n✓ Training complete. All outputs in ./results/")


if __name__ == "__main__":
    main()
