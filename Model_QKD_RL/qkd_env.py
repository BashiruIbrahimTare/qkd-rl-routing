"""
qkd_env.py
----------
OpenAI Gym-compatible simulation environment for a quantum key distribution
(QKD) network. Models BB84 with decoy states over a multi-hop optical network.

State  : per-link QBER, estimated SKR, per-node key buffer levels, demand matrix
Action : discrete route selection + relay-node choice
Reward : weighted combination of SKR achieved, QBER penalty, latency cost

Paper reference:
  "AI-Driven Quantum-Safe Key Management:
   Reinforcement Learning for Adaptive QKD Routing in Quantum Networks"
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any


# ─────────────────────────────────────────────────────────────────────────────
# Physical channel constants (BB84 / decoy-state model)
# ─────────────────────────────────────────────────────────────────────────────
ALPHA_FIBER       = 0.2        # fiber loss  [dB/km]
DETECTOR_EFF      = 0.10       # detector efficiency
DARK_COUNT_RATE   = 1e-6       # per pulse
QBER_THRESHOLD    = 0.11       # BB84 security bound – QBER > 11% → abort
EC_EFFICIENCY     = 1.16       # error-correction efficiency factor  f
PULSE_RATE        = 1e9        # pulses per second


def binary_entropy(x: float) -> float:
    """Shannon binary entropy h(x) = -x log2(x) - (1-x) log2(1-x)."""
    x = np.clip(x, 1e-10, 1 - 1e-10)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def compute_skr(distance_km: float, qber: float) -> float:
    """
    Secret key rate per pulse (Shor-Preskill / GLLP with decoy states).
    Returns 0 if QBER exceeds security threshold.

    SKR = Q1 * [1 - h(e1)] - f * Q_mu * h(E_mu)
    """
    if qber >= QBER_THRESHOLD:
        return 0.0

    loss_db   = ALPHA_FIBER * distance_km
    eta_link  = 10 ** (-loss_db / 10)
    eta_total = eta_link * DETECTOR_EFF

    # Overall gain (fraction of pulses that produce a detection)
    Q_mu = 1 - np.exp(-eta_total) + DARK_COUNT_RATE

    # Single-photon gain estimate (decoy-state lower bound)
    Q1 = eta_total * np.exp(-eta_total)

    # Single-photon QBER upper bound (decoy)
    e1 = (DARK_COUNT_RATE + qber * Q_mu) / max(Q1, 1e-12)
    e1 = min(e1, 0.5)

    raw = Q1 * (1 - binary_entropy(e1)) - EC_EFFICIENCY * Q_mu * binary_entropy(qber)
    return float(max(raw, 0.0)) * PULSE_RATE   # convert to bits/second


# ─────────────────────────────────────────────────────────────────────────────
# Network topology helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_topology(n_nodes: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a random connected quantum network topology.

    Returns
    -------
    adj      : (N, N) boolean adjacency matrix
    distances: (N, N) link distances in km  (0 = no link)
    """
    rng = np.random.default_rng(seed)
    adj = np.zeros((n_nodes, n_nodes), dtype=bool)
    dist = np.zeros((n_nodes, n_nodes))

    # Random spanning tree to guarantee connectivity
    for i in range(1, n_nodes):
        j = rng.integers(0, i)
        adj[i, j] = adj[j, i] = True
        d = rng.uniform(10, 100)
        dist[i, j] = dist[j, i] = d

    # Add extra random edges (~50% density)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if not adj[i, j] and rng.random() < 0.35:
                adj[i, j] = adj[j, i] = True
                d = rng.uniform(10, 100)
                dist[i, j] = dist[j, i] = d

    return adj, dist


def k_shortest_paths(adj: np.ndarray, src: int, dst: int, k: int = 5):
    """
    Yen's k-shortest simple paths (BFS/Dijkstra variant).
    Returns list of node-lists, each a path from src to dst.
    """
    from heapq import heappush, heappop

    n = adj.shape[0]
    best = []
    candidates = []
    count = [0] * n

    heappush(candidates, (0, [src]))

    while candidates and len(best) < k:
        cost, path = heappop(candidates)
        node = path[-1]
        count[node] += 1

        if count[node] > k:
            continue
        if node == dst:
            best.append(path)
            continue

        for nxt in range(n):
            if adj[node, nxt] and nxt not in path:
                heappush(candidates, (cost + 1, path + [nxt]))

    return best if best else [[src, dst]] if adj[src, dst] else []


# ─────────────────────────────────────────────────────────────────────────────
# QKD Network Gym Environment
# ─────────────────────────────────────────────────────────────────────────────

class QKDNetworkEnv(gym.Env):
    """
    Gymnasium environment modelling a multi-node QKD optical network.

    Observation space (flattened vector):
      - QBER per link         : (N, N)
      - SKR per link          : (N, N)  (normalised)
      - Key buffer per node   : (N,)
      - Demand matrix         : (N, N)

    Action space:
      Discrete – index into pre-computed list of candidate routes for the
      current (src, dst) demand pair.  A fixed K=5 routes are pre-computed.

    Reward:
      r = λ1·SKR_norm  −  λ2·QBER_penalty  −  λ3·hop_cost
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_nodes: int       = 8,
        k_routes: int      = 5,
        buf_capacity: float = 1e6,      # bits
        episode_len: int   = 200,
        seed: int          = 0,
        lambdas: Tuple     = (1.0, 5.0, 0.3),   # (SKR, QBER-penalty, hop)
    ):
        super().__init__()
        self.n_nodes      = n_nodes
        self.k_routes     = k_routes
        self.buf_cap      = buf_capacity
        self.episode_len  = episode_len
        self.lam          = lambdas
        self._seed        = seed
        self.rng          = np.random.default_rng(seed)

        # Build static topology
        self.adj, self.dist = build_topology(n_nodes, seed)

        # Observation: QBER(NxN) + SKR_norm(NxN) + buf(N) + demand(NxN)
        obs_dim = n_nodes * n_nodes + n_nodes * n_nodes + n_nodes + n_nodes * n_nodes
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(k_routes)

        # Internal state (initialised in reset)
        self.qber    = np.zeros((n_nodes, n_nodes))
        self.skr     = np.zeros((n_nodes, n_nodes))
        self.buffers = np.zeros(n_nodes)
        self.demand  = np.zeros((n_nodes, n_nodes))
        self._step   = 0
        self._src    = 0
        self._dst    = 1
        self._routes: list = []

        # Pre-compute all-pair routes (static topology)
        self._all_routes: Dict = {}
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j:
                    paths = k_shortest_paths(self.adj, i, j, k_routes)
                    # Pad to exactly k_routes
                    while len(paths) < k_routes:
                        paths.append(paths[0] if paths else [i, j])
                    self._all_routes[(i, j)] = paths[:k_routes]

    # ── channel dynamics ──────────────────────────────────────────────────────

    def _update_channels(self):
        """Simulate QBER fluctuations (thermal drift, vibration, weather)."""
        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                if self.adj[i, j]:
                    # Random walk + mean-reversion around base QBER
                    base = 0.03 + 0.05 * (self.dist[i, j] / 100)
                    noise = self.rng.normal(0, 0.005)
                    self.qber[i, j] = np.clip(self.qber[i, j] + noise, 0.001, 0.25)
                    # Mean reversion
                    self.qber[i, j] += 0.05 * (base - self.qber[i, j])
                    self.qber[j, i] = self.qber[i, j]
                    # Compute SKR
                    s = compute_skr(self.dist[i, j], self.qber[i, j])
                    self.skr[i, j] = self.skr[j, i] = s

    def _inject_demand(self):
        """Randomly generate key demand between node pairs."""
        self.demand *= 0.9   # decay existing demand
        n_new = self.rng.integers(1, 4)
        for _ in range(n_new):
            i = self.rng.integers(0, self.n_nodes)
            j = self.rng.integers(0, self.n_nodes)
            if i != j:
                self.demand[i, j] += self.rng.uniform(0.1, 0.5)
        self.demand = np.clip(self.demand, 0, 1)

    # ── Gym interface ─────────────────────────────────────────────────────────

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Initialise QBER close to base values
        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                if self.adj[i, j]:
                    base = 0.03 + 0.05 * (self.dist[i, j] / 100)
                    self.qber[i, j] = self.qber[j, i] = base
                    s = compute_skr(self.dist[i, j], base)
                    self.skr[i, j] = self.skr[j, i] = s

        self.buffers = self.rng.uniform(0.3, 0.7, size=self.n_nodes) * self.buf_cap
        self.demand  = np.zeros((self.n_nodes, self.n_nodes))
        self._inject_demand()
        self._step = 0
        self._new_demand_pair()

        return self._get_obs(), {}

    def _new_demand_pair(self):
        """Pick the highest-demand (src, dst) pair to route."""
        idx = np.unravel_index(np.argmax(self.demand), self.demand.shape)
        self._src, self._dst = int(idx[0]), int(idx[1])
        if self._src == self._dst:
            self._src, self._dst = 0, 1
        self._routes = self._all_routes.get(
            (self._src, self._dst),
            [[self._src, self._dst]] * self.k_routes
        )

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        action = int(action) % len(self._routes)
        route  = self._routes[action]

        # ── compute path-level metrics ─────────────────────────────────────
        path_skr    = float("inf")
        path_qber   = 0.0
        hops        = len(route) - 1

        for k in range(hops):
            u, v = route[k], route[k + 1]
            path_qber = max(path_qber, self.qber[u, v])
            if self.skr[u, v] > 0:
                path_skr = min(path_skr, self.skr[u, v])
            else:
                path_skr = 0.0

        if path_skr == float("inf"):
            path_skr = 0.0

        # ── key delivery ───────────────────────────────────────────────────
        keys_delivered = 0.0
        if path_skr > 0 and path_qber < QBER_THRESHOLD:
            # Keys consumed from intermediate relay buffers
            bottleneck = min(path_skr / PULSE_RATE, self.buf_cap)
            for node in route[1:-1]:
                bottleneck = min(bottleneck, self.buffers[node] / self.buf_cap)
            keys_delivered = bottleneck

            # Update buffers along path
            for node in route[1:-1]:
                self.buffers[node] = max(
                    0, self.buffers[node] - keys_delivered * self.buf_cap * 0.1
                )
            # Destination node gains keys
            self.buffers[self._dst] = min(
                self.buf_cap,
                self.buffers[self._dst] + path_skr * 0.001
            )

        # ── reward ────────────────────────────────────────────────────────
        skr_norm   = min(path_skr / 1e6, 1.0)           # normalise to [0,1]
        qber_pen   = max(0.0, path_qber - 0.05) * 10    # ramp above 5%
        hop_cost   = hops / self.n_nodes

        reward = (
            self.lam[0] * skr_norm
          - self.lam[1] * qber_pen
          - self.lam[2] * hop_cost
        )

        # ── environment transition ─────────────────────────────────────────
        self._update_channels()
        self._inject_demand()
        self.demand[self._src, self._dst] = max(
            0, self.demand[self._src, self._dst] - 0.3
        )
        self._new_demand_pair()
        self._step += 1

        terminated = False
        truncated  = self._step >= self.episode_len

        info = {
            "path":            route,
            "path_qber":       round(path_qber, 4),
            "path_skr_bps":    round(path_skr, 2),
            "keys_delivered":  round(keys_delivered, 4),
            "hops":            hops,
            "skr_norm":        round(skr_norm, 4),
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        max_skr = max(self.skr.max(), 1.0)
        obs = np.concatenate([
            self.qber.flatten() / 0.25,                  # QBER normalised
            self.skr.flatten() / max_skr,                # SKR normalised
            self.buffers / self.buf_cap,                  # buffer levels
            self.demand.flatten(),                        # demand matrix
        ]).astype(np.float32)
        return obs

    def render(self):
        print(f"Step {self._step} | Demand: {self._src}→{self._dst} | "
              f"Mean QBER: {self.qber[self.adj].mean():.4f}")
