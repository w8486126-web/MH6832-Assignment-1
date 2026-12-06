"""Shared binomial market, wealth grid, portfolio menu, and exact MDP utilities
for MH6832 Assignment 1: Portfolio optimization in a binomial market.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Market parameters (d = 10 independent binomial stocks)
# ---------------------------------------------------------------------------
D_STOCKS: int = 10

# Pairwise distinct up probabilities p_i in (0, 1)
P_UP: np.ndarray = np.array(
    [0.60, 0.59, 0.58, 0.57, 0.56, 0.55, 0.54, 0.53, 0.52, 0.51],
    dtype=float,
)

# Up returns r_i^+ > 0 and down returns r_i^- in (-1, 0)
R_PLUS: np.ndarray = np.array(
    [0.055, 0.062, 0.070, 0.082, 0.095, 0.110, 0.128, 0.148, 0.170, 0.195],
    dtype=float,
)
R_MINUS: np.ndarray = np.array(
    [-0.045, -0.050, -0.056, -0.065, -0.075, -0.088, -0.102, -0.118, -0.135, -0.155],
    dtype=float,
)

# ---------------------------------------------------------------------------
# Wealth grid and preference parameters
# ---------------------------------------------------------------------------
L_BOUND: float = 40.0
X0: float = 45.0
H_BOUND: float = 50.0
GRID_STEP: float = 1.0

WEALTH_GRID: np.ndarray = np.arange(L_BOUND, H_BOUND, GRID_STEP, dtype=float)
M_STATES: int = len(WEALTH_GRID)  # 10 states: {40, 41, ..., 49}
X0_IDX: int = int(np.where(WEALTH_GRID == X0)[0][0])

ALPHA: float = 0.03  # CARA coefficient
GAMMA: float = 0.95  # Weekly discount factor

# ---------------------------------------------------------------------------
# Finite portfolio menu D (dollar amounts invested in each of the 10 stocks)
# ---------------------------------------------------------------------------
PORTFOLIO_NAMES: list[str] = ["P1", "P2", "P3", "P4", "P5"]
PORTFOLIOS: np.ndarray = np.array(
    [
        [6.0, 6.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # P1: b = 24
        [4.0, 4.0, 6.0, 6.0, 6.0, 6.0, 2.0, 0.0, 0.0, 0.0],     # P2: b = 34
        [0.0, 2.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 4.0, 0.0],     # P3: b = 40
        [0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 8.0, 8.0, 8.0, 7.0],     # P4: b = 43
        [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 6.0, 10.0, 12.0, 15.0],  # P5: b = 45
    ],
    dtype=float,
)
BUDGETS: np.ndarray = PORTFOLIOS.sum(axis=1)
N_ACTIONS: int = len(PORTFOLIOS)


def utility(y: np.ndarray | float) -> np.ndarray | float:
    """CARA utility U_alpha(y) = 1 - exp(-alpha * y)."""
    return 1.0 - np.exp(-ALPHA * y)


def stock_moments() -> tuple[np.ndarray, np.ndarray]:
    """Return per-stock expected weekly returns and variances."""
    means = P_UP * R_PLUS + (1.0 - P_UP) * R_MINUS
    variances = P_UP * (1.0 - P_UP) * (R_PLUS - R_MINUS) ** 2
    return means, variances


def portfolio_moments() -> tuple[np.ndarray, np.ndarray]:
    """Return E[a . Z] and Var(a . Z) for every portfolio a in D."""
    means, variances = stock_moments()
    e_ret = PORTFOLIOS @ means
    v_ret = (PORTFOLIOS ** 2) @ variances
    return e_ret, v_ret


def build_exact_mdp() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Enumerate all 2^10 = 1024 weekly return outcomes to build exact MDP tables.

    Returns:
        P_sa: Transition probabilities of shape (M_STATES, N_ACTIONS, M_STATES)
              for continuing states in G (terminal states Low/High have value 0).
        R_sa: Expected immediate utility E_Z[U_alpha(x + a . Z)] of shape
              (M_STATES, N_ACTIONS).
        feasible: Boolean feasibility mask of shape (M_STATES, N_ACTIONS).
        feas_actions: List of 1-D integer arrays of feasible action indices per state.
    """
    n_outcomes = 1 << D_STOCKS
    bits = (np.arange(n_outcomes)[:, None] >> np.arange(D_STOCKS)) & 1
    z_all = np.where(bits == 1, R_PLUS, R_MINUS)
    prob_all = np.prod(np.where(bits == 1, P_UP, 1.0 - P_UP), axis=1)
    assert np.isclose(prob_all.sum(), 1.0), "Outcome probabilities must sum to 1."

    # Precompute dollar P&L for every (outcome, portfolio)
    pnl_all = z_all @ PORTFOLIOS.T  # shape (1024, N_ACTIONS)

    P_sa = np.zeros((M_STATES, N_ACTIONS, M_STATES), dtype=float)
    R_sa = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    feasible = np.zeros((M_STATES, N_ACTIONS), dtype=bool)
    feas_actions: list[np.ndarray] = []

    for s, x in enumerate(WEALTH_GRID):
        fa = []
        for a_idx in range(N_ACTIONS):
            if BUDGETS[a_idx] <= x + 1e-12:
                feasible[s, a_idx] = True
                fa.append(a_idx)
                y = x + pnl_all[:, a_idx]
                R_sa[s, a_idx] = float(prob_all @ utility(y))
                in_grid = (y >= L_BOUND) & (y < H_BOUND)
                if np.any(in_grid):
                    next_idx = np.floor((y[in_grid] - L_BOUND) / GRID_STEP).astype(int)
                    next_idx = np.clip(next_idx, 0, M_STATES - 1)
                    np.add.at(P_sa[s, a_idx], next_idx, prob_all[in_grid])
        feas_actions.append(np.array(fa, dtype=int))

    return P_sa, R_sa, feasible, feas_actions


def evaluate_deterministic_policy(
    pi: np.ndarray, P_sa: np.ndarray, R_sa: np.ndarray
) -> np.ndarray:
    """Exact policy evaluation for a deterministic policy pi via (I - gamma P_pi) v = r_pi."""
    idx = np.arange(M_STATES)
    P_pi = P_sa[idx, pi]
    r_pi = R_sa[idx, pi]
    return np.linalg.solve(np.eye(M_STATES) - GAMMA * P_pi, r_pi)


def evaluate_stochastic_policy(
    pi_probs: np.ndarray, P_sa: np.ndarray, R_sa: np.ndarray
) -> np.ndarray:
    """Exact policy evaluation for a stochastic policy kernel pi_probs(s, a)."""
    P_pi = np.einsum("sa,sak->sk", pi_probs, P_sa)
    r_pi = np.einsum("sa,sa->s", pi_probs, R_sa)
    return np.linalg.solve(np.eye(M_STATES) - GAMMA * P_pi, r_pi)


def run_policy_iteration_benchmark(
    P_sa: np.ndarray,
    R_sa: np.ndarray,
    feasible: np.ndarray,
    init_action: int = 2,
    tie_tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Run exact policy iteration starting from a constant feasible policy.

    Keeps the current portfolio in a tie (within tie_tol).
    """
    pi = np.full(M_STATES, init_action, dtype=int)
    policies: list[np.ndarray] = []
    values: list[np.ndarray] = []

    while True:
        v_pi = evaluate_deterministic_policy(pi, P_sa, R_sa)
        policies.append(pi.copy())
        values.append(v_pi.copy())

        q = np.where(feasible, R_sa + GAMMA * (P_sa @ v_pi), -np.inf)
        new_pi = pi.copy()
        for s in range(M_STATES):
            best_val = float(q[s].max())
            if best_val > q[s, pi[s]] + tie_tol:
                new_pi[s] = int(np.argmax(q[s]))

        if np.array_equal(new_pi, pi):
            break
        pi = new_pi

    return pi, values[-1], policies, values
