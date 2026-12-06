"""Task 1: Value Iteration for MH6832 Assignment 1.

Computes the optimal value function v* via synchronous Bellman optimality sweeps
starting from v_0 = 0 under the exact 2^10 binomial market law, and saves
Figure 1 as 'value_iteration.pdf'.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from market_env import (
    BUDGETS,
    GAMMA,
    M_STATES,
    PORTFOLIO_NAMES,
    WEALTH_GRID,
    X0,
    X0_IDX,
    build_exact_mdp,
    portfolio_moments,
)

TOLERANCE: float = 1e-9
MAX_SWEEPS: int = 5000
OUTPUT_FIG: str = "value_iteration.pdf"


def run_value_iteration(
    P_sa: np.ndarray,
    R_sa: np.ndarray,
    feasible: np.ndarray,
    eta: float = TOLERANCE,
    max_sweeps: int = MAX_SWEEPS,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Run synchronous value iteration starting from v_0 = 0."""
    v = np.zeros(M_STATES, dtype=float)
    v_x0_history: list[float] = [float(v[X0_IDX])]

    for sweep in range(1, max_sweeps + 1):
        q = np.where(feasible, R_sa + GAMMA * (P_sa @ v), -np.inf)
        v_next = q.max(axis=1)
        diff = float(np.max(np.abs(v_next - v)))
        v = v_next
        v_x0_history.append(float(v[X0_IDX]))
        if diff <= eta:
            break
    else:
        raise RuntimeError(f"Value iteration did not converge within {max_sweeps} sweeps.")

    q_final = np.where(feasible, R_sa + GAMMA * (P_sa @ v), -np.inf)
    greedy_policy = np.argmax(q_final, axis=1)
    return v, greedy_policy, v_x0_history


def plot_value_iteration(v_x0_history: list[float], final_portfolio: str) -> None:
    """Plot v_k(x_0) against sweep number k and save to OUTPUT_FIG."""
    sweeps = np.arange(len(v_x0_history))
    final_val = v_x0_history[-1]
    n_sweeps = len(v_x0_history) - 1

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.2, 2.35))
    ax.plot(sweeps, v_x0_history, color="#174778", linewidth=1.8, label=r"$v_k(x_0)$")
    ax.axhline(
        final_val,
        color="#B85000",
        linestyle="--",
        linewidth=1.1,
        label=rf"Converged value ({final_val:.6f})",
    )
    ax.set_xlabel("Sweep number $k$")
    ax.set_ylabel(r"Value $v_k(x_0)$")
    ax.set_xlim(0, n_sweeps)
    ax.set_ylim(0, final_val * 1.08)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="lower right")
    ax.annotate(
        f"Converged at $k={n_sweeps}$\nGreedy at $x_0$: {final_portfolio}",
        xy=(n_sweeps, final_val),
        xytext=(n_sweeps * 0.52, final_val * 0.65),
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F7F9FC", "ec": "#CCCCCC"},
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    P_sa, R_sa, feasible, _ = build_exact_mdp()
    e_ret, v_ret = portfolio_moments()

    print("=== Portfolio Menu Summary ===")
    for idx, name in enumerate(PORTFOLIO_NAMES):
        print(
            f"  {name}: budget={BUDGETS[idx]:4.1f}, "
            f"E[a.Z]={e_ret[idx]:.4f}, Var(a.Z)={v_ret[idx]:.4f}, SD={np.sqrt(v_ret[idx]):.4f}"
        )

    v_star, greedy_policy, history = run_value_iteration(P_sa, R_sa, feasible, eta=TOLERANCE)
    n_sweeps = len(history) - 1
    final_port_x0 = PORTFOLIO_NAMES[int(greedy_policy[X0_IDX])]

    print("\n=== Task 1: Value Iteration Results ===")
    print(f"Stopping tolerance eta : {TOLERANCE:.1e}")
    print(f"Sweeps to convergence  : {n_sweeps}")
    print(f"Final v_K(x_0={X0:.0f})     : {v_star[X0_IDX]:.8f}")
    print(f"Greedy portfolio at x_0: {final_port_x0}")
    print("Full greedy policy across G:")
    for s, x in enumerate(WEALTH_GRID):
        print(f"  x = {x:4.0f}: {PORTFOLIO_NAMES[int(greedy_policy[s])]}  (v = {v_star[s]:.8f})")

    plot_value_iteration(history, final_port_x0)
    print(f"\nSaved Figure 1 to {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
