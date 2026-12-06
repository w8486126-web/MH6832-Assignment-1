"""Task 2: Policy Iteration for MH6832 Assignment 1.

Starts from the feasible deterministic policy pi_0(x) = P3 for all x in G,
alternates exact policy evaluation under the known 2^10 market law with greedy
policy improvement (keeping the current portfolio in ties), verifies agreement
with Task 1 Value Iteration, prints Table 1, and saves Figure 2 as
'policy_iteration.pdf'.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from market_env import (
    PORTFOLIO_NAMES,
    WEALTH_GRID,
    X0,
    X0_IDX,
    build_exact_mdp,
    run_policy_iteration_benchmark,
)
from task1_value_iteration import TOLERANCE as VI_TOLERANCE
from task1_value_iteration import run_value_iteration

INIT_ACTION: int = 2  # P3 (budget 40 <= L = 40, feasible at all states in G)
TIE_TOL: float = 1e-12
OUTPUT_FIG: str = "policy_iteration.pdf"
TABLE_WEALTHS: list[float] = [40.0, 42.0, 45.0, 49.0]


def plot_policy_iteration(values_by_round: list[np.ndarray]) -> None:
    """Plot v_{pi_j}(x_0) against policy round j and save to OUTPUT_FIG."""
    rounds = np.arange(len(values_by_round))
    vals_x0 = [float(v[X0_IDX]) for v in values_by_round]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.2, 2.35))
    ax.plot(
        rounds,
        vals_x0,
        marker="o",
        markersize=6.5,
        color="#174778",
        linewidth=1.9,
        label=r"$v_{\pi_j}(x_0)$",
    )
    for j, val in zip(rounds, vals_x0):
        offset_y = 0.35 if j < len(rounds) - 1 else -0.85
        ax.annotate(
            f"{val:.4f}",
            xy=(j, val),
            xytext=(j, val + offset_y),
            ha="center",
            fontsize=8.5,
            color="#222222",
        )

    ax.set_xlabel("Policy round $j$")
    ax.set_ylabel(r"Value $v_{\pi_j}(x_0)$")
    ax.set_xticks(rounds)
    ax.set_xlim(-0.2, len(rounds) - 0.8)
    ax.set_ylim(min(vals_x0) - 0.8, max(vals_x0) + 1.2)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    P_sa, R_sa, feasible, _ = build_exact_mdp()
    pi_star, v_star, policies, values = run_policy_iteration_benchmark(
        P_sa, R_sa, feasible, init_action=INIT_ACTION, tie_tol=TIE_TOL
    )

    print("=== Task 2: Policy Iteration Results ===")
    print(f"Initial policy         : constant {PORTFOLIO_NAMES[INIT_ACTION]} for all x in G")
    print(f"Evaluation method      : exact linear solve (I - gamma P_pi) v = r_pi")
    print(f"Tie-keeping tolerance  : {TIE_TOL:.1e}")
    print(f"Policy rounds to conv. : {len(policies) - 1} (evaluated rounds j = 0..{len(policies) - 1})")
    for j, (pol, val) in enumerate(zip(policies, values)):
        pol_str = ", ".join(PORTFOLIO_NAMES[int(a)] for a in pol)
        print(f"  Round {j}: v_pi(x_0={X0:.0f}) = {val[X0_IDX]:.8f} | pi = [{pol_str}]")

    print("\n=== Table 1: Portfolio Choices at Selected Wealth Levels ===")
    print(f"{'Wealth':>8s} | {'Initial (j=0)':>14s} | {'After 1st (j=1)':>15s} | {'Final (j=2)':>12s}")
    print("-" * 58)
    for w in TABLE_WEALTHS:
        s = int(np.where(WEALTH_GRID == w)[0][0])
        p0 = PORTFOLIO_NAMES[int(policies[0][s])]
        p1 = PORTFOLIO_NAMES[int(policies[1][s])]
        pf = PORTFOLIO_NAMES[int(policies[-1][s])]
        print(f"{w:8.0f} | {p0:>14s} | {p1:>15s} | {pf:>12s}")

    # Verify agreement with Task 1 Value Iteration
    v_vi, pi_vi, _ = run_value_iteration(P_sa, R_sa, feasible, eta=VI_TOLERANCE)
    max_diff = float(np.max(np.abs(v_vi - v_star)))
    diff_states = [
        float(WEALTH_GRID[s]) for s in range(len(WEALTH_GRID)) if pi_vi[s] != pi_star[s]
    ]
    print("\n=== Verification Against Task 1 (Value Iteration) ===")
    print(f"max_{{x in G}} |v_VI(x) - v_PI(x)| = {max_diff:.2e} (VI eta = {VI_TOLERANCE:.1e})")
    print(f"v_PI*(x_0)                       = {v_star[X0_IDX]:.8f}")
    print(f"v_VI(x_0)                        = {v_vi[X0_IDX]:.8f}")
    print(f"States with differing choices    : {diff_states if diff_states else 'None (identical policies)'}")

    plot_policy_iteration(values)
    print(f"\nSaved Figure 2 to {OUTPUT_FIG}")


if __name__ == "__main__":
    main()
