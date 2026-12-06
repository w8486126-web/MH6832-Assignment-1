"""Task 3: First-Visit Monte Carlo Control for MH6832 Assignment 1.

Trains three policies by simulating sampled weekly returns to exit:
  1. First-visit MC control with Exploring Starts (ES).
  2. On-policy first-visit MC control with epsilon = 0.05.
  3. On-policy first-visit MC control with epsilon = 0.25.

Evaluates frozen policies at checkpoints under the exact 2^10 market law to
plot Figure 3 ('exploration_sensitivity.pdf'), and tests the final ES greedy
policy and final epsilon=0.05 policy on N = 10,000 fresh episodes from x_0 to
produce Table 2.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from market_env import (
    ALPHA,
    D_STOCKS,
    GAMMA,
    GRID_STEP,
    H_BOUND,
    L_BOUND,
    M_STATES,
    N_ACTIONS,
    P_UP,
    PORTFOLIO_NAMES,
    PORTFOLIOS,
    R_MINUS,
    R_PLUS,
    WEALTH_GRID,
    X0,
    X0_IDX,
    build_exact_mdp,
    evaluate_stochastic_policy,
    run_policy_iteration_benchmark,
)

# Experiment configuration
INIT_ACTION: int = 2  # Initial greedy action P3 at all states (feasible everywhere)
EPSILON_1: float = 0.05
EPSILON_2: float = 0.25
N_EPISODES: int = 20_000
CHECKPOINTS: list[int] = [100, 300, 1000, 2500, 5000, 10000, 20000]
SEED_ES: int = 101
SEED_EPS1: int = 202
SEED_EPS2: int = 303
N_TEST_EPISODES: int = 10_000
SEED_TEST: int = 999
OUTPUT_FIG: str = "exploration_sensitivity.pdf"


def greedy_to_policy_kernel(
    g: np.ndarray, feas_actions: list[np.ndarray], eps: float = 0.0
) -> np.ndarray:
    """Convert greedy action array g(s) to an exact policy probability matrix."""
    probs = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    for s in range(M_STATES):
        fa = feas_actions[s]
        if eps == 0.0:
            probs[s, g[s]] = 1.0
        else:
            probs[s, fa] = eps / len(fa)
            probs[s, g[s]] += 1.0 - eps
    return probs


def run_first_visit_mc(
    mode: str,
    eps: float,
    n_episodes: int,
    checkpoints: list[int],
    seed: int,
    P_sa: np.ndarray,
    R_sa: np.ndarray,
    feas_actions: list[np.ndarray],
    v_star_x0: float,
) -> tuple[np.ndarray, dict[int, tuple[float, str, float]]]:
    """Run first-visit Monte Carlo control ('es' or 'eps_greedy').

    Tie rule: lowest portfolio index in A(x) (P1 < P2 < P3 < P4 < P5).
    """
    rng = np.random.default_rng(seed)
    q_hat = np.zeros((M_STATES, N_ACTIONS), dtype=float)
    n_visits = np.zeros((M_STATES, N_ACTIONS), dtype=int)
    g = np.full(M_STATES, INIT_ACTION, dtype=int)

    fa_list = [fa.tolist() for fa in feas_actions]
    es_pairs = [(s, a) for s in range(M_STATES) for a in fa_list[s]]
    n_pairs = len(es_pairs)
    g_list = WEALTH_GRID.tolist()

    ckpt_set = set(checkpoints)
    ckpt_results: dict[int, tuple[float, str, float]] = {}

    # Buffered uniform random draws for fast, reproducible return sampling
    buf_size = 200_000
    u_buf = rng.random((buf_size, D_STOCKS))
    u_idx = 0

    for ep in range(1, n_episodes + 1):
        states: list[int] = []
        actions: list[int] = []
        rewards: list[float] = []

        if mode == "es":
            s, a = es_pairs[int(rng.integers(n_pairs))]
            first_step = True
            while True:
                if not first_step:
                    a = int(g[s])
                first_step = False
                states.append(s)
                actions.append(a)

                if u_idx >= buf_size:
                    u_buf = rng.random((buf_size, D_STOCKS))
                    u_idx = 0
                z = np.where(u_buf[u_idx] < P_UP, R_PLUS, R_MINUS)
                u_idx += 1

                y = g_list[s] + float(PORTFOLIOS[a] @ z)
                rewards.append(float(1.0 - np.exp(-ALPHA * y)))
                if y < L_BOUND or y >= H_BOUND:
                    break
                s = min(int((y - L_BOUND) // GRID_STEP), M_STATES - 1)
        elif mode == "eps_greedy":
            s = X0_IDX
            while True:
                fa = fa_list[s]
                if rng.random() < eps:
                    a = fa[int(rng.integers(len(fa)))]
                else:
                    a = int(g[s])
                states.append(s)
                actions.append(a)

                if u_idx >= buf_size:
                    u_buf = rng.random((buf_size, D_STOCKS))
                    u_idx = 0
                z = np.where(u_buf[u_idx] < P_UP, R_PLUS, R_MINUS)
                u_idx += 1

                y = g_list[s] + float(PORTFOLIOS[a] @ z)
                rewards.append(float(1.0 - np.exp(-ALPHA * y)))
                if y < L_BOUND or y >= H_BOUND:
                    break
                s = min(int((y - L_BOUND) // GRID_STEP), M_STATES - 1)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Compute discounted returns backward
        T = len(states)
        returns = [0.0] * T
        g_ret = 0.0
        for t in range(T - 1, -1, -1):
            g_ret = rewards[t] + GAMMA * g_ret
            returns[t] = g_ret

        # First-visit sample-mean update for visited (x, a)
        seen_sa: set[tuple[int, int]] = set()
        visited_s: set[int] = set()
        for t in range(T):
            st, ac = states[t], actions[t]
            pair = (st, ac)
            if pair not in seen_sa:
                seen_sa.add(pair)
                n_visits[st, ac] += 1
                q_hat[st, ac] += (returns[t] - q_hat[st, ac]) / n_visits[st, ac]
            visited_s.add(st)

        # Greedy improvement at visited states (tie rule: lowest portfolio index)
        for st in visited_s:
            fa = fa_list[st]
            best_a = fa[0]
            best_q = q_hat[st, best_a]
            for ac in fa[1:]:
                if q_hat[st, ac] > best_q:
                    best_q = q_hat[st, ac]
                    best_a = ac
            g[st] = best_a

        # Exact evaluation of frozen policy at checkpoints
        if ep in ckpt_set:
            eval_eps = 0.0 if mode == "es" else eps
            pi_probs = greedy_to_policy_kernel(g, feas_actions, eps=eval_eps)
            v_pi = evaluate_stochastic_policy(pi_probs, P_sa, R_sa)
            gap = float(v_star_x0 - v_pi[X0_IDX])
            ckpt_results[ep] = (gap, PORTFOLIO_NAMES[int(g[X0_IDX])], float(v_pi[X0_IDX]))

    return g, ckpt_results


def evaluate_exit_outcomes(
    g: np.ndarray,
    eps: float,
    feas_actions: list[np.ndarray],
    n_episodes: int,
    seed: int,
) -> tuple[float, float, float]:
    """Simulate fresh episodes from x_0 to estimate exit fractions and mean weeks to exit."""
    rng = np.random.default_rng(seed)
    fa_list = [fa.tolist() for fa in feas_actions]
    g_list = WEALTH_GRID.tolist()

    low_exits = 0
    high_exits = 0
    total_weeks = 0

    for _ in range(n_episodes):
        s = X0_IDX
        weeks = 0
        while True:
            weeks += 1
            if eps > 0.0 and rng.random() < eps:
                fa = fa_list[s]
                a = fa[int(rng.integers(len(fa)))]
            else:
                a = int(g[s])
            z = np.where(rng.random(D_STOCKS) < P_UP, R_PLUS, R_MINUS)
            y = g_list[s] + float(PORTFOLIOS[a] @ z)
            if y < L_BOUND:
                low_exits += 1
                break
            if y >= H_BOUND:
                high_exits += 1
                break
            s = min(int((y - L_BOUND) // GRID_STEP), M_STATES - 1)
        total_weeks += weeks

    return low_exits / n_episodes, high_exits / n_episodes, total_weeks / n_episodes


def plot_exploration_sensitivity(
    checkpoints: list[int],
    res_es: dict[int, tuple[float, str, float]],
    res_e1: dict[int, tuple[float, str, float]],
    res_e2: dict[int, tuple[float, str, float]],
) -> None:
    """Plot optimality gap v*(x_0) - v_{pi_n}(x_0) vs episodes n and save OUTPUT_FIG."""
    gaps_es = [res_es[n][0] for n in checkpoints]
    gaps_e1 = [res_e1[n][0] for n in checkpoints]
    gaps_e2 = [res_e2[n][0] for n in checkpoints]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.2, 2.55))
    ax.plot(
        checkpoints,
        gaps_es,
        marker="o",
        linewidth=1.8,
        color="#174778",
        label="Exploring starts (greedy eval)",
    )
    ax.plot(
        checkpoints,
        gaps_e1,
        marker="s",
        linewidth=1.8,
        color="#D97706",
        label=rf"On-policy $\varepsilon$-greedy ($\varepsilon={EPSILON_1:.2f}$)",
    )
    ax.plot(
        checkpoints,
        gaps_e2,
        marker="^",
        linewidth=1.8,
        color="#B91C1C",
        label=rf"On-policy $\varepsilon$-greedy ($\varepsilon={EPSILON_2:.2f}$)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Training episodes $n$ (log scale)")
    ax.set_ylabel(r"Optimality gap $v^*(x_0) - v_{\pi_n}(x_0)$")
    ax.set_xticks(checkpoints)
    ax.set_xticklabels([f"{n:,}" for n in checkpoints], fontsize=8.5)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUTPUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    P_sa, R_sa, feasible, feas_actions = build_exact_mdp()
    _, v_star, _, _ = run_policy_iteration_benchmark(P_sa, R_sa, feasible)
    v_star_x0 = float(v_star[X0_IDX])

    g_es, res_es = run_first_visit_mc(
        "es", 0.0, N_EPISODES, CHECKPOINTS, SEED_ES, P_sa, R_sa, feas_actions, v_star_x0
    )
    g_e1, res_e1 = run_first_visit_mc(
        "eps_greedy",
        EPSILON_1,
        N_EPISODES,
        CHECKPOINTS,
        SEED_EPS1,
        P_sa,
        R_sa,
        feas_actions,
        v_star_x0,
    )
    g_e2, res_e2 = run_first_visit_mc(
        "eps_greedy",
        EPSILON_2,
        N_EPISODES,
        CHECKPOINTS,
        SEED_EPS2,
        P_sa,
        R_sa,
        feas_actions,
        v_star_x0,
    )

    print("=== Task 3: First-Visit Monte Carlo Control ===")
    print(f"Benchmark v*(x_0={X0:.0f}) : {v_star_x0:.8f}")
    print(f"Training budget      : {N_EPISODES:,} episodes per run")
    print(f"Seeds (ES, e1, e2)   : ({SEED_ES}, {SEED_EPS1}, {SEED_EPS2})")
    print(f"Initial greedy policy: constant {PORTFOLIO_NAMES[INIT_ACTION]} at all x in G")
    print("Tie rule             : lowest portfolio index in A(x) (P1 < P2 < P3 < P4 < P5)")
    print(
        f"\n{'n':>7s} | {'ES gap (g(x0))':>18s} | "
        f"{f'eps={EPSILON_1:.2f} gap (g(x0))':>22s} | "
        f"{f'eps={EPSILON_2:.2f} gap (g(x0))':>22s}"
    )
    print("-" * 78)
    for n in CHECKPOINTS:
        print(
            f"{n:7d} | {res_es[n][0]:11.6f} ({res_es[n][1]}) | "
            f"{res_e1[n][0]:15.6f} ({res_e1[n][1]}) | "
            f"{res_e2[n][0]:15.6f} ({res_e2[n][1]})"
        )

    print("\nFinal learned greedy policies across G:")
    print("  ES greedy       :", [PORTFOLIO_NAMES[int(a)] for a in g_es])
    print(f"  eps={EPSILON_1:.2f} greedy :", [PORTFOLIO_NAMES[int(a)] for a in g_e1])
    print(f"  eps={EPSILON_2:.2f} greedy :", [PORTFOLIO_NAMES[int(a)] for a in g_e2])

    plot_exploration_sensitivity(CHECKPOINTS, res_es, res_e1, res_e2)
    print(f"\nSaved Figure 3 to {OUTPUT_FIG}")

    # Table 2: fresh test episodes from x_0
    low_es, high_es, tau_es = evaluate_exit_outcomes(
        g_es, 0.0, feas_actions, N_TEST_EPISODES, SEED_TEST
    )
    low_e1, high_e1, tau_e1 = evaluate_exit_outcomes(
        g_e1, EPSILON_1, feas_actions, N_TEST_EPISODES, SEED_TEST
    )

    print(f"\n=== Table 2: Fresh Episode Outcomes from x_0 (N = {N_TEST_EPISODES:,}, seed = {SEED_TEST}) ===")
    print(f"{'Policy':<32s} | {'Frac Y_tau < L':>14s} | {'Frac Y_tau >= H':>15s} | {'Mean tau (wk)':>13s}")
    print("-" * 82)
    print(f"{'Greedy after exploring starts':<32s} | {low_es:14.4f} | {high_es:15.4f} | {tau_es:13.2f}")
    print(f"{f'eps-greedy (eps={EPSILON_1:.2f})':<32s} | {low_e1:14.4f} | {high_e1:15.4f} | {tau_e1:13.2f}")


if __name__ == "__main__":
    main()
