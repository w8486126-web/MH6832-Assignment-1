# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market

Code to reproduce all figures, tables, and numerical results for **MH6832 Reinforcement Learning for Finance — Assignment 1**.

## Repository Structure

- `market_env.py` — Shared 10-stock binomial market ($d=10$, $2^{10}=1024$ exact weekly outcomes), whole-dollar wealth grid $\mathcal{G} = \{40, 41, \dots, 49\}$ ($L=40, x_0=45, H=50$), CARA utility ($\alpha=0.03, \gamma=0.95$), 5-portfolio menu $\mathcal{D} = \{P_1,\dots,P_5\}$, and exact MDP / policy-evaluation utilities.
- `task1_value_iteration.py` — **Task 1 (Value Iteration):** Runs synchronous Bellman optimality updates from $v_0=0$ to stopping tolerance $\eta = 10^{-9}$, prints the converged value and greedy policy, and generates `value_iteration.pdf` (**Figure 1**).
- `task2_policy_iteration.py` — **Task 2 (Policy Iteration):** Starts from constant policy $\pi_0(x)=P_3$, alternates exact linear-system policy evaluation with greedy improvement (keeping the current action on ties within $10^{-12}$), verifies agreement with Task 1, prints **Table 1**, and generates `policy_iteration.pdf` (**Figure 2**).
- `task3_mc_control.py` — **Task 3 (First-Visit Monte Carlo Control):** Trains three policies over $20{,}000$ episodes each—Exploring Starts (seed `101`) and on-policy $\varepsilon$-greedy with $\varepsilon=0.05$ (seed `202`) and $\varepsilon=0.25$ (seed `303`)—evaluates frozen checkpoint policies under the exact market law to generate `exploration_sensitivity.pdf` (**Figure 3**), and evaluates the final ES greedy and $\varepsilon=0.05$ policies on $N=10{,}000$ fresh episodes from $x_0$ (seed `999`) to print **Table 2**.
- `requirements.txt` — Python package dependencies.

## Dependencies & Setup

Requires **Python 3.10+** with `numpy` and `matplotlib`.

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Exact Commands to Reproduce Results

Run each task independently from the repository root:

```bash
# Task 1: Value Iteration -> generates value_iteration.pdf (Figure 1)
python3 task1_value_iteration.py

# Task 2: Policy Iteration -> prints Table 1 & generates policy_iteration.pdf (Figure 2)
python3 task2_policy_iteration.py

# Task 3: First-Visit MC Control -> prints Table 2 & generates exploration_sensitivity.pdf (Figure 3)
python3 task3_mc_control.py
```

All scripts use fixed random seeds (`101`, `202`, `303`, `999`) and exact $2^{10}$ enumeration where required, so outputs and generated PDF figures are deterministically reproducible.
