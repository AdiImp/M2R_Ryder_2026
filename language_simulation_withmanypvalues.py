import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ============================================================
# PARAMETERS — change these easily
# ============================================================
ALPHA = 0.2          # probability of 0 -> 1 transition
BETA  = 0.2          # probability of 1 -> 0 transition

M     = 500          # number of traits (sites)
N     = 1000         # number of simulation repetitions per p value

# Branch lengths
T_INTERNAL  = 0.1   # branch length: root X -> internal node Y
T_L1        = 0.3   # branch length: X -> L3 (outgroup)
T_L2        = 0.3   # branch length: Y -> L1
T_L3        = 0.3   # branch length: Y -> L2

# Grid of borrowing probabilities for the recovery curve
P_VALUES = np.arange(0.0, 0.51, 0.05)   # 0, 0.05, 0.10, ..., 0.50
# ============================================================


def make_transition_matrix(alpha, beta):
    """2x2 transition matrix."""
    return np.array([
        [1 - alpha, alpha],
        [beta,      1 - beta]
    ])


def matrix_power(P, t):
    """Raise P to power t via eigendecomposition."""
    eigenvalues, eigenvectors = np.linalg.eig(P)
    P_t = eigenvectors @ np.diag(eigenvalues ** t) @ np.linalg.inv(eigenvectors)
    return np.real(np.clip(P_t, 0, 1))


def stationary_distribution(alpha, beta):
    """Stationary distribution (pi_0, pi_1)."""
    return np.array([beta / (alpha + beta), alpha / (alpha + beta)])


def simulate_clean_data(alpha, beta, M):
    """
    Simulate M binary traits down true tree T1 = ((L1, L2), L3).
        Root X
        ├── L3  (outgroup, branch T_L1)
        └── Y   (internal, branch T_INTERNAL)
            ├── L1  (branch T_L2)
            └── L2  (branch T_L3)
    Returns (3, M) array: rows = [L1, L2, L3].
    """
    P     = make_transition_matrix(alpha, beta)
    P_og  = matrix_power(P, T_L1)        # root -> L3
    P_int = matrix_power(P, T_INTERNAL)  # root -> Y
    P_s1  = matrix_power(P, T_L2)        # Y -> L1
    P_s2  = matrix_power(P, T_L3)        # Y -> L2

    pi = stationary_distribution(alpha, beta)
    root = np.random.choice([0, 1], size=M, p=pi)

    L3 = np.array([np.random.choice([0, 1], p=P_og[r])  for r in root])
    Y  = np.array([np.random.choice([0, 1], p=P_int[r]) for r in root])
    L1 = np.array([np.random.choice([0, 1], p=P_s1[y])  for y in Y])
    L2 = np.array([np.random.choice([0, 1], p=P_s2[y])  for y in Y])

    return np.vstack([L1, L2, L3])   # shape (3, M)


def perturb_data(X_clean, p):
    """Flip each entry independently with probability p."""
    flips = np.random.binomial(1, p, size=X_clean.shape)
    return (X_clean + flips) % 2


def pruning_likelihood(X, alpha, beta, tree):
    """
    Log-likelihood of X under a given topology using Felsenstein pruning.
    tree: 'T1' (L1,L2 sisters), 'T2' (L1,L3 sisters), 'T3' (L2,L3 sisters)
    """
    P     = make_transition_matrix(alpha, beta)
    P_int = matrix_power(P, T_INTERNAL)
    P_t   = matrix_power(P, T_L1)   # same terminal length for all leaves
    pi    = stationary_distribution(alpha, beta)

    if tree == 'T1':
        s1, s2, og = X[0], X[1], X[2]
    elif tree == 'T2':
        s1, s2, og = X[0], X[2], X[1]
    else:  # T3
        s1, s2, og = X[1], X[2], X[0]

    total = 0.0
    for s in range(X.shape[1]):
        # Leaf vectors
        Ls1 = np.array([1.0, 0.0]) if s1[s] == 0 else np.array([0.0, 1.0])
        Ls2 = np.array([1.0, 0.0]) if s2[s] == 0 else np.array([0.0, 1.0])
        Log = np.array([1.0, 0.0]) if og[s] == 0 else np.array([0.0, 1.0])

        # Partial likelihood at internal node Y
        L_Y = np.array([
            sum(P_t[i, j] * Ls1[j] for j in range(2)) *
            sum(P_t[i, j] * Ls2[j] for j in range(2))
            for i in range(2)
        ])

        # Partial likelihood at root
        L_X = np.array([
            sum(P_int[i, j] * L_Y[j]  for j in range(2)) *
            sum(P_t[i, j]   * Log[j] for j in range(2))
            for i in range(2)
        ])

        site_lik = sum(pi[i] * L_X[i] for i in range(2))
        total += np.log(site_lik) if site_lik > 0 else -np.inf

    return total


def run_simulation(p, alpha, beta, M, N):
    """Run N replicates at borrowing level p. Returns A(p)."""
    correct = 0
    for _ in range(N):
        X_clean = simulate_clean_data(alpha, beta, M)
        X_pert  = perturb_data(X_clean, p)
        lls = {t: pruning_likelihood(X_pert, alpha, beta, t)
               for t in ['T1', 'T2', 'T3']}
        if max(lls, key=lls.get) == 'T1':
            correct += 1
    return correct / N


def plot_recovery_curve(p_values, accuracies):
    """Plot A(p) against p and save to file."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(p_values, accuracies, 'o-', color='#185FA5',
            linewidth=2, markersize=6, label='A(p) — recovery accuracy')

    # Chance level line
    ax.axhline(1/3, color='#993C1D', linestyle='--', linewidth=1.5,
               label='Chance level (1/3)')

    # p_0.9 threshold
    p_09 = next((p for p, a in zip(p_values, accuracies) if a <= 0.9), None)
    if p_09 is not None:
        ax.axvline(p_09, color='#1D9E75', linestyle=':', linewidth=1.5,
                   label=f'$p_{{0.9}}$ ≈ {p_09:.2f}')

    ax.set_xlabel('Borrowing probability $p$', fontsize=12)
    ax.set_ylabel('Recovery accuracy $A(p)$', fontsize=12)
    ax.set_title(f'Topology recovery under borrowing noise\n'
                 f'($\\alpha={ALPHA}$, $\\beta={BETA}$, '
                 f'$M={M}$ traits, $N={N}$ replicates)', fontsize=11)

    ax.set_xlim(-0.01, 0.52)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/recovery_curve.png', dpi=150, bbox_inches='tight')
    print("Plot saved to recovery_curve.png")


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    print("=" * 55)
    print("Language Evolution — Borrowing Robustness Simulation")
    print("=" * 55)
    print(f"alpha={ALPHA}, beta={BETA} | M={M} traits | N={N} replicates")
    print(f"Branch lengths: internal={T_INTERNAL}, terminal={T_L1}")
    pi = stationary_distribution(ALPHA, BETA)
    print(f"Stationary distribution: pi_0={pi[0]:.3f}, pi_1={pi[1]:.3f}")
    print("=" * 55)

    accuracies = []
    for p in P_VALUES:
        acc = run_simulation(p, ALPHA, BETA, M, N)
        accuracies.append(acc)
        print(f"  p={p:.2f}  ->  A(p) = {acc:.3f}  ({int(acc*N)}/{N} correct)")

    plot_recovery_curve(P_VALUES, accuracies)
    print("\nDone.")
