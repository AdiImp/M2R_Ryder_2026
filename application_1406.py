import math
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.linalg import expm

# 1. The Data
counts = {
    '100': 121, '010': 134, '001': 130, '110': 14,
    '101': 12,  '011': 6,   '111': 23
}

# -----------------------------------------------
# Naive (Discrete-Time, Asymmetric) Model
# -----------------------------------------------

def likelihood_naive(outgroup, obs_F, obs_B, obs_C, alpha, beta):
    """
    Calculates the theoretical probability of a single pattern.
    alpha = P(0->1) innovation rate, beta = P(1->0) loss rate.
    Outgroup branch uses P^2 (two steps); all other branches use P (one step).
    """
    # Build the 1-step transition matrix
    P = np.array([[1 - alpha, alpha],
                  [beta,      1 - beta]])
    P2 = P @ P  # 2-step matrix for the outgroup branch

    pi_0 = beta  / (alpha + beta)   # stationary prob of state 0
    pi_1 = alpha / (alpha + beta)   # stationary prob of state 1

    total_prob = 0.0
    for r in [0, 1]:
        pi_r = pi_0 if r == 0 else pi_1 
        for y in [0, 1]:
            if outgroup == 'French':    # T1: French | (Breton, Czech)
                prob = (pi_r
                        * P2[r][obs_F]   # root -> outgroup (2 steps)
                        * P[r][y]        # root -> Y        (1 step)
                        * P[y][obs_B]    # Y -> Breton      (1 step)
                        * P[y][obs_C])   # Y -> Czech       (1 step)
            elif outgroup == 'Breton':  # T2: Breton | (French, Czech)
                prob = (pi_r
                        * P2[r][obs_B]   # root -> outgroup (2 steps)
                        * P[r][y]        # root -> Y        (1 step)
                        * P[y][obs_F]    # Y -> French      (1 step)
                        * P[y][obs_C])   # Y -> Czech       (1 step)
            elif outgroup == 'Czech':   # T3: Czech | (French, Breton)
                prob = (pi_r
                        * P2[r][obs_C]   # root -> outgroup (2 steps)
                        * P[r][y]        # root -> Y        (1 step)
                        * P[y][obs_F]    # Y -> French      (1 step)
                        * P[y][obs_B])   # Y -> Breton      (1 step)
            total_prob += prob

    return total_prob


def objective_function_naive(params, topo):
    """Calculates the total NEGATIVE log-likelihood for scipy to minimise."""
    alpha, beta = params[0], params[1]

    total_log_likelihood = 0.0
    prob_000 = likelihood_naive(topo, 0, 0, 0, alpha, beta)
    prob_000 = max(prob_000, 1e-10)  # safety floor

    for pattern, count in counts.items():
        obs_F = int(pattern[0])
        obs_B = int(pattern[1])
        obs_C = int(pattern[2])

        prob = likelihood_naive(topo, obs_F, obs_B, obs_C, alpha, beta)
        prob_conditional = prob / (1.0 - prob_000)
        prob_conditional = max(prob_conditional, 1e-10)
        total_log_likelihood += count * math.log(prob_conditional)

    return -total_log_likelihood


print("Starting Naive (Asymmetric Discrete) Maximum Likelihood Estimation...\n")

topologies = ['French', 'Breton', 'Czech']
naive_results = []

for topo in topologies:
    initial_guess = [0.10, 0.10]
    bnds = [(0.0001, 0.9999), (0.0001, 0.9999)]

    result = minimize(
        fun=objective_function_naive,
        x0=initial_guess,
        args=(topo,),
        method='L-BFGS-B',
        bounds=bnds
    )

    if result.success:
        optimal_alpha = result.x[0]
        optimal_beta  = result.x[1]
        max_log_likelihood = -result.fun

        if topo == 'French':
            tree_syntax = "T1: French | (Breton, Czech)"
        elif topo == 'Breton':
            tree_syntax = "T2: Breton | (French, Czech)"
        else:
            tree_syntax = "T3: Czech  | (French, Breton)"

        naive_results.append({
            'topology': tree_syntax,
            'alpha_hat': optimal_alpha,
            'beta_hat':  optimal_beta,
            'log_lik':   max_log_likelihood
        })
    else:
        print(f"Optimisation failed for {topo}: {result.message}")

naive_results.sort(key=lambda x: x['log_lik'], reverse=True)

print("=" * 75)
print(f"{'Rank':<5}{'Topology Structure':<32}{'alpha_hat':<13}{'beta_hat':<13}{'Log-Likelihood':<14}")
print("=" * 75)
for rank, res in enumerate(naive_results, 1):
    print(f"{rank:<5}{res['topology']:<32}{res['alpha_hat']:<13.4f}{res['beta_hat']:<13.4f}{res['log_lik']:<14.2f}")
print("=" * 75)
print()

# -----------------------------------------------
# CTMC Model
# -----------------------------------------------

def likelihood_ctmc(outgroup, obs_F, obs_B, obs_C, alpha, beta, t1, t2):
    Q = np.array([[-alpha, alpha],
                  [beta,  -beta]])

    Pt1      = expm(Q * t1)         # root -> Y
    Pt2      = expm(Q * t2)         # Y -> cherry leaves
    Pt_out   = expm(Q * (t1 + t2)) # root -> outgroup (ultrametric)

    pi_0 = beta  / (alpha + beta)
    pi_1 = alpha / (alpha + beta)

    total_prob = 0.0
    for r in [0, 1]:
        pi_r = pi_0 if r == 0 else pi_1
        for y in [0, 1]:
            if outgroup == 'French':
                prob = (pi_r * Pt_out[r][obs_F] * Pt1[r][y]
                        * Pt2[y][obs_B] * Pt2[y][obs_C])
            elif outgroup == 'Breton':
                prob = (pi_r * Pt_out[r][obs_B] * Pt1[r][y]
                        * Pt2[y][obs_F] * Pt2[y][obs_C])
            elif outgroup == 'Czech':
                prob = (pi_r * Pt_out[r][obs_C] * Pt1[r][y]
                        * Pt2[y][obs_F] * Pt2[y][obs_B])
            total_prob += prob
    return total_prob


def objective_function_ctmc(params, topo):
    alpha, t1, t2 = params 
    
    # 2. Enforce the normalisation constraint
    beta = 1.0 - alpha
    total_log_likelihood = 0.0
    prob_000 = likelihood_ctmc(topo, 0, 0, 0, alpha, beta, t1, t2)
    prob_000 = max(prob_000, 1e-10)

    for pattern, count in counts.items():
        obs_F, obs_B, obs_C = int(pattern[0]), int(pattern[1]), int(pattern[2])
        prob = likelihood_ctmc(topo, obs_F, obs_B, obs_C, alpha, beta, t1, t2)
        prob_conditional = max(prob / (1.0 - prob_000), 1e-10)
        total_log_likelihood += count * math.log(prob_conditional)

    return -total_log_likelihood

ctmc_results = []

for topo in topologies:
    # Initial guess: alpha=0.10, t1=1.0, t2=1.0
    initial_guess = [0.10, 1.0, 1.0] 
    
    # Bounds: alpha must be between 0 and 1. t1 and t2 can be anything from 0 to large (e.g., 20.0)
    bnds = [(0.0001, 0.9999), (0.0001, 20.0), (0.0001, 20.0)]

    result = minimize(
        fun=objective_function_ctmc,
        x0=initial_guess,
        args=(topo,),
        method='L-BFGS-B',
        bounds=bnds
    )

    if result.success:
        max_log_likelihood = -result.fun

        if topo == 'French':
            tree_syntax = "T1: French | (Breton, Czech)"
        elif topo == 'Breton':
            tree_syntax = "T2: Breton | (French, Czech)"
        else:
            tree_syntax = "T3: Czech  | (French, Breton)"

        ctmc_results.append({
            'topology':  tree_syntax,
            'alpha_hat': result.x[0],
            'beta_hat':  1.0 - result.x[0],
            't1_hat':    result.x[1],
            't2_hat':    result.x[2],
            'log_lik':   max_log_likelihood
        })
    else:
        print(f"Optimisation failed for {topo}: {result.message}")

ctmc_results.sort(key=lambda x: x['log_lik'], reverse=True)

print("=" * 110)
print(f"{'Rank':<5}{'Topology Structure':<32}{'alpha_hat':<11}{'beta_hat':<11}{'t1_hat':<11}{'t2_hat':<11}{'Log-Lik':<11}")
print("=" * 110)
for rank, res in enumerate(ctmc_results, 1):
    print(f"{rank:<5}{res['topology']:<32}{res['alpha_hat']:<11.4f}{res['beta_hat']:<11.4f}{res['t1_hat']:<11.4f}{res['t2_hat']:<11.4f}{res['log_lik']:<11.2f}")
print("=" * 110)
