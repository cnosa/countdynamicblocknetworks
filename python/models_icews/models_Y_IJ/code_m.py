import json
from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.special import gammaln
from countdynamicblocknetworks import _core


# ==============================================================================
# 1. POSTERIOR EVALUATION & SUMMARY HELPERS
# ==============================================================================
def posterior_similarity_matrix(partitions: np.ndarray) -> np.ndarray:
    """Posterior co-clustering matrix P_{i,j} = P(xi_i = xi_j | Y) of shape (N, N)."""
    return (partitions[:, :, None] == partitions[:, None, :]).mean(axis=0)


def min_vi_point_estimate(partitions: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Wade & Ghahramani (2018) minimum Variation of Information point estimate:
    pi_hat = argmin_{pi in draws} E[d_VI(pi, Pi) | Y].
    Evaluates exact d_VI distances in C++ over unique posterior partitions.
    """
    unique_parts, counts = np.unique(partitions, axis=0, return_counts=True)
    weights = counts / counts.sum()
    u_count = len(unique_parts)

    dist_mat = np.zeros((u_count, u_count), dtype=np.float64)
    for a in range(u_count):
        for b in range(a + 1, u_count):
            d = _core.variation_of_information(unique_parts[a], unique_parts[b])
            dist_mat[a, b] = d
            dist_mat[b, a] = d

    expected_loss = dist_mat @ weights
    best_idx = int(np.argmin(expected_loss))
    return unique_parts[best_idx], float(expected_loss[best_idx])


def recover_multiplicative_parameters(
    z: np.ndarray,
    mu0: float,
    a_out: np.ndarray,
    a_in: np.ndarray,
    A: np.ndarray,
    r: float,
) -> dict:
    """
    Recover identifiable multiplicative DC-SBM parameters (kappa^{out}, kappa^{in}, Theta)
    from a posterior draw via Eq. (3.5) with global intercept mu0.
    """
    K = A.shape[0]
    exp_out = np.exp(a_out)
    exp_in = np.exp(a_in)

    sum_exp_out = np.array([exp_out[z == g].sum() for g in range(K)])
    sum_exp_in = np.array([exp_in[z == k].sum() for k in range(K)])

    kappa_out = exp_out / sum_exp_out[z]
    kappa_in = exp_in / sum_exp_in[z]
    theta = r * np.exp(mu0 + A) * (sum_exp_out[:, None] * sum_exp_in[None, :])

    mu_mult = theta[np.ix_(z, z)] * (kappa_out[:, None] * kappa_in[None, :])
    return {
        "kappa_out": kappa_out,
        "kappa_in": kappa_in,
        "theta": theta,
        "mu_mult": mu_mult,
    }


def compute_waic_and_ppc(
    Y: np.ndarray,
    trace,
    n_ppc_draws: int = 400,
    seed: int = 999,
) -> dict:
    """
    Compute WAIC (Watanabe, 2010) and draw replicated networks Y^{rep}
    from the posterior predictive distribution.
    """
    rng = np.random.default_rng(seed)
    S, N = trace.partitions.shape
    off_diag = ~np.eye(N, dtype=bool)
    y_obs = Y[off_diag].astype(np.float64)

    idx_sub = np.linspace(0, S - 1, min(S, n_ppc_draws), dtype=int)
    log_lik_pointwise = np.zeros((len(idx_sub), y_obs.size), dtype=np.float64)
    mu_accum = np.zeros((N, N), dtype=np.float64)

    ppc_zero_frac = []
    ppc_disp_index = []
    ppc_max_count = []
    ppc_mean_count = []

    for m, s in enumerate(idx_sub):
        z_s = trace.partitions[s]
        mu0_s = float(trace.mu0[s])
        a_out_s = trace.a_out[s]
        a_in_s = trace.a_in[s]
        A_s = trace.A[s]
        r_s = float(trace.r[s])

        H_s = mu0_s + a_out_s[:, None] + a_in_s[None, :] + A_s[np.ix_(z_s, z_s)]
        mu_s = r_s * np.exp(H_s)
        mu_accum += mu_s

        # Pointwise Negative Binomial log-likelihood
        h_vec = H_s[off_diag]
        log1pexp_h = np.logaddexp(0.0, h_vec)
        ll_vec = (
            gammaln(y_obs + r_s)
            - gammaln(r_s)
            - gammaln(y_obs + 1.0)
            + y_obs * h_vec
            - (y_obs + r_s) * log1pexp_h
        )
        log_lik_pointwise[m] = ll_vec

        # Posterior predictive draw Y^{rep}
        h_clipped = np.clip(H_s[off_diag], -30.0, 20.0)
        mu_safe = r_s * np.exp(h_clipped)
        lam_rep = rng.gamma(shape=r_s, scale=mu_safe / r_s)
        y_rep = rng.poisson(lam_rep)
        ppc_zero_frac.append(np.mean(y_rep == 0))
        ppc_mean_count.append(np.mean(y_rep))
        ppc_disp_index.append(np.var(y_rep) / (np.mean(y_rep) + 1e-12))
        ppc_max_count.append(np.max(y_rep))

    # WAIC = -2 * (lppd - p_WAIC)
    max_ll = np.max(log_lik_pointwise, axis=0)
    lppd = np.sum(max_ll + np.log(np.mean(np.exp(log_lik_pointwise - max_ll), axis=0)))
    p_waic = np.sum(np.var(log_lik_pointwise, axis=0, ddof=1))
    waic = -2.0 * (lppd - p_waic)

    return {
        "waic": float(waic),
        "lppd": float(lppd),
        "p_waic": float(p_waic),
        "mu_hat": mu_accum / len(idx_sub),
        "obs_zero_frac": float(np.mean(y_obs == 0)),
        "obs_mean": float(np.mean(y_obs)),
        "obs_disp_index": float(np.var(y_obs) / np.mean(y_obs)),
        "obs_max": int(np.max(y_obs)),
        "ppc_zero_frac": np.array(ppc_zero_frac),
        "ppc_mean": np.array(ppc_mean_count),
        "ppc_disp_index": np.array(ppc_disp_index),
        "ppc_max": np.array(ppc_max_count),
    }


def effective_sample_size(x: np.ndarray) -> float:
    """Autocorrelation-based Effective Sample Size (ESS) estimator."""
    n = len(x)
    x_c = x - np.mean(x)
    var = np.var(x_c)
    if var < 1e-12:
        return float(n)
    acf = np.correlate(x_c, x_c, mode="full")[n - 1 :] / (var * n)
    tau = 1.0
    for k in range(1, n // 2):
        if acf[k] <= 0.0:
            break
        tau += 2.0 * acf[k]
    return float(n / tau)


# ==============================================================================
# 2. LOAD EMPIRICAL AGGREGATED DYADIC NETWORK Y^{I,J} (ICEWS TOP 50)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures_yij"
FIG_DIR.mkdir(parents=True, exist_ok=True)

with open(BASE_DIR / "ICEWS_top50_projections_metadata.json", "r", encoding="utf-8") as f:
    proj_meta = json.load(f)

countries = proj_meta["countries"]
N = len(countries)

npz_ij = np.load(BASE_DIR / "ICEWS_top50_proj_IJ.npz", allow_pickle=True)
Y = npz_ij["A"].item().toarray().astype(np.int64)
np.fill_diagonal(Y, 0)  # Ensure zero diagonal

off_diag = ~np.eye(N, dtype=bool)

print("=" * 76)
print("EMPIRICAL ICEWS AGGREGATED DYADIC NETWORK Y^{I,J} (TOP 50 COUNTRIES)")
print("=" * 76)
print(f"Number of nodes (N)    : {N}")
print(f"Total observed events  : {Y.sum():,}")
print(f"Mean off-diag count    : {Y[off_diag].mean():.2f}")
print(f"Median off-diag count  : {np.median(Y[off_diag]):.2f}")
print(f"Max off-diag count     : {Y[off_diag].max():,}")
print(f"Zero fraction          : {np.mean(Y[off_diag] == 0):.3%}")
print(f"Dispersion (Var/Mean)  : {np.var(Y[off_diag]) / np.mean(Y[off_diag]):.2f}")
print("=" * 76)


# ==============================================================================
# 3. BAYESIAN POSTERIOR INFERENCE VIA C++ ENGINE (CHAPTER 3: MODEL M3.1)
# ==============================================================================
move_cfg = _core.PartitionMoveConfig()
move_cfg.m_aux = 3             # Auxiliary components for Neal's Alg. 8
move_cfg.n_rgsm_scans = 12     # Restricted Gibbs scans for RGSM split-merge
move_cfg.do_split_merge = True

N_CHAINS = 24
pt_sampler = _core.StaticParallelTemperingSampler(
    Y,
    n_chains=N_CHAINS,
    beta_min=0.05,             # Fine temperature spacing in the cold regime
    gamma=0.5,
    sigma_a=1.0,
    m0=6.4,                    # Anchored near empirical log-scale
    sigma_mu0=2.0,             # Diffuse prior reducing ridge friction with A and r
    sigma_A=1.0,               # Allows strong block contrasts without heavy shrinkage
    a_r=2.0,
    b_r=2.0,
    initial_r=1.04,            # Initialized near stationary dispersion mode
    move_cfg=move_cfg,
    seed=42,
)

# Multi-resolution Louvain initialization across all 24 chains
W_log = np.log1p(Y)
G = nx.from_numpy_array(W_log, create_using=nx.DiGraph)
resolutions = np.linspace(0.60, 1.40, N_CHAINS)
for c, res in enumerate(resolutions):
    comms = nx.community.louvain_communities(
        G, weight="weight", resolution=float(res), seed=42 + c
    )
    z_c = np.zeros(N, dtype=np.int32)
    for k, comm in enumerate(comms):
        for node in comm:
            z_c[node] = k
    pt_sampler.set_chain_initial_partition(c, z_c.tolist())

# 5,000 raw burn-in steps + 12,500 sampling steps (2,500 thinned draws at thin=5)
pt_res = pt_sampler.run(n_samples=2500, burn_in=5000, thin=5, swap_every=2)
trace = pt_res.cold_trace
print("Swap acceptance rates:", np.round(pt_res.swap_acceptance_rates, 3))


# ==============================================================================
# 4. POSTERIOR METRICS, COMMUNITY DISCOVERY & IDENTIFIABILITY AUDIT
# ==============================================================================
P_sim = posterior_similarity_matrix(trace.partitions)
z_vi, expected_vi_loss = min_vi_point_estimate(trace.partitions)

# Relabel z_vi in descending order of cluster size (0 = largest cluster)
unique_vi, counts_vi = np.unique(z_vi, return_counts=True)
size_order = np.argsort(-counts_vi)
relabel_map = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(unique_vi[size_order])}
z_vi = np.array([relabel_map[lbl] for lbl in z_vi], dtype=int)
K_vi = len(unique_vi)

K_vals, K_counts = np.unique(trace.K, return_counts=True)
K_mode = int(K_vals[np.argmax(K_counts)])
K_ci = np.percentile(trace.K, [2.5, 97.5])

# Audit exact zero-sum identifiability constraints across all posterior draws
A_sums = np.array([np.sum(A_s) for A_s in trace.A])
a_out_sums = np.sum(trace.a_out, axis=1)
a_in_sums = np.sum(trace.a_in, axis=1)
max_abs_sum_A = float(np.max(np.abs(A_sums)))
max_abs_sum_aout = float(np.max(np.abs(a_out_sums)))
max_abs_sum_ain = float(np.max(np.abs(a_in_sums)))

mu0_mean = float(trace.mu0.mean())
mu0_sd = float(trace.mu0.std(ddof=1))
mu0_ci = np.percentile(trace.mu0, [2.5, 97.5])
mu0_ess = effective_sample_size(trace.mu0)

r_mean = float(trace.r.mean())
r_sd = float(trace.r.std(ddof=1))
r_ci = np.percentile(trace.r, [2.5, 97.5])
r_ess = effective_sample_size(trace.r)

a_out_mean = trace.a_out.mean(axis=0)
a_out_ci = np.percentile(trace.a_out, [2.5, 97.5], axis=0)
a_in_mean = trace.a_in.mean(axis=0)
a_in_ci = np.percentile(trace.a_in, [2.5, 97.5], axis=0)

# Representative posterior draw closest to z_vi among draws with K == K_vi (or K_mode)
target_K = K_vi if np.any(trace.K == K_vi) else K_mode
cand_indices = np.where(trace.K == target_K)[0]
best_s = min(
    cand_indices,
    key=lambda s: _core.variation_of_information(trace.partitions[s], z_vi),
)
z_rep = trace.partitions[best_s]
A_rep = trace.A[best_s]

# Order blocks of representative draw by cluster size
rep_vals, rep_counts = np.unique(z_rep, return_counts=True)
block_perm = rep_vals[np.argsort(-rep_counts)]
A_rep_sorted = A_rep[np.ix_(block_perm, block_perm)]

# Posterior mean of A across draws matching z_vi exactly (if available)
exact_vi_draws = [
    s for s in cand_indices if _core.variation_of_information(trace.partitions[s], z_vi) < 1e-9
]
if len(exact_vi_draws) >= 10:
    A_stack = []
    for s in exact_vi_draws:
        # Match cluster label permutation from trace.partitions[s] to z_vi
        perm_s = np.zeros(K_vi, dtype=int)
        for g_new in range(K_vi):
            node_idx = np.where(z_vi == g_new)[0][0]
            perm_s[g_new] = trace.partitions[s][node_idx]
        A_stack.append(trace.A[s][np.ix_(perm_s, perm_s)])
    A_mean_sorted = np.mean(A_stack, axis=0)
else:
    A_mean_sorted = A_rep_sorted

# Check multiplicative recovery (Eq. 3.5) on representative draw
mult_params = recover_multiplicative_parameters(
    z_rep,
    float(trace.mu0[best_s]),
    trace.a_out[best_s],
    trace.a_in[best_s],
    A_rep,
    float(trace.r[best_s]),
)
H_rep = (
    float(trace.mu0[best_s])
    + trace.a_out[best_s][:, None]
    + trace.a_in[best_s][None, :]
    + A_rep[np.ix_(z_rep, z_rep)]
)
mu_rep_add = float(trace.r[best_s]) * np.exp(H_rep)
max_reparam_err = float(np.max(np.abs(mu_rep_add[off_diag] - mult_params["mu_mult"][off_diag])))

# WAIC and Posterior Predictive Checks
diag_ppc = compute_waic_and_ppc(Y, trace, n_ppc_draws=400)
corr_y_mu = np.corrcoef(
    np.log1p(Y[off_diag]), np.log1p(diag_ppc["mu_hat"][off_diag])
)[0, 1]

# Compute log-likelihood trace
y_vec = Y[off_diag].astype(np.float64)
ll_trace = np.empty(len(trace.r), dtype=np.float64)
for s in range(len(trace.r)):
    z_s = trace.partitions[s]
    r_s = float(trace.r[s])
    H_s = (
        float(trace.mu0[s])
        + trace.a_out[s][:, None]
        + trace.a_in[s][None, :]
        + trace.A[s][np.ix_(z_s, z_s)]
    )
    h_v = H_s[off_diag]
    ll_trace[s] = np.sum(
        gammaln(y_vec + r_s)
        - gammaln(r_s)
        - gammaln(y_vec + 1.0)
        + y_vec * h_v
        - (y_vec + r_s) * np.logaddexp(0.0, h_v)
    )
ll_ess = effective_sample_size(ll_trace)

# ==============================================================================
# 5. PRINT THESIS-READY SUMMARY & LATEX TABLES
# ==============================================================================
print("\n" + "=" * 80)
print("POSTERIOR SUMMARY — STATIC NB-DC-SBM (M3.1) ON ICEWS Y^{I,J}")
print("=" * 80)
print("1. POSTERIOR COMMUNITY STRUCTURE:")
print(
    f"   Posterior K          : mean = {trace.K.mean():.3f}, mode = {K_mode} "
    f"(P(K={K_mode}|Y) = {np.mean(trace.K == K_mode):.1%}), 95% CI = [{K_ci[0]:.0f}, {K_ci[1]:.0f}]"
)
dist_str = ", ".join([f"K={k}: {c / len(trace.K):.1%}" for k, c in zip(K_vals, K_counts)])
print(f"   Posterior K PMF      : {dist_str}")
print(f"   Min-VI estimate K_VI : {K_vi} clusters (Expected VI loss = {expected_vi_loss:.4f} nats)")
print(
    f"   RGSM acceptance rate : {trace.rgsm_acceptance_rate:.3f} "
    f"({trace.rgsm_accepted}/{trace.rgsm_attempted})"
)
print("-" * 80)
print("2. DISCOVERED COUNTRY COMMUNITIES (MIN-VI POINT ESTIMATE):")
node_total_deg = Y.sum(axis=1) + Y.sum(axis=0)
for g in range(K_vi):
    members_idx = np.where(z_vi == g)[0]
    members_idx = members_idx[np.argsort(-node_total_deg[members_idx])]
    member_names = [countries[idx] for idx in members_idx]
    print(f"   Cluster {g+1} (n={len(member_names)}): {', '.join(member_names)}")
print("-" * 80)
print("3. CONTINUOUS PARAMETERS, CONVERGENCE & IDENTIFIABILITY AUDIT:")
print(
    f"   Global intercept mu0 : mean = {mu0_mean:.3f} (SD = {mu0_sd:.3f}) | "
    f"95% CI = [{mu0_ci[0]:.3f}, {mu0_ci[1]:.3f}] | ESS = {mu0_ess:.0f}"
)
print(
    f"   Dispersion r         : mean = {r_mean:.3f} (SD = {r_sd:.3f}) | "
    f"95% CI = [{r_ci[0]:.3f}, {r_ci[1]:.3f}] | ESS = {r_ess:.0f}"
)
print(
    f"   Log-likelihood       : mean = {ll_trace.mean():.2f} (SD = {ll_trace.std(ddof=1):.2f}) | "
    f"ESS = {ll_ess:.0f}"
)
print(f"   max_s |sum A^(s)|    : {max_abs_sum_A:.3e}")
print(f"   max_s |sum a_out^(s)|: {max_abs_sum_aout:.3e}")
print(f"   max_s |sum a_in^(s)| : {max_abs_sum_ain:.3e}")
print(f"   Eq. 3.5 check        : max|mu_add - mu_mult| = {max_reparam_err:.2e}")
print("-" * 80)
print("4. TOP 10 COUNTRIES BY ESTIMATED DEGREE PROPENSITIES (a_out, a_in):")
top10_idx = np.argsort(-node_total_deg)[:10]
for rank, idx in enumerate(top10_idx, 1):
    print(
        f"   {rank:2d}. {countries[idx]:<28s} (Cluster {z_vi[idx]+1}) | "
        f"a_out = {a_out_mean[idx]:+.3f} [{a_out_ci[0, idx]:+.3f}, {a_out_ci[1, idx]:+.3f}] | "
        f"a_in = {a_in_mean[idx]:+.3f} [{a_in_ci[0, idx]:+.3f}, {a_in_ci[1, idx]:+.3f}]"
    )
print("-" * 80)
print("5. PREDICTIVE CRITERIA & POSTERIOR PREDICTIVE CHECKS:")
print(
    f"   WAIC                 : {diag_ppc['waic']:.2f} "
    f"(lppd = {diag_ppc['lppd']:.2f}, p_WAIC = {diag_ppc['p_waic']:.2f})"
)
print(f"   In-sample Corr       : r(log(1+Y), log(1+E[mu|Y])) = {corr_y_mu:.4f}")
print(
    f"   PPC Zero fraction    : obs = {diag_ppc['obs_zero_frac']:.4f} vs. "
    f"rep = {diag_ppc['ppc_zero_frac'].mean():.4f} "
    f"[{np.percentile(diag_ppc['ppc_zero_frac'], 2.5):.4f}, {np.percentile(diag_ppc['ppc_zero_frac'], 97.5):.4f}]"
)
print(
    f"   PPC Mean count       : obs = {diag_ppc['obs_mean']:.1f} vs. "
    f"rep = {diag_ppc['ppc_mean'].mean():.1f} "
    f"[{np.percentile(diag_ppc['ppc_mean'], 2.5):.1f}, {np.percentile(diag_ppc['ppc_mean'], 97.5):.1f}]"
)
print(
    f"   PPC Var / Mean       : obs = {diag_ppc['obs_disp_index']:.1f} vs. "
    f"rep = {diag_ppc['ppc_disp_index'].mean():.1f} "
    f"[{np.percentile(diag_ppc['ppc_disp_index'], 2.5):.1f}, {np.percentile(diag_ppc['ppc_disp_index'], 97.5):.1f}]"
)
print("=" * 80)

# Print ready-to-paste LaTeX table for Chapter 3
print("\n% --- READY-TO-PASTE LATEX SUMMARY TABLE (CHAPTER 3) ---")
print(r"\begin{table}[htbp]")
print(r"\centering")
print(r"\caption{Posterior parameter estimates, convergence diagnostics, and posterior predictive checks for the static NB-DC-SBM (\textbf{M3.1}) on the aggregated ICEWS network $\mathcal{Y}^{\{I,J\}}$ ($N = 50$).}")
print(r"\label{tab:icews_ij_posterior_summary}")
print(r"\begin{tabular}{@{}lcccc@{}}")
print(r"\toprule")
print(r"\textbf{Quantity / Metric} & \textbf{Posterior Mean / Obs.} & \textbf{Posterior SD} & \textbf{95\% Credible Interval} & \textbf{ESS / Note} \\")
print(r"\midrule")
print(f"Global intercept ($\\mu_0$) & ${mu0_mean:.3f}$ & ${mu0_sd:.3f}$ & $[{mu0_ci[0]:.3f},\\, {mu0_ci[1]:.3f}]$ & $\\mathrm{{ESS}} = {mu0_ess:.0f}$ \\\\")
print(f"Dispersion ($r$) & ${r_mean:.3f}$ & ${r_sd:.3f}$ & $[{r_ci[0]:.3f},\\, {r_ci[1]:.3f}]$ & $\\mathrm{{ESS}} = {r_ess:.0f}$ \\\\")
print(f"Number of communities ($K$) & ${trace.K.mean():.3f}$ & ${trace.K.std(ddof=1):.3f}$ & $[{K_ci[0]:.0f},\\, {K_ci[1]:.0f}]$ & $K_{{\\mathrm{{VI}}}} = {K_vi}$ ($P(K={K_mode}\\mid\\mathbf{{Y}}) = {100*np.mean(trace.K==K_mode):.1f}\\%$) \\\\")
print(f"Log-likelihood $\\log p(\\mathbf{{Y}}\\mid\\Theta)$ & ${ll_trace.mean():.2f}$ & ${ll_trace.std(ddof=1):.2f}$ & $[{np.percentile(ll_trace, 2.5):.2f},\\, {np.percentile(ll_trace, 97.5):.2f}]$ & $\\mathrm{{ESS}} = {ll_ess:.0f}$ \\\\")
print(r"\midrule")
print(f"WAIC ($\\mathrm{{lppd}} / p_{{\\mathrm{{WAIC}}}}$) & ${diag_ppc['waic']:.2f}$ & --- & --- & ${diag_ppc['lppd']:.2f} / {diag_ppc['p_waic']:.2f}$ \\\\")
print(f"In-sample correlation $r_{{\\log}}$ & ${corr_y_mu:.4f}$ & --- & --- & $\\log(1+y_{{i,j}})$ vs.\\ $\\log(1+\\hat{{\\mu}}_{{i,j}})$ \\\\")
print(f"PPC Mean dyadic count & ${diag_ppc['ppc_mean'].mean():.1f}$ & ${diag_ppc['ppc_mean'].std(ddof=1):.1f}$ & $[{np.percentile(diag_ppc['ppc_mean'], 2.5):.1f},\\, {np.percentile(diag_ppc['ppc_mean'], 97.5):.1f}]$ & $\\text{{Obs.}} = {diag_ppc['obs_mean']:.1f}$ \\\\")
print(f"PPC Dispersion ($\\mathrm{{Var}}/\\mathrm{{Mean}}$) & ${diag_ppc['ppc_disp_index'].mean():.1f}$ & ${diag_ppc['ppc_disp_index'].std(ddof=1):.1f}$ & $[{np.percentile(diag_ppc['ppc_disp_index'], 2.5):.1f},\\, {np.percentile(diag_ppc['ppc_disp_index'], 97.5):.1f}]$ & $\\text{{Obs.}} = {diag_ppc['obs_disp_index']:.1f}$ \\\\")
print(f"PPC Zero fraction & ${diag_ppc['ppc_zero_frac'].mean():.4f}$ & ${diag_ppc['ppc_zero_frac'].std(ddof=1):.4f}$ & $[{np.percentile(diag_ppc['ppc_zero_frac'], 2.5):.4f},\\, {np.percentile(diag_ppc['ppc_zero_frac'], 97.5):.4f}]$ & $\\text{{Obs.}} = {diag_ppc['obs_zero_frac']:.4f}$ \\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")


# ==============================================================================
# 6. EXPORT SEPARATE PUBLICATION-QUALITY PDF FIGURES FOR THESIS (CHAPTER 3)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.5,
})

order_vi = np.lexsort((-node_total_deg, z_vi))
z_vi_sorted = z_vi[order_vi]
boundaries = np.where(np.diff(z_vi_sorted) != 0)[0] + 0.5
iters = np.arange(len(trace.r))

short_names = {
    "Occupied Palestinian Territory": "Palestine",
    "United States": "USA",
    "United Kingdom": "UK",
    "Russian Federation": "Russia",
    "South Korea": "S. Korea",
    "North Korea": "N. Korea",
    "Saudi Arabia": "Saudi Arabia",
}

# ------------------------------------------------------------------------------
# FIGURE 1: Reordered Log-Adjacency Matrix & Posterior Co-Clustering Matrix
# ------------------------------------------------------------------------------
fig1, axes1 = plt.subplots(1, 2, figsize=(12.0, 5.2), constrained_layout=True)

Y_reordered = np.log1p(Y[np.ix_(order_vi, order_vi)])
im1a = axes1[0].imshow(Y_reordered, cmap="YlGnBu", aspect="equal")
for b in boundaries:
    axes1[0].axhline(b, color="#d62728", lw=1.2)
    axes1[0].axvline(b, color="#d62728", lw=1.2)
fig1.colorbar(im1a, ax=axes1[0], fraction=0.046, pad=0.04, label="$\\log(1 + y_{i,j})$")
axes1[0].set_title(f"(a) Reordered Adjacency $\\log(1+\\mathbf{{Y}})$ ($K_{{\\mathrm{{VI}}}}={K_vi}$)")
axes1[0].set_xlabel("Receiver countries $j$")
axes1[0].set_ylabel("Sender countries $i$")

P_reordered = P_sim[np.ix_(order_vi, order_vi)]
im1b = axes1[1].imshow(P_reordered, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
for b in boundaries:
    axes1[1].axhline(b, color="#d62728", lw=1.1, ls="--")
    axes1[1].axvline(b, color="#d62728", lw=1.1, ls="--")
fig1.colorbar(im1b, ax=axes1[1], fraction=0.046, pad=0.04, label="$P(\\xi_i = \\xi_j \\mid \\mathbf{Y})$")
axes1[1].set_title("(b) Posterior Co-Clustering Matrix $\\mathbf{P}$")
axes1[1].set_xlabel("Countries $j$")
axes1[1].set_ylabel("Countries $i$")

fig1.savefig(FIG_DIR / "fig_ch3_icews_network_coclustering.pdf", bbox_inches="tight")
plt.close(fig1)

# ------------------------------------------------------------------------------
# FIGURE 2: Zero-Sum Constrained Block Log-Contrasts A
# ------------------------------------------------------------------------------
fig2, ax2 = plt.subplots(1, 1, figsize=(6.2, 5.2), constrained_layout=True)
vmax_A = max(float(np.abs(A_mean_sorted).max()), 1e-6)
im2 = ax2.imshow(A_mean_sorted, cmap="RdBu_r", vmin=-vmax_A, vmax=vmax_A)
for r_i in range(A_mean_sorted.shape[0]):
    for c_i in range(A_mean_sorted.shape[1]):
        val = A_mean_sorted[r_i, c_i]
        ax2.text(
            c_i,
            r_i,
            f"{val:+.2f}",
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if abs(val) > 0.62 * vmax_A else "black",
        )
fig2.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Block contrast $\\hat{A}_{g,k}$")
block_ticks = np.arange(K_vi)
block_labels = [f"C{g+1} (n={np.sum(z_vi == g)})" for g in range(K_vi)]
ax2.set_xticks(block_ticks)
ax2.set_xticklabels(block_labels, rotation=25, ha="right")
ax2.set_yticks(block_ticks)
ax2.set_yticklabels(block_labels)
ax2.set_title(f"Estimated Zero-Sum Block Log-Contrasts $\\hat{{\\mathbf{{A}}}}$ ($\\hat{{\\mu}}_0 = {mu0_mean:.2f}$)")
ax2.set_xlabel("Receiver community $k$")
ax2.set_ylabel("Sender community $g$")

fig2.savefig(FIG_DIR / "fig_ch3_icews_block_contrasts.pdf", bbox_inches="tight")
plt.close(fig2)

# ------------------------------------------------------------------------------
# FIGURE 3: Node-Level Degree Heterogeneity (a^out vs a^in)
# ------------------------------------------------------------------------------
fig3, ax3 = plt.subplots(1, 1, figsize=(6.8, 5.6), constrained_layout=True)
cmap_clusters = plt.get_cmap("tab10", K_vi)
for g in range(K_vi):
    mask_g = z_vi == g
    ax3.scatter(
        a_out_mean[mask_g],
        a_in_mean[mask_g],
        color=cmap_clusters(g),
        label=f"Cluster {g+1} ($n={mask_g.sum()}$)",
        s=52,
        edgecolors="black",
        linewidths=0.6,
        alpha=0.9,
    )

lim_a = max(np.abs(a_out_mean).max(), np.abs(a_in_mean).max()) + 0.35
ax3.plot([-lim_a, lim_a], [-lim_a, lim_a], "k--", lw=1.0, alpha=0.55, label="$a_i^{\\mathrm{out}} = a_i^{\\mathrm{in}}$")
ax3.axhline(0.0, color="gray", lw=0.6, alpha=0.4)
ax3.axvline(0.0, color="gray", lw=0.6, alpha=0.4)

top_nodes = np.argsort(-node_total_deg)[:10]
for idx in top_nodes:
    lbl = short_names.get(countries[idx], countries[idx])
    ax3.annotate(
        lbl,
        (a_out_mean[idx], a_in_mean[idx]),
        fontsize=8.0,
        xytext=(4, 3),
        textcoords="offset points",
    )

ax3.set_xlim(-lim_a, lim_a)
ax3.set_ylim(-lim_a, lim_a)
ax3.set_title("Posterior Mean Node Sociability Propensities ($\\hat{a}_i^{\\mathrm{out}}$ vs.\\ $\\hat{a}_i^{\\mathrm{in}}$)")
ax3.set_xlabel("Sender propensity $\\hat{a}_i^{\\mathrm{out}}$")
ax3.set_ylabel("Receiver propensity $\\hat{a}_i^{\\mathrm{in}}$")
ax3.legend(loc="upper left", frameon=True)

fig3.savefig(FIG_DIR / "fig_ch3_icews_degree_effects.pdf", bbox_inches="tight")
plt.close(fig3)

# ------------------------------------------------------------------------------
# FIGURE 4: Goodness-of-Fit & Posterior Predictive Checks (3 Panels)
# ------------------------------------------------------------------------------
fig4, axes4 = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

# (a) Observed vs Posterior Mean
axes4[0].scatter(
    np.log1p(Y[off_diag]),
    np.log1p(diag_ppc["mu_hat"][off_diag]),
    s=10,
    alpha=0.28,
    color="#2ca02c",
)
max_log_y = max(np.log1p(Y[off_diag]).max(), np.log1p(diag_ppc["mu_hat"][off_diag]).max())
axes4[0].plot([0, max_log_y], [0, max_log_y], "k--", lw=1.2)
axes4[0].set_title(f"(a) In-Sample Fit ($r = {corr_y_mu:.3f}$)")
axes4[0].set_xlabel("Observed $\\log(1 + y_{i,j})$")
axes4[0].set_ylabel("Posterior mean $\\log(1 + \\hat{\\mu}_{i,j})$")

# (b) PPC Dispersion Index
axes4[1].hist(diag_ppc["ppc_disp_index"], bins=24, color="#9467bd", alpha=0.78, edgecolor="black")
axes4[1].axvline(
    diag_ppc["obs_disp_index"],
    color="#d62728",
    ls="--",
    lw=2.0,
    label=f"Observed ({diag_ppc['obs_disp_index']:.1f})",
)
axes4[1].set_title("(b) PPC: Dispersion Index (Var/Mean)")
axes4[1].set_xlabel("$\\mathrm{Var}(\\mathbf{Y}^{\\mathrm{rep}}) / \\mathrm{E}(\\mathbf{Y}^{\\mathrm{rep}})$")
axes4[1].set_ylabel("Frequency")
axes4[1].legend(loc="upper right")

# (c) PPC Zero Fraction
axes4[2].hist(diag_ppc["ppc_zero_frac"], bins=18, color="#17becf", alpha=0.78, edgecolor="black")
axes4[2].axvline(
    diag_ppc["obs_zero_frac"],
    color="#d62728",
    ls="--",
    lw=2.0,
    label=f"Observed ({diag_ppc['obs_zero_frac']:.4f})",
)
axes4[2].set_title("(c) PPC: Network Zero Fraction")
axes4[2].set_xlabel("Proportion of zero dyads")
axes4[2].set_ylabel("Frequency")
axes4[2].legend(loc="upper right")

fig4.savefig(FIG_DIR / "fig_ch3_icews_ppc_fit.pdf", bbox_inches="tight")
plt.close(fig4)

# ------------------------------------------------------------------------------
# FIGURE 5: MCMC Convergence & Stationarity Diagnostics (4 Panels)
# ------------------------------------------------------------------------------
fig5, axes5 = plt.subplots(2, 2, figsize=(12.0, 7.6), constrained_layout=True)

# (a) Dispersion r
axes5[0, 0].plot(iters, trace.r, color="#1f77b4", lw=0.8, alpha=0.85, label="$r^{(s)}$")
axes5[0, 0].axhline(r_mean, color="#2ca02c", lw=1.4, label=f"Mean ({r_mean:.3f})")
axes5[0, 0].fill_between(iters, r_ci[0], r_ci[1], color="#2ca02c", alpha=0.15)
axes5[0, 0].set_title(f"(a) Dispersion Parameter $r$ (ESS = {r_ess:.0f})")
axes5[0, 0].set_xlabel("Post-burn-in draw $s$")
axes5[0, 0].set_ylabel("$r$")
axes5[0, 0].legend(loc="upper right")

# (b) Global Intercept mu0
axes5[0, 1].plot(iters, trace.mu0, color="#d95f02", lw=0.8, alpha=0.85, label="$\\mu_0^{(s)}$")
axes5[0, 1].axhline(mu0_mean, color="#1b9e77", lw=1.4, label=f"Mean ({mu0_mean:.3f})")
axes5[0, 1].fill_between(iters, mu0_ci[0], mu0_ci[1], color="#1b9e77", alpha=0.15)
axes5[0, 1].set_title(f"(b) Global Intercept $\\mu_0$ (ESS = {mu0_ess:.0f})")
axes5[0, 1].set_xlabel("Post-burn-in draw $s$")
axes5[0, 1].set_ylabel("$\\mu_0$")
axes5[0, 1].legend(loc="upper right")

# (c) Posterior Distribution of K
probs_K = K_counts / K_counts.sum()
bars = axes5[1, 0].bar(K_vals, probs_K, color="#3b7ea1", edgecolor="black", width=0.5)
for bar, p in zip(bars, probs_K):
    axes5[1, 0].text(bar.get_x() + bar.get_width() / 2, p + 0.02, f"{p:.1%}", ha="center", fontsize=8.5)
axes5[1, 0].set_ylim(0, min(1.18, probs_K.max() + 0.18))
axes5[1, 0].set_xticks(np.arange(max(1, K_vals.min() - 1), K_vals.max() + 2))
axes5[1, 0].set_title("(c) Posterior Distribution of Cluster Count $K$")
axes5[1, 0].set_xlabel("Number of communities $K$")
axes5[1, 0].set_ylabel("$P(K \\mid \\mathbf{Y})$")

# (d) Log-Likelihood Trace
axes5[1, 1].plot(iters, ll_trace, color="#2b5c8f", lw=0.8, alpha=0.85)
axes5[1, 1].axhline(
    np.mean(ll_trace),
    color="#d62728",
    ls="--",
    lw=1.4,
    label=f"Mean ({np.mean(ll_trace):.1f})",
)
axes5[1, 1].set_title(f"(d) Negative Binomial Log-Likelihood (ESS = {ll_ess:.0f})")
axes5[1, 1].set_xlabel("Post-burn-in draw $s$")
axes5[1, 1].set_ylabel("$\\log p(\\mathbf{Y} \\mid \\Theta^{(s)})$")
axes5[1, 1].legend(loc="lower right")

fig5.savefig(FIG_DIR / "fig_ch3_icews_mcmc_convergence.pdf", bbox_inches="tight")
plt.close(fig5)

# ------------------------------------------------------------------------------
# FIGURE 6: Exact Zero-Sum Identifiability Constraints Audit
# ------------------------------------------------------------------------------
fig6, ax6 = plt.subplots(1, 1, figsize=(7.0, 4.0), constrained_layout=True)
ax6.plot(iters, A_sums, color="#1b9e77", lw=0.9, label="$\\sum_{g,k} A^{(s)}_{g,k}$")
ax6.plot(iters, a_out_sums, color="#7570b3", lw=0.9, ls="--", label="$\\sum_i a_i^{\\mathrm{out},(s)}$")
ax6.plot(iters, a_in_sums, color="#e7298a", lw=0.9, ls=":", label="$\\sum_j a_j^{\\mathrm{in},(s)}$")
ax6.axhline(0.0, color="black", lw=1.0, alpha=0.6)
ax6.set_title(f"Exact Zero-Sum Identifiability Audit ($\\max |\\sum A| = {max_abs_sum_A:.2e}$)")
ax6.set_xlabel("Post-burn-in draw $s$")
ax6.set_ylabel("Numerical constraint residual")
ax6.legend(loc="upper right")

fig6.savefig(FIG_DIR / "fig_ch3_icews_identifiability.pdf", bbox_inches="tight")
plt.close(fig6)

print(f"\n[OK] Saved 6 publication-ready PDF figures in: {FIG_DIR}")