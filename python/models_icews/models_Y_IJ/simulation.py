import pickle
from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.special import gammaln
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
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
    """Recover identifiable multiplicative DC-SBM parameters (kappa^{out}, kappa^{in}, Theta)."""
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
    partitions: np.ndarray,
    mu0_arr: np.ndarray,
    a_out_arr: np.ndarray,
    a_in_arr: np.ndarray,
    A_list: list[np.ndarray],
    r_arr: np.ndarray,
    n_ppc_draws: int = 500,
    seed: int = 999,
) -> dict:
    """Compute WAIC and draw replicated networks Y^{rep} from the posterior predictive."""
    rng = np.random.default_rng(seed)
    S, N = partitions.shape
    off_diag = ~np.eye(N, dtype=bool)
    y_obs = Y[off_diag].astype(np.float64)

    idx_sub = np.linspace(0, S - 1, min(S, n_ppc_draws), dtype=int)
    log_lik_pointwise = np.zeros((len(idx_sub), y_obs.size), dtype=np.float64)
    mu_accum = np.zeros((N, N), dtype=np.float64)

    ppc_zero_frac = []
    ppc_disp_index = []
    ppc_max_count = []
    ppc_mean_count = []
    ppc_median_count = []

    for m, s in enumerate(idx_sub):
        z_s = partitions[s]
        mu0_s = float(mu0_arr[s])
        a_out_s = a_out_arr[s]
        a_in_s = a_in_arr[s]
        A_s = A_list[s]
        r_s = float(r_arr[s])

        H_s = mu0_s + a_out_s[:, None] + a_in_s[None, :] + A_s[np.ix_(z_s, z_s)]
        mu_s = r_s * np.exp(H_s)
        mu_accum += mu_s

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

        h_clipped = np.clip(H_s[off_diag], -30.0, 20.0)
        mu_safe = r_s * np.exp(h_clipped)
        lam_rep = rng.gamma(shape=r_s, scale=mu_safe / r_s)
        y_rep = rng.poisson(lam_rep)
        ppc_zero_frac.append(np.mean(y_rep == 0))
        ppc_mean_count.append(np.mean(y_rep))
        ppc_median_count.append(np.median(y_rep))
        ppc_disp_index.append(np.var(y_rep) / (np.mean(y_rep) + 1e-12))
        ppc_max_count.append(np.max(y_rep))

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
        "obs_median": float(np.median(y_obs)),
        "obs_disp_index": float(np.var(y_obs) / np.mean(y_obs)),
        "obs_max": int(np.max(y_obs)),
        "ppc_zero_frac": np.array(ppc_zero_frac),
        "ppc_mean": np.array(ppc_mean_count),
        "ppc_median": np.array(ppc_median_count),
        "ppc_disp_index": np.array(ppc_disp_index),
        "ppc_max": np.array(ppc_max_count),
    }


def effective_sample_size(x: np.ndarray) -> float:
    """Autocorrelation-based ESS estimator."""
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
# 2. GENERATE SYNTHETIC BENCHMARK NETWORK (K_true = 5, MODERATE COUNTS)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures_sim_ch3"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PKL_PATH = BASE_DIR / "sim_ch3_m31_results.pkl"

rng_sim = np.random.default_rng(2026)

# 5 communities with heterogeneous sizes summing to N = 50
cluster_sizes_true = [14, 12, 10, 8, 6]
K_true = len(cluster_sizes_true)
N = sum(cluster_sizes_true)
z_true = np.repeat(np.arange(K_true, dtype=np.int32), cluster_sizes_true)
node_labels = [f"Node_{i+1:02d}" for i in range(N)]

# True global parameters calibrated for moderate counts (mean ~ 25-40, max < 1,000)
mu0_true = 2.15
r_true = 1.50

# Exact zero-sum node degree propensities (with clear core-periphery heterogeneity)
a_out_raw = rng_sim.normal(0.0, 0.72, size=N)
a_in_raw = 0.75 * a_out_raw + rng_sim.normal(0.0, 0.35, size=N)
a_out_true = a_out_raw - np.mean(a_out_raw)
a_in_true = a_in_raw - np.mean(a_in_raw)

# Exact zero-sum block log-contrast matrix (assortative + directional bridges)
A_raw = np.array([
    [ 1.35, -0.55, -0.35, -0.60,  0.25],
    [-0.50,  1.45, -0.45, -0.30, -0.40],
    [-0.30, -0.45,  1.50, -0.55,  0.15],
    [-0.65, -0.25, -0.50,  1.65,  0.35],
    [ 0.20, -0.35,  0.10,  0.30,  1.25],
], dtype=np.float64)
A_true = A_raw - np.mean(A_raw)

# Compute linear predictor H_true and expected counts mu_true
H_true = mu0_true + a_out_true[:, None] + a_in_true[None, :] + A_true[np.ix_(z_true, z_true)]
mu_true = r_true * np.exp(H_true)
np.fill_diagonal(mu_true, 0.0)

# Draw directed Negative Binomial counts via Gamma-Poisson mixture
off_diag = ~np.eye(N, dtype=bool)
Y = np.zeros((N, N), dtype=np.int64)
lam_true = rng_sim.gamma(shape=r_true, scale=mu_true[off_diag] / r_true)
Y[off_diag] = rng_sim.poisson(lam_true)

print("=" * 76)
print("SYNTHETIC BENCHMARK NETWORK (N = 50, K_true = 5, MODERATE COUNTS)")
print("=" * 76)
print(f"Number of nodes (N)    : {N}")
print(f"True communities (K)   : {K_true} with sizes {cluster_sizes_true}")
print(f"True mu0 / r           : mu0 = {mu0_true:.3f}, r = {r_true:.3f}")
print(f"Total simulated events : {Y.sum():,}")
print(f"Mean off-diag count    : {Y[off_diag].mean():.2f}")
print(f"Median off-diag count  : {np.median(Y[off_diag]):.2f}")
print(f"Max off-diag count     : {Y[off_diag].max():,}")
print(f"Zero fraction          : {np.mean(Y[off_diag] == 0):.3%}")
print(f"Dispersion (Var/Mean)  : {np.var(Y[off_diag]) / np.mean(Y[off_diag]):.2f}")
print("=" * 76)


# ==============================================================================
# 3. BAYESIAN POSTERIOR INFERENCE VIA C++ ENGINE (MODEL M3.1)
# ==============================================================================
move_cfg = _core.PartitionMoveConfig()
move_cfg.m_aux = 3
move_cfg.n_rgsm_scans = 10
move_cfg.do_split_merge = True

N_CHAINS = 16
pt_sampler = _core.StaticParallelTemperingSampler(
    Y,
    n_chains=N_CHAINS,
    beta_min=0.08,
    gamma=0.5,
    sigma_a=1.0,
    m0=2.0,                    # Weakly informative prior centered near moderate log-scale
    sigma_mu0=2.0,
    sigma_A=1.0,
    a_r=2.0,
    b_r=2.0,
    initial_r=1.0,
    move_cfg=move_cfg,
    seed=123,
)

# Multi-resolution Louvain initialization across chains
W_log = np.log1p(Y)
G = nx.from_numpy_array(W_log, create_using=nx.DiGraph)
resolutions = np.linspace(0.60, 1.40, N_CHAINS)
for c, res in enumerate(resolutions):
    comms = nx.community.louvain_communities(
        G, weight="weight", resolution=float(res), seed=123 + c
    )
    z_c = np.zeros(N, dtype=np.int32)
    for k, comm in enumerate(comms):
        for node in comm:
            z_c[node] = k
    pt_sampler.set_chain_initial_partition(c, z_c.tolist())

print("Running Parallel Tempering MCMC (4,000 burn-in + 30,000 sampling steps, thin=10)...")
pt_res = pt_sampler.run(n_samples=3000, burn_in=4000, thin=10, swap_every=2)
trace = pt_res.cold_trace

partitions_arr = np.asarray(trace.partitions, dtype=np.int32)
K_arr = np.asarray(trace.K, dtype=np.int32)
mu0_arr = np.asarray(trace.mu0, dtype=np.float64)
a_out_arr = np.asarray(trace.a_out, dtype=np.float64)
a_in_arr = np.asarray(trace.a_in, dtype=np.float64)
A_list = [np.asarray(mat, dtype=np.float64) for mat in trace.A]
r_arr = np.asarray(trace.r, dtype=np.float64)
swap_rates_arr = np.asarray(pt_res.swap_acceptance_rates, dtype=np.float64)
rgsm_accepted = int(trace.rgsm_accepted)
rgsm_attempted = int(trace.rgsm_attempted)
rgsm_acc_rate = float(trace.rgsm_acceptance_rate)

print("Swap acceptance rates:", np.round(swap_rates_arr, 3))


# ==============================================================================
# 4. PARAMETER RECOVERY, PARTITION ACCURACY & IDENTIFIABILITY AUDIT
# ==============================================================================
P_sim = posterior_similarity_matrix(partitions_arr)
z_vi, expected_vi_loss = min_vi_point_estimate(partitions_arr)

# Relabel z_vi in descending order of cluster size (matching z_true order [14, 12, 10, 8, 6])
unique_vi, counts_vi = np.unique(z_vi, return_counts=True)
size_order = np.argsort(-counts_vi)
relabel_map = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(unique_vi[size_order])}
z_vi = np.array([relabel_map[lbl] for lbl in z_vi], dtype=int)
K_vi = len(unique_vi)

# Partition recovery metrics vs ground truth
ari_vi = adjusted_rand_score(z_true, z_vi)
nmi_vi = normalized_mutual_info_score(z_true, z_vi)
vi_dist_true = float(_core.variation_of_information(z_true.astype(np.int32), z_vi.astype(np.int32)))

K_vals, K_counts = np.unique(K_arr, return_counts=True)
K_mode = int(K_vals[np.argmax(K_counts)])
K_ci = np.percentile(K_arr, [2.5, 97.5])

# Zero-sum constraint audit
A_sums = np.array([np.sum(A_s) for A_s in A_list])
a_out_sums = np.sum(a_out_arr, axis=1)
a_in_sums = np.sum(a_in_arr, axis=1)
max_abs_sum_A = float(np.max(np.abs(A_sums)))
max_abs_sum_aout = float(np.max(np.abs(a_out_sums)))
max_abs_sum_ain = float(np.max(np.abs(a_in_sums)))

mu0_mean = float(mu0_arr.mean())
mu0_sd = float(mu0_arr.std(ddof=1))
mu0_ci = np.percentile(mu0_arr, [2.5, 97.5])
mu0_ess = effective_sample_size(mu0_arr)

r_mean = float(r_arr.mean())
r_sd = float(r_arr.std(ddof=1))
r_ci = np.percentile(r_arr, [2.5, 97.5])
r_ess = effective_sample_size(r_arr)

a_out_mean = a_out_arr.mean(axis=0)
a_out_ci = np.percentile(a_out_arr, [2.5, 97.5], axis=0)
a_in_mean = a_in_arr.mean(axis=0)
a_in_ci = np.percentile(a_in_arr, [2.5, 97.5], axis=0)

# Continuous recovery metrics (RMSE and 95% CI empirical coverage)
rmse_a_out = float(np.sqrt(np.mean((a_out_mean - a_out_true) ** 2)))
rmse_a_in = float(np.sqrt(np.mean((a_in_mean - a_in_true) ** 2)))
cov_a_out = float(np.mean((a_out_true >= a_out_ci[0]) & (a_out_true <= a_out_ci[1])))
cov_a_in = float(np.mean((a_in_true >= a_in_ci[0]) & (a_in_true <= a_in_ci[1])))

# Align A across draws with K == K_vi to z_vi
cand_indices = np.where(K_arr == K_vi)[0]
A_stack = []
for s in cand_indices:
    z_s = partitions_arr[s]
    perm_s = np.array([int(np.bincount(z_s[z_vi == g]).argmax()) for g in range(K_vi)])
    if len(set(perm_s)) == K_vi:
        A_stack.append(A_list[s][np.ix_(perm_s, perm_s)])
A_stack = np.asarray(A_stack)
A_mean_sorted = A_stack.mean(axis=0)
A_ci_sorted = np.percentile(A_stack, [2.5, 97.5], axis=0)

rmse_A = float(np.sqrt(np.mean((A_mean_sorted - A_true) ** 2))) if A_mean_sorted.shape == A_true.shape else np.nan
cov_A = (
    float(np.mean((A_true >= A_ci_sorted[0]) & (A_true <= A_ci_sorted[1])))
    if A_mean_sorted.shape == A_true.shape
    else np.nan
)

# WAIC, PPC & Log-likelihood trace
diag_ppc = compute_waic_and_ppc(
    Y, partitions_arr, mu0_arr, a_out_arr, a_in_arr, A_list, r_arr, n_ppc_draws=500
)
corr_y_mu = float(np.corrcoef(np.log1p(Y[off_diag]), np.log1p(diag_ppc["mu_hat"][off_diag]))[0, 1])
rmse_log_mu = float(np.sqrt(np.mean((np.log1p(mu_true[off_diag]) - np.log1p(diag_ppc["mu_hat"][off_diag])) ** 2)))

y_vec = Y[off_diag].astype(np.float64)
ll_trace = np.empty(len(r_arr), dtype=np.float64)
for s in range(len(r_arr)):
    z_s = partitions_arr[s]
    r_s = float(r_arr[s])
    H_s = float(mu0_arr[s]) + a_out_arr[s][:, None] + a_in_arr[s][None, :] + A_list[s][np.ix_(z_s, z_s)]
    h_v = H_s[off_diag]
    ll_trace[s] = np.sum(
        gammaln(y_vec + r_s) - gammaln(r_s) - gammaln(y_vec + 1.0)
        + y_vec * h_v - (y_vec + r_s) * np.logaddexp(0.0, h_v)
    )
ll_ess = effective_sample_size(ll_trace)

# Save pickle bundle
with open(PKL_PATH, "wb") as f_pkl:
    pickle.dump(
        {
            "truth": {
                "z_true": z_true,
                "K_true": K_true,
                "mu0_true": mu0_true,
                "r_true": r_true,
                "a_out_true": a_out_true,
                "a_in_true": a_in_true,
                "A_true": A_true,
                "mu_true": mu_true,
                "Y": Y,
            },
            "trace": {
                "partitions": partitions_arr,
                "K": K_arr,
                "mu0": mu0_arr,
                "a_out": a_out_arr,
                "a_in": a_in_arr,
                "A": A_list,
                "r": r_arr,
                "ll_trace": ll_trace,
            },
            "summaries": {
                "P_sim": P_sim,
                "z_vi": z_vi,
                "K_vi": K_vi,
                "expected_vi_loss": expected_vi_loss,
                "ari_vi": ari_vi,
                "nmi_vi": nmi_vi,
                "vi_dist_true": vi_dist_true,
                "A_mean_sorted": A_mean_sorted,
                "diag_ppc": diag_ppc,
            },
        },
        f_pkl,
        protocol=pickle.HIGHEST_PROTOCOL,
    )
print(f"[OK] Saved simulation results to: {PKL_PATH}")


# ==============================================================================
# 5. PRINT SIMULATION BENCHMARK SUMMARY & LATEX TABLE
# ==============================================================================
print("\n" + "=" * 80)
print("SIMULATION BENCHMARK SUMMARY — STATIC NB-DC-SBM (M3.1, K_true = 5)")
print("=" * 80)
print("1. PARTITION RECOVERY & COMMUNITY COUNT:")
print(f"   Posterior K          : mean = {K_arr.mean():.3f}, mode = {K_mode} (P(K={K_mode}|Y) = {np.mean(K_arr == K_mode):.1%})")
print(f"   Min-VI estimate K_VI : {K_vi} (Expected VI loss = {expected_vi_loss:.4f} nats)")
print(f"   Recovery vs Truth    : ARI = {ari_vi:.4f} | NMI = {nmi_vi:.4f} | VI(z_VI, z_true) = {vi_dist_true:.4f} nats")
print(f"   RGSM acceptance rate : {rgsm_acc_rate:.3f} ({rgsm_accepted}/{rgsm_attempted})")
print("-" * 80)
print("2. CONTINUOUS PARAMETER RECOVERY & 95% CREDIBLE INTERVAL COVERAGE:")
print(f"   mu0 (true = {mu0_true:.3f})   : mean = {mu0_mean:.3f} (SD = {mu0_sd:.3f}) | 95% CI = [{mu0_ci[0]:.3f}, {mu0_ci[1]:.3f}] | ESS = {mu0_ess:.0f}")
print(f"   r   (true = {r_true:.3f})   : mean = {r_mean:.3f} (SD = {r_sd:.3f}) | 95% CI = [{r_ci[0]:.3f}, {r_ci[1]:.3f}] | ESS = {r_ess:.0f}")
print(f"   a_out recovery       : RMSE = {rmse_a_out:.4f} | 95% CI coverage = {cov_a_out:.1%}")
print(f"   a_in  recovery       : RMSE = {rmse_a_in:.4f} | 95% CI coverage = {cov_a_in:.1%}")
print(f"   A_gk  recovery       : RMSE = {rmse_A:.4f} | 95% CI coverage = {cov_A:.1%}")
print(f"   log(1+mu) recovery   : RMSE = {rmse_log_mu:.4f} | r_log = {corr_y_mu:.4f}")
print(f"   Zero-sum audit       : max|sum A|={max_abs_sum_A:.2e}, max|sum a_out|={max_abs_sum_aout:.2e}, max|sum a_in|={max_abs_sum_ain:.2e}")
print("-" * 80)
print("3. POSTERIOR PREDICTIVE CHECKS:")
print(f"   WAIC                 : {diag_ppc['waic']:.2f} (lppd = {diag_ppc['lppd']:.2f}, p_WAIC = {diag_ppc['p_waic']:.2f})")
print(f"   PPC Zero fraction    : obs = {diag_ppc['obs_zero_frac']:.4f} vs. rep = {diag_ppc['ppc_zero_frac'].mean():.4f}")
print(f"   PPC Mean count       : obs = {diag_ppc['obs_mean']:.2f} vs. rep = {diag_ppc['ppc_mean'].mean():.2f}")
print(f"   PPC Var / Mean       : obs = {diag_ppc['obs_disp_index']:.2f} vs. rep = {diag_ppc['ppc_disp_index'].mean():.2f}")
print("=" * 80)


# ==============================================================================
# 6. EXPORT SEPARATE PUBLICATION-QUALITY PDF FIGURES (SENTENCE-CASE TITLES)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
})

node_total_deg = Y.sum(axis=1) + Y.sum(axis=0)
order_vi = np.lexsort((-node_total_deg, z_vi))
z_vi_sorted = z_vi[order_vi]
boundaries = np.where(np.diff(z_vi_sorted) != 0)[0] + 0.5
iters = np.arange(len(r_arr))

block_edges = np.concatenate(([0], np.where(np.diff(z_vi_sorted) != 0)[0] + 1, [N]))
block_mids = 0.5 * (block_edges[:-1] + block_edges[1:] - 1)
block_short_labels = [f"C{g+1}" for g in range(K_vi)]

# ------------------------------------------------------------------------------
# FIGURE 1: Reordered log-adjacency matrix & posterior co-clustering matrix
# ------------------------------------------------------------------------------
fig1, axes1 = plt.subplots(1, 2, figsize=(12.2, 5.3), constrained_layout=True)

Y_reordered = np.log1p(Y[np.ix_(order_vi, order_vi)])
im1a = axes1[0].imshow(Y_reordered, cmap="YlGnBu", aspect="equal")
for b in boundaries:
    axes1[0].axhline(b, color="#d62728", lw=1.2)
    axes1[0].axvline(b, color="#d62728", lw=1.2)
fig1.colorbar(im1a, ax=axes1[0], fraction=0.046, pad=0.04, label="$\\log(1 + y_{i,j})$")
axes1[0].set_xticks(block_mids)
axes1[0].set_xticklabels(block_short_labels)
axes1[0].set_yticks(block_mids)
axes1[0].set_yticklabels(block_short_labels)
axes1[0].set_title(f"(a) Reordered synthetic adjacency $\\log(1+\\mathbf{{Y}})$ ($K_{{\\mathrm{{VI}}}}={K_vi}$)", pad=10)
axes1[0].set_xlabel("Receiver community / nodes $j$")
axes1[0].set_ylabel("Sender community / nodes $i$")

P_reordered = P_sim[np.ix_(order_vi, order_vi)]
im1b = axes1[1].imshow(P_reordered, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
for b in boundaries:
    axes1[1].axhline(b, color="#d62728", lw=1.1, ls="--")
    axes1[1].axvline(b, color="#d62728", lw=1.1, ls="--")
fig1.colorbar(im1b, ax=axes1[1], fraction=0.046, pad=0.04, label="$P(\\xi_i = \\xi_j \\mid \\mathbf{Y})$")
axes1[1].set_xticks(block_mids)
axes1[1].set_xticklabels(block_short_labels)
axes1[1].set_yticks(block_mids)
axes1[1].set_yticklabels(block_short_labels)
axes1[1].set_title(f"(b) Posterior co-clustering matrix $\\mathbf{{P}}$ ($\\mathrm{{ARI}}={ari_vi:.3f}$)", pad=10)
axes1[1].set_xlabel("Receiver community / nodes $j$")
axes1[1].set_ylabel("Sender community / nodes $i$")

fig1.savefig(FIG_DIR / "fig_ch3_sim_network_coclustering.pdf", bbox_inches="tight")
plt.close(fig1)

# ------------------------------------------------------------------------------
# FIGURE 2: True vs Estimated Zero-Sum Block Log-Contrasts A
# ------------------------------------------------------------------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(11.8, 5.0), constrained_layout=True)
vmax_A = max(float(np.abs(A_true).max()), float(np.abs(A_mean_sorted).max()), 1e-6)

for ax_curr, mat_curr, title_curr in [
    (axes2[0], A_true, f"(a) Ground-truth block contrasts $\\mathbf{{A}}_{{\\mathrm{{true}}}}$ ($\\mu_0 = {mu0_true:.2f}$)"),
    (axes2[1], A_mean_sorted, f"(b) Posterior mean contrasts $\\hat{{\\mathbf{{A}}}}$ ($\\hat{{\\mu}}_0 = {mu0_mean:.2f}$)"),
]:
    im = ax_curr.imshow(mat_curr, cmap="RdBu_r", vmin=-vmax_A, vmax=vmax_A)
    for r_i in range(mat_curr.shape[0]):
        for c_i in range(mat_curr.shape[1]):
            val = mat_curr[r_i, c_i]
            ax_curr.text(
                c_i, r_i, f"{val:+.2f}",
                ha="center", va="center", fontsize=9.0,
                fontweight="bold" if r_i == c_i else "normal",
                color="white" if abs(val) > 0.62 * vmax_A else "black",
            )
    fig2.colorbar(im, ax=ax_curr, fraction=0.046, pad=0.04, label="Block contrast $A_{g,k}$")
    ticks = np.arange(mat_curr.shape[0])
    labels = [f"C{g+1}" for g in range(mat_curr.shape[0])]
    ax_curr.set_xticks(ticks)
    ax_curr.set_xticklabels(labels)
    ax_curr.set_yticks(ticks)
    ax_curr.set_yticklabels(labels)
    ax_curr.set_title(title_curr, pad=10)
    ax_curr.set_xlabel("Receiver community $k$")
    ax_curr.set_ylabel("Sender community $g$")

fig2.savefig(FIG_DIR / "fig_ch3_sim_block_contrasts.pdf", bbox_inches="tight")
plt.close(fig2)

# ------------------------------------------------------------------------------
# FIGURE 3: True vs Estimated Node Degree Log-Propensities (Recovery & 95% CIs)
# ------------------------------------------------------------------------------
fig3, axes3 = plt.subplots(1, 2, figsize=(12.2, 5.2), constrained_layout=True)

for ax_curr, true_vec, mean_vec, ci_mat, sym_lbl, rmse_val, cov_val in [
    (axes3[0], a_out_true, a_out_mean, a_out_ci, "a_i^{\\mathrm{out}}", rmse_a_out, cov_a_out),
    (axes3[1], a_in_true, a_in_mean, a_in_ci, "a_i^{\\mathrm{in}}", rmse_a_in, cov_a_in),
]:
    yerr_low = mean_vec - ci_mat[0]
    yerr_high = ci_mat[1] - mean_vec
    ax_curr.errorbar(
        true_vec, mean_vec, yerr=[yerr_low, yerr_high],
        fmt="o", markersize=5.0, color="#1f77b4", ecolor="#7f7f7f",
        elinewidth=0.9, capsize=2.2, alpha=0.88, zorder=3,
    )
    lim_v = max(np.abs(true_vec).max(), np.abs(ci_mat).max()) + 0.25
    ax_curr.plot([-lim_v, lim_v], [-lim_v, lim_v], "k--", lw=1.1, alpha=0.65, label="Identity ($y = x$)", zorder=2)
    ax_curr.set_xlim(-lim_v, lim_v)
    ax_curr.set_ylim(-lim_v, lim_v)
    ax_curr.set_title(
        f"Recovery of ${sym_lbl}$ (RMSE = {rmse_val:.3f}, 95% cov. = {cov_val:.0%})",
        pad=10,
    )
    ax_curr.set_xlabel(f"True parameter ${sym_lbl}$")
    ax_curr.set_ylabel(f"Posterior mean & 95% CI $\\hat{{{sym_lbl}}}$")
    ax_curr.legend(loc="upper left")
    ax_curr.grid(True, linestyle=":", alpha=0.35)

fig3.savefig(FIG_DIR / "fig_ch3_sim_degree_recovery.pdf", bbox_inches="tight")
plt.close(fig3)

# ------------------------------------------------------------------------------
# FIGURE 4: Goodness-of-Fit & Posterior Predictive Checks (3 Panels)
# ------------------------------------------------------------------------------
fig4, axes4 = plt.subplots(1, 3, figsize=(14.6, 4.4), constrained_layout=True)

axes4[0].scatter(
    np.log1p(mu_true[off_diag]),
    np.log1p(diag_ppc["mu_hat"][off_diag]),
    s=12,
    alpha=0.32,
    color="#2ca02c",
)
max_log_m = max(np.log1p(mu_true[off_diag]).max(), np.log1p(diag_ppc["mu_hat"][off_diag]).max())
axes4[0].plot([0, max_log_m], [0, max_log_m], "k--", lw=1.2)
axes4[0].set_title(f"(a) Expected rate recovery (RMSE = {rmse_log_mu:.3f})", pad=9)
axes4[0].set_xlabel("True $\\log(1 + \\mu_{i,j}^{\\mathrm{true}})$")
axes4[0].set_ylabel("Posterior mean $\\log(1 + \\hat{\\mu}_{i,j})$")
axes4[0].grid(True, linestyle=":", alpha=0.35)

disp_vals = diag_ppc["ppc_disp_index"]
disp_cap = np.percentile(disp_vals, 99.0)
axes4[1].hist(
    np.clip(disp_vals, None, disp_cap),
    bins=24,
    color="#9467bd",
    alpha=0.78,
    edgecolor="black",
)
axes4[1].axvline(
    diag_ppc["obs_disp_index"],
    color="#d62728",
    ls="--",
    lw=2.0,
    label=f"Observed ({diag_ppc['obs_disp_index']:.1f})",
)
axes4[1].set_title("(b) PPC: Dispersion index (Var/Mean)", pad=9)
axes4[1].set_xlabel("$\\mathrm{Var}(\\mathbf{Y}^{\\mathrm{rep}}) / \\mathrm{E}(\\mathbf{Y}^{\\mathrm{rep}})$")
axes4[1].set_ylabel("Frequency")
axes4[1].legend(loc="upper right")
axes4[1].grid(True, linestyle=":", alpha=0.35)

axes4[2].hist(diag_ppc["ppc_zero_frac"], bins=18, color="#17becf", alpha=0.78, edgecolor="black")
axes4[2].axvline(
    diag_ppc["obs_zero_frac"],
    color="#d62728",
    ls="--",
    lw=2.0,
    label=f"Observed ({diag_ppc['obs_zero_frac']:.4f})",
)
axes4[2].set_title("(c) PPC: Network zero fraction", pad=9)
axes4[2].set_xlabel("Proportion of zero dyads")
axes4[2].set_ylabel("Frequency")
axes4[2].legend(loc="upper right")
axes4[2].grid(True, linestyle=":", alpha=0.35)

fig4.savefig(FIG_DIR / "fig_ch3_sim_ppc_fit.pdf", bbox_inches="tight")
plt.close(fig4)

# ------------------------------------------------------------------------------
# FIGURE 5: MCMC Convergence & Stationarity Diagnostics (4 Panels)
# ------------------------------------------------------------------------------
fig5, axes5 = plt.subplots(2, 2, figsize=(12.2, 7.8), constrained_layout=True)

axes5[0, 0].plot(iters, r_arr, color="#1f77b4", lw=0.75, alpha=0.85, label="$r^{(s)}$")
axes5[0, 0].axhline(r_mean, color="#2ca02c", lw=1.5, label=f"Mean ({r_mean:.3f})")
axes5[0, 0].axhline(r_true, color="#d62728", ls="--", lw=1.4, label=f"True ({r_true:.2f})")
axes5[0, 0].fill_between(iters, r_ci[0], r_ci[1], color="#2ca02c", alpha=0.15)
axes5[0, 0].set_title(f"(a) Dispersion parameter $r$ (ESS = {r_ess:.0f})", pad=9)
axes5[0, 0].set_xlabel("Post-burn-in draw $s$")
axes5[0, 0].set_ylabel("$r$")
axes5[0, 0].legend(loc="upper right")
axes5[0, 0].grid(True, linestyle=":", alpha=0.35)

axes5[0, 1].plot(iters, mu0_arr, color="#d95f02", lw=0.75, alpha=0.85, label="$\\mu_0^{(s)}$")
axes5[0, 1].axhline(mu0_mean, color="#1b9e77", lw=1.5, label=f"Mean ({mu0_mean:.3f})")
axes5[0, 1].axhline(mu0_true, color="#d62728", ls="--", lw=1.4, label=f"True ({mu0_true:.2f})")
axes5[0, 1].fill_between(iters, mu0_ci[0], mu0_ci[1], color="#1b9e77", alpha=0.15)
axes5[0, 1].set_title(f"(b) Global intercept $\\mu_0$ (ESS = {mu0_ess:.0f})", pad=9)
axes5[0, 1].set_xlabel("Post-burn-in draw $s$")
axes5[0, 1].set_ylabel("$\\mu_0$")
axes5[0, 1].legend(loc="upper right")
axes5[0, 1].grid(True, linestyle=":", alpha=0.35)

probs_K = K_counts / K_counts.sum()
bars = axes5[1, 0].bar(K_vals, probs_K, color="#3b7ea1", edgecolor="black", width=0.48)
for bar, p in zip(bars, probs_K):
    axes5[1, 0].text(
        bar.get_x() + bar.get_width() / 2,
        p + 0.02,
        f"{p:.1%}",
        ha="center",
        fontsize=8.8,
        fontweight="bold",
    )
axes5[1, 0].set_ylim(0, min(1.18, probs_K.max() + 0.18))
axes5[1, 0].set_xticks(np.arange(max(1, K_vals.min() - 1), K_vals.max() + 2))
axes5[1, 0].set_title("(c) Posterior distribution of cluster count $K$", pad=9)
axes5[1, 0].set_xlabel("Number of communities $K$")
axes5[1, 0].set_ylabel("$P(K \\mid \\mathbf{Y})$")
axes5[1, 0].grid(True, axis="y", linestyle=":", alpha=0.35)

axes5[1, 1].plot(iters, ll_trace, color="#2b5c8f", lw=0.75, alpha=0.85)
axes5[1, 1].axhline(
    np.mean(ll_trace),
    color="#d62728",
    ls="--",
    lw=1.5,
    label=f"Mean ({np.mean(ll_trace):.1f})",
)
axes5[1, 1].set_title(f"(d) Negative Binomial log-likelihood (ESS = {ll_ess:.0f})", pad=9)
axes5[1, 1].set_xlabel("Post-burn-in draw $s$")
axes5[1, 1].set_ylabel("$\\log p(\\mathbf{Y} \\mid \\Theta^{(s)})$")
axes5[1, 1].legend(loc="lower right")
axes5[1, 1].grid(True, linestyle=":", alpha=0.35)

fig5.savefig(FIG_DIR / "fig_ch3_sim_mcmc_convergence.pdf", bbox_inches="tight")
plt.close(fig5)

# ------------------------------------------------------------------------------
# FIGURE 6: Exact Zero-Sum Identifiability Constraints Audit
# ------------------------------------------------------------------------------
fig6, ax6 = plt.subplots(1, 1, figsize=(7.4, 4.3), constrained_layout=True)
ax6.plot(iters, A_sums, color="#1b9e77", lw=0.85, label="$\\sum_{g,k} A^{(s)}_{g,k}$")
ax6.plot(iters, a_out_sums, color="#7570b3", lw=0.85, ls="--", label="$\\sum_i a_i^{\\mathrm{out},(s)}$")
ax6.plot(iters, a_in_sums, color="#e7298a", lw=0.85, ls=":", label="$\\sum_j a_j^{\\mathrm{in},(s)}$")
ax6.axhline(0.0, color="black", lw=1.0, alpha=0.6)
ax6.set_title(
    f"Exact zero-sum identifiability audit ($\\max |\\sum A| = {max_abs_sum_A:.2e}$)",
    pad=15,
)
ax6.set_xlabel("Post-burn-in draw $s$")
ax6.set_ylabel("Numerical constraint residual")
ax6.legend(loc="upper right", frameon=True, framealpha=0.92)
ax6.grid(True, linestyle=":", alpha=0.35)

fig6.savefig(FIG_DIR / "fig_ch3_sim_identifiability.pdf", bbox_inches="tight")
plt.close(fig6)

print(f"\n[OK] Saved 6 publication-ready simulation PDF figures in: {FIG_DIR}")