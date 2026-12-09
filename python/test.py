import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln
from countdynamicblocknetworks import _core


# ==============================================================================
# 1. POSTERIOR EVALUATION & SUMMARY HELPERS
# ==============================================================================
def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Compute the Adjusted Rand Index (ARI) between two node labelings."""
    n = len(labels_true)
    _, idx_t = np.unique(labels_true, return_inverse=True)
    _, idx_p = np.unique(labels_pred, return_inverse=True)
    contingency = np.zeros((idx_t.max() + 1, idx_p.max() + 1), dtype=np.int64)
    np.add.at(contingency, (idx_t, idx_p), 1)

    comb2 = lambda x: x * (x - 1) / 2.0
    sum_comb_c = np.sum(comb2(contingency))
    sum_comb_a = np.sum(comb2(contingency.sum(axis=1)))
    sum_comb_b = np.sum(comb2(contingency.sum(axis=0)))
    total_comb = comb2(n)

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    return float((sum_comb_c - expected) / (max_idx - expected + 1e-12))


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


def align_block_matrix(
    A_hat: np.ndarray, z_ref: np.ndarray, z_true: np.ndarray, K_true: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align the K_hat rows/columns of A_hat to the K_true ground-truth blocks via
    rectangular Hungarian matching, placing any extra clusters at the end.
    """
    K_hat = A_hat.shape[0]
    overlap = np.zeros((K_hat, K_true), dtype=np.int64)
    for g in range(K_hat):
        for k in range(K_true):
            overlap[g, k] = np.sum((z_ref == g) & (z_true == k))

    row_ind, col_ind = linear_sum_assignment(-overlap)
    order = np.argsort(col_ind)
    matched_hat = list(row_ind[order])
    matched_true = col_ind[order]
    unmatched_hat = [g for g in range(K_hat) if g not in matched_hat]
    perm = np.array(matched_hat + unmatched_hat, dtype=int)
    return A_hat[np.ix_(perm, perm)], perm, matched_true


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
    n_ppc_draws: int = 300,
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

        # Pointwise Negative Binomial log-likelihood (Eq. 3.7)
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
        p_nb = r_s / (r_s + mu_s[off_diag])
        y_rep = rng.negative_binomial(r_s, p_nb)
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
    """Basic autocorrelation-based Effective Sample Size (ESS) estimator."""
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
# 2. SYNTHETIC NETWORK — BALANCED-NOISE ASYMMETRIC DC-SBM
# ==============================================================================
rng = np.random.default_rng(123)

# 1. Network dimensions (mildly unbalanced groups)
group_sizes = [21, 20, 19]
K_true = len(group_sizes)
N = sum(group_sizes)
z_true = np.repeat(np.arange(K_true), group_sizes)

# 2. Global intercept & moderate zero-sum node degree heterogeneity
mu0_true = -0.10
a_out_true = rng.normal(0.0, 0.50, size=N)
a_in_true = rng.normal(0.0, 0.50, size=N)
a_out_true -= a_out_true.mean()
a_in_true -= a_in_true.mean()

# 3. Intermediate-contrast asymmetric block matrix (centered at exact zero sum)
A_raw = np.array([
    [ 0.85, -0.55, -0.30],
    [-0.45,  0.85, -0.45],
    [-0.35, -0.35,  0.75],
], dtype=float)
A_true = A_raw - A_raw.mean()

# 4. Moderate overdispersion (less extreme variance than r*=1.8)
r_true = 2.6

# 5. Linear predictor (Eq. 3.1 / 3.3)
H_true = (
    mu0_true
    + a_out_true[:, None]
    + a_in_true[None, :]
    + A_true[np.ix_(z_true, z_true)]
)

# 6. Expected counts & Negative Binomial simulation
mu_true = r_true * np.exp(H_true)
p_nb = r_true / (r_true + mu_true)
Y = rng.negative_binomial(r_true, p_nb)
np.fill_diagonal(Y, 0)

off_diag = ~np.eye(N, dtype=bool)

print("=" * 64)
print("BALANCED-NOISE ASYMMETRIC NEGATIVE BINOMIAL DC-SBM")
print("=" * 64)
print(f"Number of nodes: {N}")
print(f"True number of communities: {K_true} (sizes: {group_sizes})")
print(f"Dispersion parameter r*: {r_true}")
print(f"True sum(A*): {A_true.sum():.2e}")
print(f"Mean observed count: {Y[off_diag].mean():.3f}")
print(f"Zero fraction: {np.mean(Y[off_diag] == 0):.3f}")
print(f"SD outgoing effects: {a_out_true.std():.3f}")
print(f"SD incoming effects: {a_in_true.std():.3f}")
print("=" * 64)


# ==============================================================================
# 3. BAYESIAN POSTERIOR INFERENCE VIA C++ ENGINE (CHAPTER 3)
# ==============================================================================
move_cfg = _core.PartitionMoveConfig()
move_cfg.m_aux = 3
move_cfg.n_rgsm_scans = 10
move_cfg.do_split_merge = True

sampler = _core.StaticDCSBMSampler(
    Y,
    gamma=0.35,
    sigma_a=1.0,
    m0=0.0,
    sigma_mu0=5.0,
    sigma_A=1.25,
    a_r=1.0,
    b_r=1.0,
    initial_r=1.0,
    move_cfg=move_cfg,
    seed=42,
)
sampler.set_initial_partition(np.zeros(N, dtype=np.int32))
trace = sampler.run(n_samples=2000, burn_in=10000, thin=8)


# ==============================================================================
# 4. POSTERIOR METRICS & ZERO-SUM CONSTRAINT AUDIT
# ==============================================================================
P_sim = posterior_similarity_matrix(trace.partitions)
z_vi, expected_vi_loss = min_vi_point_estimate(trace.partitions)
vi_to_truth = _core.variation_of_information(z_vi, z_true)
ari_to_truth = adjusted_rand_index(z_true, z_vi)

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
mu0_ci = np.percentile(trace.mu0, [2.5, 97.5])
mu0_ess = effective_sample_size(trace.mu0)

r_mean = float(trace.r.mean())
r_ci = np.percentile(trace.r, [2.5, 97.5])
r_ess = effective_sample_size(trace.r)

a_out_mean = trace.a_out.mean(axis=0)
a_out_ci = np.percentile(trace.a_out, [2.5, 97.5], axis=0)
a_in_mean = trace.a_in.mean(axis=0)
a_in_ci = np.percentile(trace.a_in, [2.5, 97.5], axis=0)

cov_out = np.mean((a_out_true >= a_out_ci[0]) & (a_out_true <= a_out_ci[1]))
cov_in = np.mean((a_in_true >= a_in_ci[0]) & (a_in_true <= a_in_ci[1]))
corr_out = np.corrcoef(a_out_true, a_out_mean)[0, 1]
corr_in = np.corrcoef(a_in_true, a_in_mean)[0, 1]
rmse_out = np.sqrt(np.mean((a_out_true - a_out_mean) ** 2))
rmse_in = np.sqrt(np.mean((a_in_true - a_in_mean) ** 2))

# 1) Shift- and label-invariant dyadic block baseline B_{i,j} = mu_0 + A_{xi_i, xi_j}
B_true = mu0_true + A_true[np.ix_(z_true, z_true)]
B_post_mean = np.zeros((N, N), dtype=np.float64)
for s in range(len(trace.r)):
    z_s = trace.partitions[s]
    B_post_mean += trace.mu0[s] + trace.A[s][np.ix_(z_s, z_s)]
B_post_mean /= len(trace.r)
rmse_B_dyadic = float(np.sqrt(np.mean((B_true[off_diag] - B_post_mean[off_diag]) ** 2)))

# 2) Modal total block log-intensity (mu_0 + A) from posterior draw closest to z_vi
modal_indices = np.where(trace.K == K_mode)[0]
best_modal_s = min(
    modal_indices,
    key=lambda s: _core.variation_of_information(trace.partitions[s], z_vi),
)
A_modal_only = trace.A[best_modal_s]
total_A_modal = float(trace.mu0[best_modal_s]) + A_modal_only
total_A_true = mu0_true + A_true

A_hat_aligned, perm, matched_true = align_block_matrix(
    total_A_modal, trace.partitions[best_modal_s], z_true, K_true
)
n_matched = len(matched_true)
A_true_matched = total_A_true[np.ix_(matched_true, matched_true)]
rmse_A_matched = float(
    np.sqrt(np.mean((A_true_matched - A_hat_aligned[:n_matched, :n_matched]) ** 2))
)

# Check multiplicative recovery (Eq. 3.5) on the representative modal draw
mult_params = recover_multiplicative_parameters(
    trace.partitions[best_modal_s],
    float(trace.mu0[best_modal_s]),
    trace.a_out[best_modal_s],
    trace.a_in[best_modal_s],
    A_modal_only,
    float(trace.r[best_modal_s]),
)
H_modal = (
    float(trace.mu0[best_modal_s])
    + trace.a_out[best_modal_s][:, None]
    + trace.a_in[best_modal_s][None, :]
    + A_modal_only[np.ix_(trace.partitions[best_modal_s], trace.partitions[best_modal_s])]
)
mu_modal_add = float(trace.r[best_modal_s]) * np.exp(H_modal)
max_reparam_err = float(np.max(np.abs(mu_modal_add[off_diag] - mult_params["mu_mult"][off_diag])))

# WAIC and Posterior Predictive Checks
diag_ppc = compute_waic_and_ppc(Y, trace, n_ppc_draws=300)
corr_mu = np.corrcoef(np.log1p(mu_true[off_diag]), np.log1p(diag_ppc["mu_hat"][off_diag]))[0, 1]
rmse_mu = np.sqrt(np.mean((mu_true[off_diag] - diag_ppc["mu_hat"][off_diag]) ** 2))

print("=" * 76)
print("COMPREHENSIVE POSTERIOR DIAGNOSTICS — BALANCED-NOISE NB DC-SBM")
print("=" * 76)
print(f"Observed network (N={N}) | Mean count: {diag_ppc['obs_mean']:.2f} | "
      f"Dispersion index (Var/Mean): {diag_ppc['obs_disp_index']:.2f} | "
      f"Zero fraction: {diag_ppc['obs_zero_frac']:.1%}")
print("-" * 76)
print("1. COMMUNITY RECOVERY & POSTERIOR UNCERTAINTY IN K:")
print(f"   True K               : {K_true} (sizes: {group_sizes})")
print(f"   Posterior K          : mean = {trace.K.mean():.3f}, mode = {K_mode} "
      f"(P(K={K_mode}|Y) = {np.mean(trace.K == K_mode):.1%}), 95% CI = [{K_ci[0]:.0f}, {K_ci[1]:.0f}]")
dist_str = ", ".join([f"K={k}: {c / len(trace.K):.1%}" for k, c in zip(K_vals, K_counts)])
print(f"   Posterior K PMF      : {dist_str}")
print(f"   d_VI(Pi_VI, Pi*)     : {vi_to_truth:.4f} nats "
      f"(normalized d_VI/ln N = {vi_to_truth / np.log(N):.4f})")
print(f"   Expected VI loss     : {expected_vi_loss:.4f} nats")
print(f"   Adjusted Rand Index  : {ari_to_truth:.4f}")
print(f"   RGSM acceptance rate : {trace.rgsm_acceptance_rate:.3f} "
      f"({trace.rgsm_accepted}/{trace.rgsm_attempted})")
print("-" * 76)
print("2. ZERO-SUM IDENTIFIABILITY VERIFICATION:")
print(f"   max_s |sum_{'{g,k}'} A^(s)| : {max_abs_sum_A:.3e}  (modal draw sum = {A_modal_only.sum():.3e})")
print(f"   max_s |sum_i a_out^(s)|  : {max_abs_sum_aout:.3e}")
print(f"   max_s |sum_j a_in^(s)|   : {max_abs_sum_ain:.3e}")
print("-" * 76)
print("3. CONTINUOUS PARAMETER RECOVERY:")
print(f"   Global intercept mu0 : true = {mu0_true:.3f} | mean = {mu0_mean:.3f} | "
      f"95% CI = [{mu0_ci[0]:.3f}, {mu0_ci[1]:.3f}] | ESS = {mu0_ess:.0f}")
print(f"   Dispersion r         : true = {r_true:.3f} | mean = {r_mean:.3f} | "
      f"95% CI = [{r_ci[0]:.3f}, {r_ci[1]:.3f}] | ESS = {r_ess:.0f}")
print(f"   Out-degree a^out     : Corr = {corr_out:.4f} | RMSE = {rmse_out:.4f} | "
      f"95% CI coverage = {cov_out:.1%}")
print(f"   In-degree a^in       : Corr = {corr_in:.4f} | RMSE = {rmse_in:.4f} | "
      f"95% CI coverage = {cov_in:.1%}")
print(f"   Dyadic block B_ij    : RMSE(mu0+A_{{xi_i,xi_j}}, B*) = {rmse_B_dyadic:.4f} (invariant)")
print(f"   Aligned (mu0+A)      : RMSE({n_matched}x{n_matched}) = {rmse_A_matched:.4f} (K_mode={K_mode})")
print(f"   Expected rate mu_ij  : Corr(log(1+mu)) = {corr_mu:.4f} | RMSE = {rmse_mu:.4f}")
print(f"   Eq. 3.5 check        : max|mu_add - mu_mult| = {max_reparam_err:.2e}")
print("-" * 76)
print("4. PREDICTIVE CRITERIA & GOODNESS OF FIT:")
print(f"   WAIC                 : {diag_ppc['waic']:.2f} (lppd = {diag_ppc['lppd']:.2f}, "
      f"p_WAIC = {diag_ppc['p_waic']:.2f})")
print(f"   PPC Zero fraction    : obs = {diag_ppc['obs_zero_frac']:.3f} vs. "
      f"rep = {diag_ppc['ppc_zero_frac'].mean():.3f} "
      f"[{np.percentile(diag_ppc['ppc_zero_frac'], 2.5):.3f}, {np.percentile(diag_ppc['ppc_zero_frac'], 97.5):.3f}]")
print(f"   PPC Var / Mean       : obs = {diag_ppc['obs_disp_index']:.2f} vs. "
      f"rep = {diag_ppc['ppc_disp_index'].mean():.2f} "
      f"[{np.percentile(diag_ppc['ppc_disp_index'], 2.5):.2f}, {np.percentile(diag_ppc['ppc_disp_index'], 97.5):.2f}]")
print("=" * 76)


# ==============================================================================
# 5. 12-PANEL DIAGNOSTIC VISUALIZATION
# ==============================================================================
plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.0, "axes.titleweight": "bold"})
fig, axes = plt.subplots(3, 4, figsize=(21, 13.5), constrained_layout=True)

node_degree = Y.sum(axis=1) + Y.sum(axis=0)
order_vi = np.lexsort((-node_degree, z_vi))
z_vi_sorted = z_vi[order_vi]
boundaries = np.where(np.diff(z_vi_sorted) != 0)[0] + 0.5
iters = np.arange(len(trace.r))

# --- Panel 1: MCMC trace of dispersion r ---
ax = axes[0, 0]
ax.plot(iters, trace.r, color="#1f77b4", lw=0.8, alpha=0.85, label="Chain $r^{(s)}$")
ax.axhline(r_true, color="#d62728", ls="--", lw=1.6, label=f"True ($r^*={r_true}$)")
ax.axhline(r_mean, color="#2ca02c", ls="-", lw=1.4, label=f"Post. mean ({r_mean:.2f})")
ax.fill_between(iters, r_ci[0], r_ci[1], color="#2ca02c", alpha=0.15)
ax.set_title("1. MCMC Trace of Dispersion $r$")
ax.set_xlabel("Post-burn-in iteration")
ax.set_ylabel("$r$")
ax.legend(loc="upper right", fontsize=8)

# --- Panel 2: Posterior distribution of K ---
ax = axes[0, 1]
probs_K = K_counts / K_counts.sum()
bars = ax.bar(K_vals, probs_K, color="#3b7ea1", edgecolor="black", width=0.55)
ax.axvline(K_true, color="#d62728", ls="--", lw=1.6, label=f"$K^* = {K_true}$")
for bar, p in zip(bars, probs_K):
    ax.text(bar.get_x() + bar.get_width() / 2, p + 0.02, f"{p:.1%}", ha="center", fontsize=8.5)
ax.set_ylim(0, min(1.15, probs_K.max() + 0.16))
ax.set_xticks(np.arange(max(1, K_vals.min() - 1), K_vals.max() + 2))
ax.set_title("2. Posterior Number of Groups $K$")
ax.set_xlabel("Number of clusters $K$")
ax.set_ylabel("$P(K \\mid Y)$")
ax.legend(loc="upper right", fontsize=8.5)

# --- Panel 3: Log-adjacency matrix log(1 + Y) ordered by Pi_VI ---
ax = axes[0, 2]
Y_reordered = np.log1p(Y[np.ix_(order_vi, order_vi)])
im3 = ax.imshow(Y_reordered, cmap="YlGnBu", aspect="auto")
for b in boundaries:
    ax.axhline(b, color="#d62728", lw=1.2)
    ax.axvline(b, color="#d62728", lw=1.2)
fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.04, label="$\\log(1 + y_{i,j})$")
ax.set_title(f"3. Network $\\log(1+Y)$ by $\\hat{{\\Pi}}_{{\\mathrm{{VI}}}}$ (ARI={ari_to_truth:.2f})")
ax.set_xlabel("Receiver nodes $j$")
ax.set_ylabel("Sender nodes $i$")

# --- Panel 4: Posterior co-clustering matrix P ---
ax = axes[0, 3]
P_reordered = P_sim[np.ix_(order_vi, order_vi)]
im4 = ax.imshow(P_reordered, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
for b in boundaries:
    ax.axhline(b, color="#d62728", lw=1.2, ls="--")
    ax.axvline(b, color="#d62728", lw=1.2, ls="--")
fig.colorbar(im4, ax=ax, fraction=0.046, pad=0.04, label="$P(\\xi_i = \\xi_j \\mid Y)$")
ax.set_title("4. Posterior Co-Clustering Matrix $\\mathbf{P}$")
ax.set_xlabel("Nodes $j$")
ax.set_ylabel("Nodes $i$")

# --- Panel 5: Aligned modal total block intensity (mu0 + A) ---
ax = axes[1, 0]
vmax_A = max(np.abs(total_A_true).max(), np.abs(A_hat_aligned).max())
im5 = ax.imshow(A_hat_aligned, cmap="RdBu_r", vmin=-vmax_A, vmax=vmax_A)
for r_i in range(A_hat_aligned.shape[0]):
    for c_i in range(A_hat_aligned.shape[1]):
        if r_i < n_matched and c_i < n_matched:
            true_val = total_A_true[matched_true[r_i], matched_true[c_i]]
            true_str = f"\n({true_val:.2f})"
        else:
            true_str = "\n(extra)"
        ax.text(
            c_i,
            r_i,
            f"{A_hat_aligned[r_i, c_i]:.2f}{true_str}",
            ha="center",
            va="center",
            fontsize=7.0,
            color="white" if abs(A_hat_aligned[r_i, c_i]) > 0.65 * vmax_A else "black",
        )
if A_hat_aligned.shape[0] > n_matched:
    ax.axhline(n_matched - 0.5, color="black", ls=":", lw=1.2)
    ax.axvline(n_matched - 0.5, color="black", ls=":", lw=1.2)
fig.colorbar(im5, ax=ax, fraction=0.046, pad=0.04)
ax.set_title(f"5. Block Intensity $\\hat{{\\mu}}_0 + \\hat{{\\mathbf{{A}}}}$ ({K_mode}x{K_mode})")
ax.set_xlabel("Receiver block $k$")
ax.set_ylabel("Sender block $g$")

# --- Panel 6: Node degree propensities a^out and a^in ---
ax = axes[1, 1]
ax.errorbar(
    a_out_true,
    a_out_mean,
    yerr=[a_out_mean - a_out_ci[0], a_out_ci[1] - a_out_mean],
    fmt="o",
    ms=4,
    alpha=0.75,
    color="#1f77b4",
    ecolor="#1f77b4",
    elinewidth=0.7,
    label=f"$a^{{out}}$ (r={corr_out:.2f})",
)
ax.errorbar(
    a_in_true,
    a_in_mean,
    yerr=[a_in_mean - a_in_ci[0], a_in_ci[1] - a_in_mean],
    fmt="s",
    ms=4,
    alpha=0.75,
    color="#ff7f0e",
    ecolor="#ff7f0e",
    elinewidth=0.7,
    label=f"$a^{{in}}$ (r={corr_in:.2f})",
)
lim_a = max(np.abs(a_out_true).max(), np.abs(a_in_true).max()) + 0.3
ax.plot([-lim_a, lim_a], [-lim_a, lim_a], "k--", lw=1.2)
ax.set_title("6. Node Degree Propensities (95% CI)")
ax.set_xlabel("True value")
ax.set_ylabel("Posterior mean")
ax.legend(loc="upper left", fontsize=8)

# --- Panel 7: Expected dyadic rate mu_{i,j} fit ---
ax = axes[1, 2]
ax.scatter(
    np.log1p(mu_true[off_diag]),
    np.log1p(diag_ppc["mu_hat"][off_diag]),
    s=8,
    alpha=0.25,
    color="#2ca02c",
)
max_log_mu = max(np.log1p(mu_true[off_diag]).max(), np.log1p(diag_ppc["mu_hat"][off_diag]).max())
ax.plot([0, max_log_mu], [0, max_log_mu], "k--", lw=1.2)
ax.set_title(f"7. Expected Rate $\\log(1+\\mu_{{i,j}})$ (r={corr_mu:.3f})")
ax.set_xlabel("True $\\log(1 + \\mu^*_{i,j})$")
ax.set_ylabel("Posterior $\\log(1 + \\hat{\\mu}_{i,j})$")

# --- Panel 8: Posterior Predictive Check (Overdispersion Var/Mean) ---
ax = axes[1, 3]
ax.hist(diag_ppc["ppc_disp_index"], bins=22, color="#9467bd", alpha=0.75, edgecolor="black")
ax.axvline(
    diag_ppc["obs_disp_index"],
    color="#d62728",
    ls="--",
    lw=2.0,
    label=f"Observed ({diag_ppc['obs_disp_index']:.2f})",
)
ax.set_title("8. PPC: Dispersion Index (Var/Mean)")
ax.set_xlabel("$\\mathrm{Var}(Y^{\\mathrm{rep}}) / \\mathrm{E}(Y^{\\mathrm{rep}})$")
ax.set_ylabel("Frequency")
ax.legend(loc="upper right", fontsize=8.5)

# --- Panel 9: Joint MCMC trace of K^(s) and global intercept mu0^(s) ---
ax = axes[2, 0]
l1 = ax.step(iters, trace.K, where="post", color="#1f77b4", lw=1.0, alpha=0.85, label="$K^{(s)}$")
ax.axhline(K_true, color="#1f77b4", ls=":", lw=1.2)
ax.set_ylabel("Number of clusters $K^{(s)}$", color="#1f77b4")
ax.set_yticks(np.arange(max(1, K_vals.min()), K_vals.max() + 1))
ax.set_xlabel("Post-burn-in iteration")

ax_twin = ax.twinx()
l2 = ax_twin.plot(iters, trace.mu0, color="#d95f02", lw=0.8, alpha=0.75, label="$\\mu_0^{(s)}$")
ax_twin.axhline(mu0_true, color="#d95f02", ls="--", lw=1.2)
ax_twin.set_ylabel("Global intercept $\\mu_0^{(s)}$", color="#d95f02")
lines = l1 + l2
ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)
ax.set_title("9. MCMC Trace of $K^{(s)}$ & Intercept $\\mu_0^{(s)}$")

# --- Panel 10: Zero-sum identifiability constraint traces ---
ax = axes[2, 1]
ax.plot(iters, A_sums, color="#1b9e77", lw=0.9, label="$\\sum_{g,k} A^{(s)}_{g,k}$")
ax.plot(iters, a_out_sums, color="#7570b3", lw=0.9, ls="--", label="$\\sum_i a_i^{\\mathrm{out},(s)}$")
ax.plot(iters, a_in_sums, color="#e7298a", lw=0.9, ls=":", label="$\\sum_j a_j^{\\mathrm{in},(s)}$")
ax.axhline(0.0, color="black", lw=1.0, alpha=0.6)
ax.set_title(f"10. Zero-Sum Constraints (max $|\\sum A|={max_abs_sum_A:.1e}$)")
ax.set_xlabel("Post-burn-in iteration")
ax.set_ylabel("Constraint residual")
ax.legend(loc="upper right", fontsize=8)

# --- Panel 11: Negative Binomial log-likelihood trace ---
if hasattr(trace, "log_likelihood"):
    ll_trace = np.asarray(trace.log_likelihood)
elif hasattr(trace, "log_lik"):
    ll_trace = np.asarray(trace.log_lik)
else:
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
            gammaln(y_vec + r_s) - gammaln(r_s) - gammaln(y_vec + 1.0)
            + y_vec * h_v - (y_vec + r_s) * np.logaddexp(0.0, h_v)
        )

ax = axes[2, 2]
ax.plot(iters, ll_trace, color="#2b5c8f", lw=0.8, alpha=0.85)
ax.axhline(np.mean(ll_trace), color="#d62728", ls="--", lw=1.4,
           label=f"Mean ({np.mean(ll_trace):.1f})")
ax.set_title("11. MCMC Trace of Log-Likelihood")
ax.set_xlabel("Post-burn-in iteration")
ax.set_ylabel("$\\log p(Y \\mid \\Theta^{(s)})$")
ax.legend(loc="lower right", fontsize=8)

# --- Panel 12: Posterior Predictive Check (Zero fraction / Sparsity) ---
ax = axes[2, 3]
ax.hist(diag_ppc["ppc_zero_frac"], bins=20, color="#17becf", alpha=0.75, edgecolor="black")
ax.axvline(
    diag_ppc["obs_zero_frac"],
    color="#d62728",
    ls="--",
    lw=2.0,
    label=f"Observed ({diag_ppc['obs_zero_frac']:.3f})",
)
ax.set_title("12. PPC: Network Zero Fraction")
ax.set_xlabel("$\\mathrm{Mean}(Y^{\\mathrm{rep}}_{i,j} = 0)$")
ax.set_ylabel("Frequency")
ax.legend(loc="upper right", fontsize=8.5)

fig.suptitle(
    f"Balanced-Noise Negative Binomial Bayesian DC-SBM — N={N}, K*={K_true}, "
    f"d_VI={vi_to_truth:.3f} nats, WAIC={diag_ppc['waic']:.1f}",
    fontsize=12.5,
    fontweight="bold",
)
plt.show()