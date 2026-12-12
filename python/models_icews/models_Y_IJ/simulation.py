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
    """Wade & Ghahramani (2018) minimum Variation of Information point estimate."""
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

    ppc_zero_frac, ppc_disp_index, ppc_max_count, ppc_mean_count = [], [], [], []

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
        log_lik_pointwise[m] = (
            gammaln(y_obs + r_s)
            - gammaln(r_s)
            - gammaln(y_obs + 1.0)
            + y_obs * h_vec
            - (y_obs + r_s) * log1pexp_h
        )

        h_clipped = np.clip(H_s[off_diag], -30.0, 20.0)
        mu_safe = r_s * np.exp(h_clipped)
        lam_rep = rng.gamma(shape=r_s, scale=mu_safe / r_s)
        y_rep = rng.poisson(lam_rep)

        ppc_zero_frac.append(np.mean(y_rep == 0))
        ppc_mean_count.append(np.mean(y_rep))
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
        "obs_disp_index": float(np.var(y_obs) / np.mean(y_obs)),
        "obs_max": int(np.max(y_obs)),
        "ppc_zero_frac": np.array(ppc_zero_frac),
        "ppc_mean": np.array(ppc_mean_count),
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
# 2. SCENARIO DEFINITIONS (ASSORTATIVE, DISASSORTATIVE, CORE-PERIPHERY MIXED)
# ==============================================================================
def build_scenarios(seed: int = 2026) -> dict:
    """Define the 3 structural benchmark scenarios with exact zero-sum constraints."""
    rng = np.random.default_rng(seed)
    cluster_sizes_true = [14, 12, 10, 8, 6]
    K_true = len(cluster_sizes_true)
    N = sum(cluster_sizes_true)
    z_true = np.repeat(np.arange(K_true, dtype=np.int32), cluster_sizes_true)

    # Shared degree heterogeneity across scenarios for clean structural comparison
    a_out_raw = rng.normal(0.0, 0.72, size=N)
    a_in_raw = 0.75 * a_out_raw + rng.normal(0.0, 0.35, size=N)
    a_out_true = a_out_raw - np.mean(a_out_raw)
    a_in_true = a_in_raw - np.mean(a_in_raw)

    # Scenario 1: Assortative (original benchmark)
    A_assort = np.array([
        [ 1.35, -0.55, -0.35, -0.60,  0.25],
        [-0.50,  1.45, -0.45, -0.30, -0.40],
        [-0.30, -0.45,  1.50, -0.55,  0.15],
        [-0.65, -0.25, -0.50,  1.65,  0.35],
        [ 0.20, -0.35,  0.10,  0.30,  1.25],
    ], dtype=np.float64)

    # Scenario 2: Disassortative / Directional Cycle & Bipartite-like Flows
    # Low diagonal, strong directed off-diagonal flows (e.g., C1->C2, C2->C3, C3->C4, C4->C5, C5->C1)
    A_disassort = np.array([
        [-1.10,  1.45, -0.35,  0.90, -0.45],
        [-0.40, -1.15,  1.50, -0.30,  0.85],
        [ 0.80, -0.35, -1.05,  1.55, -0.40],
        [-0.30,  0.95, -0.45, -1.20,  1.60],
        [ 1.55, -0.40,  0.85, -0.35, -1.00],
    ], dtype=np.float64)

    # Scenario 3: Mixed Core-Periphery + Assortative Satellite
    # C1 & C2 form an interacting Core; C3 & C4 are Periphery attached to Core; C5 is an assortative bridge
    A_core_periph = np.array([
        [ 1.40,  1.15,  0.65, -0.50, -0.35],
        [ 1.10,  1.25, -0.45,  0.75,  0.20],
        [ 0.70, -0.40, -0.85, -0.75, -0.60],
        [-0.55,  0.80, -0.70, -0.90, -0.45],
        [-0.30,  0.25, -0.55, -0.40,  1.30],
    ], dtype=np.float64)

    specs = {
        "assortative": {
            "label": "Assortative",
            "mu0_true": 2.15,
            "r_true": 1.50,
            "A_raw": A_assort,
        },
        "disassortative": {
            "label": "Disassortative",
            "mu0_true": 2.10,
            "r_true": 1.50,
            "A_raw": A_disassort,
        },
        "core_periphery": {
            "label": "Core-Periphery",
            "mu0_true": 2.20,
            "r_true": 1.50,
            "A_raw": A_core_periph,
        },
    }

    scenarios = {}
    off_diag = ~np.eye(N, dtype=bool)
    for idx, (key, cfg) in enumerate(specs.items()):
        rng_sc = np.random.default_rng(seed + 100 * (idx + 1))
        A_true = cfg["A_raw"] - np.mean(cfg["A_raw"])
        mu0_t = cfg["mu0_true"]
        r_t = cfg["r_true"]

        H_true = mu0_t + a_out_true[:, None] + a_in_true[None, :] + A_true[np.ix_(z_true, z_true)]
        mu_true = r_t * np.exp(H_true)
        np.fill_diagonal(mu_true, 0.0)

        Y = np.zeros((N, N), dtype=np.int64)
        lam_true = rng_sc.gamma(shape=r_t, scale=mu_true[off_diag] / r_t)
        Y[off_diag] = rng_sc.poisson(lam_true)

        scenarios[key] = {
            "key": key,
            "label": cfg["label"],
            "N": N,
            "K_true": K_true,
            "cluster_sizes_true": cluster_sizes_true,
            "z_true": z_true,
            "mu0_true": mu0_t,
            "r_true": r_t,
            "a_out_true": a_out_true,
            "a_in_true": a_in_true,
            "A_true": A_true,
            "mu_true": mu_true,
            "Y": Y,
        }
    return scenarios


# ==============================================================================
# 3. RUN PARALLEL TEMPERING MCMC & AUDIT PER SCENARIO
# ==============================================================================
def run_scenario_inference(sc_data: dict, seed: int = 123) -> dict:
    Y = sc_data["Y"]
    N = sc_data["N"]
    z_true = sc_data["z_true"]
    A_true = sc_data["A_true"]
    mu0_true = sc_data["mu0_true"]
    r_true = sc_data["r_true"]
    a_out_true = sc_data["a_out_true"]
    a_in_true = sc_data["a_in_true"]
    mu_true = sc_data["mu_true"]
    off_diag = ~np.eye(N, dtype=bool)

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
        m0=2.0,
        sigma_mu0=2.0,
        sigma_A=1.0,
        a_r=2.0,
        b_r=2.0,
        initial_r=1.0,
        move_cfg=move_cfg,
        seed=seed,
    )

    # Multi-resolution Louvain + random perturbations (helps escape local modes in non-assortative nets)
    W_log = np.log1p(Y)
    G = nx.from_numpy_array(W_log, create_using=nx.DiGraph)
    resolutions = np.linspace(0.60, 1.40, N_CHAINS)
    rng_init = np.random.default_rng(seed)
    for c, res in enumerate(resolutions):
        if c < N_CHAINS // 2:
            comms = nx.community.louvain_communities(G, weight="weight", resolution=float(res), seed=seed + c)
            z_c = np.zeros(N, dtype=np.int32)
            for k, comm in enumerate(comms):
                for node in comm:
                    z_c[node] = k
        else:
            # Random K-block initializations to avoid assortative bias in non-assortative regimes
            k_init = rng_init.integers(3, 8)
            z_c = rng_init.integers(0, k_init, size=N, dtype=np.int32)
        pt_sampler.set_chain_initial_partition(c, z_c.tolist())

    print(f"\n>>> Running PT-MCMC for scenario: {sc_data['label']} (4,000 burn-in + 30,000 steps)...")
    pt_res = pt_sampler.run(n_samples=3000, burn_in=4000, thin=10, swap_every=2)
    trace = pt_res.cold_trace

    partitions_arr = np.asarray(trace.partitions, dtype=np.int32)
    K_arr = np.asarray(trace.K, dtype=np.int32)
    mu0_arr = np.asarray(trace.mu0, dtype=np.float64)
    a_out_arr = np.asarray(trace.a_out, dtype=np.float64)
    a_in_arr = np.asarray(trace.a_in, dtype=np.float64)
    A_list = [np.asarray(mat, dtype=np.float64) for mat in trace.A]
    r_arr = np.asarray(trace.r, dtype=np.float64)

    P_sim = posterior_similarity_matrix(partitions_arr)
    z_vi, expected_vi_loss = min_vi_point_estimate(partitions_arr)

    # Relabel z_vi in descending order of cluster size
    unique_vi, counts_vi = np.unique(z_vi, return_counts=True)
    size_order = np.argsort(-counts_vi)
    relabel_map = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(unique_vi[size_order])}
    z_vi = np.array([relabel_map[lbl] for lbl in z_vi], dtype=int)
    K_vi = len(unique_vi)

    ari_vi = float(adjusted_rand_score(z_true, z_vi))
    nmi_vi = float(normalized_mutual_info_score(z_true, z_vi))
    vi_dist_true = float(_core.variation_of_information(z_true.astype(np.int32), z_vi.astype(np.int32)))

    K_vals, K_counts = np.unique(K_arr, return_counts=True)
    K_mode = int(K_vals[np.argmax(K_counts)])
    K_mode_prob = float(np.mean(K_arr == K_mode))

    mu0_mean, mu0_sd = float(mu0_arr.mean()), float(mu0_arr.std(ddof=1))
    mu0_ci = np.percentile(mu0_arr, [2.5, 97.5])
    mu0_ess = effective_sample_size(mu0_arr)

    r_mean, r_sd = float(r_arr.mean()), float(r_arr.std(ddof=1))
    r_ci = np.percentile(r_arr, [2.5, 97.5])
    r_ess = effective_sample_size(r_arr)

    a_out_mean = a_out_arr.mean(axis=0)
    a_out_ci = np.percentile(a_out_arr, [2.5, 97.5], axis=0)
    a_in_mean = a_in_arr.mean(axis=0)
    a_in_ci = np.percentile(a_in_arr, [2.5, 97.5], axis=0)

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

    if A_mean_sorted.shape == A_true.shape:
        rmse_A = float(np.sqrt(np.mean((A_mean_sorted - A_true) ** 2)))
        cov_A = float(np.mean((A_true >= A_ci_sorted[0]) & (A_true <= A_ci_sorted[1])))
    else:
        rmse_A, cov_A = np.nan, np.nan

    diag_ppc = compute_waic_and_ppc(Y, partitions_arr, mu0_arr, a_out_arr, a_in_arr, A_list, r_arr, n_ppc_draws=500)
    corr_y_mu = float(np.corrcoef(np.log1p(Y[off_diag]), np.log1p(diag_ppc["mu_hat"][off_diag]))[0, 1])
    rmse_log_mu = float(np.sqrt(np.mean((np.log1p(mu_true[off_diag]) - np.log1p(diag_ppc["mu_hat"][off_diag])) ** 2)))

    # Log-likelihood trace for ESS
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

    return {
        "truth": sc_data,
        "trace": {
            "partitions": partitions_arr,
            "K": K_arr,
            "mu0": mu0_arr,
            "a_out": a_out_arr,
            "a_in": a_in_arr,
            "A": A_list,
            "r": r_arr,
            "ll_trace": ll_trace,
            "swap_rates": np.asarray(pt_res.swap_acceptance_rates, dtype=np.float64),
            "rgsm_acc_rate": float(trace.rgsm_acceptance_rate),
        },
        "summaries": {
            "P_sim": P_sim,
            "z_vi": z_vi,
            "K_vi": K_vi,
            "K_mean": float(K_arr.mean()),
            "K_mode": K_mode,
            "K_mode_prob": K_mode_prob,
            "expected_vi_loss": float(expected_vi_loss),
            "ari_vi": ari_vi,
            "nmi_vi": nmi_vi,
            "vi_dist_true": vi_dist_true,
            "mu0_mean": mu0_mean,
            "mu0_sd": mu0_sd,
            "mu0_ci": mu0_ci,
            "mu0_ess": mu0_ess,
            "r_mean": r_mean,
            "r_sd": r_sd,
            "r_ci": r_ci,
            "r_ess": r_ess,
            "a_out_mean": a_out_mean,
            "a_out_ci": a_out_ci,
            "a_in_mean": a_in_mean,
            "a_in_ci": a_in_ci,
            "rmse_a_out": rmse_a_out,
            "rmse_a_in": rmse_a_in,
            "cov_a_out": cov_a_out,
            "cov_a_in": cov_a_in,
            "A_mean_sorted": A_mean_sorted,
            "A_ci_sorted": A_ci_sorted,
            "rmse_A": rmse_A,
            "cov_A": cov_A,
            "rmse_log_mu": rmse_log_mu,
            "corr_y_mu": corr_y_mu,
            "ll_ess": ll_ess,
            "diag_ppc": diag_ppc,
        },
    }


# ==============================================================================
# 4. EXECUTE ALL SCENARIOS & SAVE CONSOLIDATED PKL
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures_sim_ch3"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PKL_PATH = BASE_DIR / "sim_ch3_m31_all_scenarios.pkl"

scenarios = build_scenarios(seed=2026)
all_results = {}

for idx, (sc_key, sc_data) in enumerate(scenarios.items()):
    all_results[sc_key] = run_scenario_inference(sc_data, seed=123 + idx * 50)

# Save full multi-scenario bundle in a single pickle file
with open(PKL_PATH, "wb") as f_pkl:
    pickle.dump(all_results, f_pkl, protocol=pickle.HIGHEST_PROTOCOL)
print(f"\n[OK] Consolidated multi-scenario results saved to: {PKL_PATH}")


# ==============================================================================
# 5. PRINT COMPARATIVE SUMMARY STATISTICS & LATEX TABLE
# ==============================================================================
sc_keys = ["assortative", "disassortative", "core_periphery"]

print("\n" + "=" * 102)
print("MULTI-SCENARIO SIMULATION BENCHMARK SUMMARY — STATIC NB-DC-SBM (M3.1, N = 50, K_true = 5)")
print("=" * 102)
header = f"{'Metric':<30} | {'Assortative':>21} | {'Disassortative':>21} | {'Core-Periphery':>21}"
print(header)
print("-" * 102)

def fmt_row(name, vals):
    print(f"{name:<30} | {vals[0]:>21} | {vals[1]:>21} | {vals[2]:>21}")

fmt_row("Total Events / Zero Frac.", [
    f"{all_results[k]['truth']['Y'].sum():,} / {all_results[k]['summaries']['diag_ppc']['obs_zero_frac']:.1%}"
    for k in sc_keys
])
fmt_row("Obs. Mean / Disp. (Var/Mean)", [
    f"{all_results[k]['summaries']['diag_ppc']['obs_mean']:.1f} / {all_results[k]['summaries']['diag_ppc']['obs_disp_index']:.1f}"
    for k in sc_keys
])
fmt_row("Posterior K (Mode / Prob.)", [
    f"{all_results[k]['summaries']['K_mode']} ({all_results[k]['summaries']['K_mode_prob']:.1%})"
    for k in sc_keys
])
fmt_row("Min-VI K_VI / VI Loss", [
    f"{all_results[k]['summaries']['K_vi']} ({all_results[k]['summaries']['expected_vi_loss']:.3f})"
    for k in sc_keys
])
fmt_row("ARI / NMI vs. Ground Truth", [
    f"{all_results[k]['summaries']['ari_vi']:.3f} / {all_results[k]['summaries']['nmi_vi']:.3f}"
    for k in sc_keys
])
fmt_row("mu0 Est. [95% CI]", [
    f"{all_results[k]['summaries']['mu0_mean']:.2f} [{all_results[k]['summaries']['mu0_ci'][0]:.2f},{all_results[k]['summaries']['mu0_ci'][1]:.2f}]"
    for k in sc_keys
])
fmt_row("r Est. [95% CI]", [
    f"{all_results[k]['summaries']['r_mean']:.2f} [{all_results[k]['summaries']['r_ci'][0]:.2f},{all_results[k]['summaries']['r_ci'][1]:.2f}]"
    for k in sc_keys
])
fmt_row("RMSE a_out / 95% Cov.", [
    f"{all_results[k]['summaries']['rmse_a_out']:.3f} / {all_results[k]['summaries']['cov_a_out']:.0%}"
    for k in sc_keys
])
fmt_row("RMSE a_in  / 95% Cov.", [
    f"{all_results[k]['summaries']['rmse_a_in']:.3f} / {all_results[k]['summaries']['cov_a_in']:.0%}"
    for k in sc_keys
])
fmt_row("RMSE A_gk  / 95% Cov.", [
    f"{all_results[k]['summaries']['rmse_A']:.3f} / {all_results[k]['summaries']['cov_A']:.0%}"
    for k in sc_keys
])
fmt_row("RMSE log(1+mu) / r_log", [
    f"{all_results[k]['summaries']['rmse_log_mu']:.3f} / {all_results[k]['summaries']['corr_y_mu']:.3f}"
    for k in sc_keys
])
fmt_row("PPC Mean (Obs vs. Rep)", [
    f"{all_results[k]['summaries']['diag_ppc']['obs_mean']:.1f} vs {all_results[k]['summaries']['diag_ppc']['ppc_mean'].mean():.1f}"
    for k in sc_keys
])
fmt_row("PPC Disp. (Obs vs. Rep)", [
    f"{all_results[k]['summaries']['diag_ppc']['obs_disp_index']:.1f} vs {all_results[k]['summaries']['diag_ppc']['ppc_disp_index'].mean():.1f}"
    for k in sc_keys
])
fmt_row("WAIC / Log-Lik ESS", [
    f"{all_results[k]['summaries']['diag_ppc']['waic']:.0f} / {all_results[k]['summaries']['ll_ess']:.0f}"
    for k in sc_keys
])
print("=" * 102)


# ==============================================================================
# 6. EXPORT 3 CONCRETE SYNTHESIS FIGURES (PUBLICATION-QUALITY PDF)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})

# ------------------------------------------------------------------------------
# FIGURE A: 3x3 Structural Recovery (A_true, A_hat, Posterior Co-Clustering P)
# ------------------------------------------------------------------------------
figA, axesA = plt.subplots(3, 3, figsize=(13.2, 11.8), constrained_layout=True)

for row_idx, sc_key in enumerate(sc_keys):
    res = all_results[sc_key]
    tr = res["truth"]
    sm = res["summaries"]
    sc_label = tr["label"]

    A_t = tr["A_true"]
    A_hat = sm["A_mean_sorted"]
    vmax_A = max(float(np.abs(A_t).max()), float(np.abs(A_hat).max()), 1e-6)

    # Col 0: Ground-truth A_true
    im0 = axesA[row_idx, 0].imshow(A_t, cmap="RdBu_r", vmin=-vmax_A, vmax=vmax_A)
    for r_i in range(A_t.shape[0]):
        for c_i in range(A_t.shape[1]):
            val = A_t[r_i, c_i]
            axesA[row_idx, 0].text(
                c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=8.0,
                color="white" if abs(val) > 0.62 * vmax_A else "black",
            )
    axesA[row_idx, 0].set_title(f"{sc_label}: True contrasts $\\mathbf{{A}}_{{\\mathrm{{true}}}}$")
    axesA[row_idx, 0].set_xticks(range(A_t.shape[1]))
    axesA[row_idx, 0].set_xticklabels([f"C{g+1}" for g in range(A_t.shape[1])])
    axesA[row_idx, 0].set_yticks(range(A_t.shape[0]))
    axesA[row_idx, 0].set_yticklabels([f"C{g+1}" for g in range(A_t.shape[0])])
    figA.colorbar(im0, ax=axesA[row_idx, 0], fraction=0.046, pad=0.04)

    # Col 1: Posterior mean A_hat
    im1 = axesA[row_idx, 1].imshow(A_hat, cmap="RdBu_r", vmin=-vmax_A, vmax=vmax_A)
    for r_i in range(A_hat.shape[0]):
        for c_i in range(A_hat.shape[1]):
            val = A_hat[r_i, c_i]
            axesA[row_idx, 1].text(
                c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=8.0,
                color="white" if abs(val) > 0.62 * vmax_A else "black",
            )
    rmse_a_str = f"RMSE={sm['rmse_A']:.2f}" if not np.isnan(sm["rmse_A"]) else f"K_VI={sm['K_vi']}"
    axesA[row_idx, 1].set_title(f"{sc_label}: Posterior mean $\\hat{{\\mathbf{{A}}}}$ ({rmse_a_str})")
    axesA[row_idx, 1].set_xticks(range(A_hat.shape[1]))
    axesA[row_idx, 1].set_xticklabels([f"C{g+1}" for g in range(A_hat.shape[1])])
    axesA[row_idx, 1].set_yticks(range(A_hat.shape[0]))
    axesA[row_idx, 1].set_yticklabels([f"C{g+1}" for g in range(A_hat.shape[0])])
    figA.colorbar(im1, ax=axesA[row_idx, 1], fraction=0.046, pad=0.04)

    # Col 2: Posterior co-clustering matrix P sorted by z_vi
    Y = tr["Y"]
    z_vi = sm["z_vi"]
    order_vi = np.lexsort((-(Y.sum(axis=1) + Y.sum(axis=0)), z_vi))
    z_vi_sorted = z_vi[order_vi]
    boundaries = np.where(np.diff(z_vi_sorted) != 0)[0] + 0.5
    P_reordered = sm["P_sim"][np.ix_(order_vi, order_vi)]

    im2 = axesA[row_idx, 2].imshow(P_reordered, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    for b in boundaries:
        axesA[row_idx, 2].axhline(b, color="#d62728", lw=1.0, ls="--")
        axesA[row_idx, 2].axvline(b, color="#d62728", lw=1.0, ls="--")
    axesA[row_idx, 2].set_title(f"{sc_label}: Co-clustering $\\mathbf{{P}}$ (ARI={sm['ari_vi']:.3f})")
    axesA[row_idx, 2].set_xlabel("Nodes $j$")
    axesA[row_idx, 2].set_ylabel("Nodes $i$")
    figA.colorbar(im2, ax=axesA[row_idx, 2], fraction=0.046, pad=0.04)

figA.savefig(FIG_DIR / "fig_ch3_scenarios_structure_coclustering.pdf", bbox_inches="tight")
plt.close(figA)

# ------------------------------------------------------------------------------
# FIGURE B: Continuous Parameter Calibration Across Scenarios (3 Panels)
# ------------------------------------------------------------------------------
figB, axesB = plt.subplots(1, 3, figsize=(14.4, 4.5), constrained_layout=True)
colors = {"assortative": "#1f77b4", "disassortative": "#d95f02", "core_periphery": "#1b9e77"}
markers = {"assortative": "o", "disassortative": "s", "core_periphery": "^"}

# Panel (a): Global parameters (mu0 and r) posterior CIs vs Truth
x_pos = np.arange(len(sc_keys))
for idx, sc_key in enumerate(sc_keys):
    sm = all_results[sc_key]["summaries"]
    tr = all_results[sc_key]["truth"]
    c = colors[sc_key]

    axesB[0].errorbar(
        idx - 0.12, sm["mu0_mean"],
        yerr=[[sm["mu0_mean"] - sm["mu0_ci"][0]], [sm["mu0_ci"][1] - sm["mu0_mean"]]],
        fmt="o", color=c, capsize=4, lw=1.5, label="$\\mu_0$ Post. 95% CI" if idx == 0 else ""
    )
    axesB[0].scatter(idx - 0.12, tr["mu0_true"], marker="*", s=90, color="black", zorder=5,
                     label="True value" if idx == 0 else "")

    axesB[0].errorbar(
        idx + 0.12, sm["r_mean"],
        yerr=[[sm["r_mean"] - sm["r_ci"][0]], [sm["r_ci"][1] - sm["r_mean"]]],
        fmt="s", color=c, capsize=4, lw=1.5, label="$r$ Post. 95% CI" if idx == 0 else ""
    )
    axesB[0].scatter(idx + 0.12, tr["r_true"], marker="*", s=90, color="black", zorder=5)

axesB[0].set_xticks(x_pos)
axesB[0].set_xticklabels([all_results[k]["truth"]["label"] for k in sc_keys])
axesB[0].set_ylabel("Parameter value")
axesB[0].set_title("(a) Global parameters ($\\mu_0$, $r$) vs. truth")
axesB[0].legend(loc="lower right")
axesB[0].grid(True, linestyle=":", alpha=0.4)

# Panel (b): Node degree propensities recovery across scenarios
for sc_key in sc_keys:
    sm = all_results[sc_key]["summaries"]
    tr = all_results[sc_key]["truth"]
    lbl = f"{tr['label']} (RMSE={0.5*(sm['rmse_a_out']+sm['rmse_a_in']):.2f})"
    axesB[1].scatter(tr["a_out_true"], sm["a_out_mean"], s=18, alpha=0.75,
                     color=colors[sc_key], marker=markers[sc_key], label=lbl)
    axesB[1].scatter(tr["a_in_true"], sm["a_in_mean"], s=18, alpha=0.45,
                     color=colors[sc_key], marker=markers[sc_key])

axesB[1].plot([-2.2, 2.2], [-2.2, 2.2], "k--", lw=1.1, alpha=0.7)
axesB[1].set_xlabel("True degree propensities ($a_i^{\\mathrm{out}}, a_i^{\\mathrm{in}}$)")
axesB[1].set_ylabel("Posterior mean estimate")
axesB[1].set_title("(b) Node propensity recovery across regimes")
axesB[1].legend(loc="upper left")
axesB[1].grid(True, linestyle=":", alpha=0.4)

# Panel (c): Expected dyadic rate recovery log(1 + mu)
off_diag = ~np.eye(50, dtype=bool)
for sc_key in sc_keys:
    sm = all_results[sc_key]["summaries"]
    tr = all_results[sc_key]["truth"]
    lbl = f"{tr['label']} ($r_{{\\log}}={sm['corr_y_mu']:.2f}$)"
    axesB[2].scatter(
        np.log1p(tr["mu_true"][off_diag]),
        np.log1p(sm["diag_ppc"]["mu_hat"][off_diag]),
        s=8, alpha=0.22, color=colors[sc_key], label=lbl
    )
axesB[2].plot([0, 7.5], [0, 7.5], "k--", lw=1.1, alpha=0.7)
axesB[2].set_xlabel("True $\\log(1 + \\mu_{i,j}^{\\mathrm{true}})$")
axesB[2].set_ylabel("Posterior mean $\\log(1 + \\hat{\\mu}_{i,j})$")
axesB[2].set_title("(c) Expected dyadic count rate recovery")
axesB[2].legend(loc="upper left")
axesB[2].grid(True, linestyle=":", alpha=0.4)

figB.savefig(FIG_DIR / "fig_ch3_scenarios_parameter_recovery.pdf", bbox_inches="tight")
plt.close(figB)

# ------------------------------------------------------------------------------
# FIGURE C: Posterior Predictive Calibration & Posterior K Distribution (2 Panels)
# ------------------------------------------------------------------------------
figC, axesC = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

# Panel (a): Normalized PPC ratios (Y^rep / Y^obs) for Mean, Dispersion, and Zero Fraction
metrics_ppc = [
    ("Mean count", "ppc_mean", "obs_mean"),
    ("Dispersion (Var/Mean)", "ppc_disp_index", "obs_disp_index"),
    ("Zero fraction", "ppc_zero_frac", "obs_zero_frac"),
]
y_base = np.arange(len(metrics_ppc))
offsets = [-0.22, 0.0, 0.22]

for idx, sc_key in enumerate(sc_keys):
    ppc = all_results[sc_key]["summaries"]["diag_ppc"]
    ratios_mean, ratios_low, ratios_high = [], [], []
    for _, rep_k, obs_k in metrics_ppc:
        r_vec = ppc[rep_k] / (ppc[obs_k] + 1e-12)
        m_val = np.mean(r_vec)
        ci_l, ci_h = np.percentile(r_vec, [2.5, 97.5])
        ratios_mean.append(m_val)
        ratios_low.append(m_val - ci_l)
        ratios_high.append(ci_h - m_val)

    axesC[0].errorbar(
        ratios_mean, y_base + offsets[idx],
        xerr=[ratios_low, ratios_high],
        fmt=markers[sc_key], color=colors[sc_key], capsize=3.5, lw=1.4,
        label=all_results[sc_key]["truth"]["label"]
    )

axesC[0].axvline(1.0, color="black", ls="--", lw=1.2, label="Exact calibration ($1.0$)")
axesC[0].set_yticks(y_base)
axesC[0].set_yticklabels([m[0] for m in metrics_ppc])
axesC[0].set_xlabel("Posterior predictive ratio ($T(\\mathbf{Y}^{\\mathrm{rep}}) / T(\\mathbf{Y}^{\\mathrm{obs}})$)")
axesC[0].set_title("(a) Posterior predictive calibration (95% PPC intervals)")
axesC[0].legend(loc="lower right")
axesC[0].grid(True, linestyle=":", alpha=0.4)

# Panel (b): Posterior distribution P(K | Y) across scenarios
k_grid = np.arange(3, 8)
bar_w = 0.25
for idx, sc_key in enumerate(sc_keys):
    K_arr = all_results[sc_key]["trace"]["K"]
    probs = [np.mean(K_arr == k_val) for k_val in k_grid]
    axesC[1].bar(
        k_grid + (idx - 1) * bar_w, probs, width=bar_w,
        color=colors[sc_key], edgecolor="black", linewidth=0.6,
        label=f"{all_results[sc_key]['truth']['label']} (ESS={all_results[sc_key]['summaries']['ll_ess']:.0f})"
    )

axesC[1].axvline(5, color="#d62728", ls=":", lw=1.5, label="$K_{\\mathrm{true}} = 5$")
axesC[1].set_xticks(k_grid)
axesC[1].set_ylim(0, 1.12)
axesC[1].set_xlabel("Number of communities $K$")
axesC[1].set_ylabel("Posterior probability $P(K \\mid \\mathbf{Y})$")
axesC[1].set_title("(b) Posterior community count distribution across regimes")
axesC[1].legend(loc="upper left")
axesC[1].grid(True, axis="y", linestyle=":", alpha=0.4)

figC.savefig(FIG_DIR / "fig_ch3_scenarios_ppc_diagnostics.pdf", bbox_inches="tight")
plt.close(figC)

print(f"[OK] Saved 3 synthesis figures in: {FIG_DIR}")