import json
import pickle
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.optimize import minimize
from scipy.special import gammaln
from countdynamicblocknetworks import _core


# ==============================================================================
# 1. HELPER FUNCTIONS (WAIC, LOG-LIKELIHOOD & POSTERIOR PREDICTIVE CHECKS)
# ==============================================================================
def compute_waic_and_metrics(
    Y: np.ndarray,
    partitions: np.ndarray,
    mu0_arr: np.ndarray,
    a_out_arr: np.ndarray,
    a_in_arr: np.ndarray,
    A_list: list[np.ndarray],
    r_arr: np.ndarray,
    n_ppc_draws: int = 400,
    seed: int = 999,
) -> dict:
    """Compute WAIC, lppd, p_WAIC, log-likelihood summary, and in-sample log-correlation."""
    rng = np.random.default_rng(seed)
    S, N = partitions.shape
    off_diag = ~np.eye(N, dtype=bool)
    y_obs = Y[off_diag].astype(np.float64)

    idx_sub = np.linspace(0, S - 1, min(S, n_ppc_draws), dtype=int)
    log_lik_pointwise = np.zeros((len(idx_sub), y_obs.size), dtype=np.float64)
    mu_accum = np.zeros((N, N), dtype=np.float64)
    ll_totals = np.zeros(len(idx_sub), dtype=np.float64)
    ppc_disp = []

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
        ll_totals[m] = np.sum(ll_vec)

        h_clipped = np.clip(H_s[off_diag], -30.0, 20.0)
        mu_safe = r_s * np.exp(h_clipped)
        lam_rep = rng.gamma(shape=r_s, scale=mu_safe / r_s)
        y_rep = rng.poisson(lam_rep)
        ppc_disp.append(np.var(y_rep) / (np.mean(y_rep) + 1e-12))

    max_ll = np.max(log_lik_pointwise, axis=0)
    lppd = float(np.sum(max_ll + np.log(np.mean(np.exp(log_lik_pointwise - max_ll), axis=0))))
    p_waic = float(np.sum(np.var(log_lik_pointwise, axis=0, ddof=1)))
    waic = float(-2.0 * (lppd - p_waic))

    mu_hat = mu_accum / len(idx_sub)
    corr_log = float(
        np.corrcoef(np.log1p(Y[off_diag]), np.log1p(mu_hat[off_diag]))[0, 1]
    )

    return {
        "waic": waic,
        "lppd": lppd,
        "p_waic": p_waic,
        "ll_mean": float(np.mean(ll_totals)),
        "corr_log": corr_log,
        "ppc_disp_mean": float(np.mean(ppc_disp)),
        "r_mean": float(np.mean(r_arr)),
    }


def fit_null_nb_baseline(Y: np.ndarray) -> dict:
    """Analytical / MLE Negative Binomial baseline (intercept mu0 + dispersion r only)."""
    N = Y.shape[0]
    off_diag = ~np.eye(N, dtype=bool)
    y_obs = Y[off_diag].astype(np.float64)
    mean_y = float(np.mean(y_obs))

    def neg_ll(params):
        log_r = params[0]
        r = np.exp(log_r)
        mu0 = np.log(mean_y / r)
        h = mu0
        ll = np.sum(
            gammaln(y_obs + r)
            - gammaln(r)
            - gammaln(y_obs + 1.0)
            + y_obs * h
            - (y_obs + r) * np.logaddexp(0.0, h)
        )
        return -ll

    res = minimize(neg_ll, x0=[0.0], method="BFGS")
    r_hat = float(np.exp(res.x[0]))
    mu0_hat = float(np.log(mean_y / r_hat))

    ll_vec = (
        gammaln(y_obs + r_hat)
        - gammaln(r_hat)
        - gammaln(y_obs + 1.0)
        + y_obs * mu0_hat
        - (y_obs + r_hat) * np.logaddexp(0.0, mu0_hat)
    )
    lppd = float(np.sum(ll_vec))
    p_waic = 2.0  # 2 scalar parameters: (mu0, r)
    waic = float(-2.0 * (lppd - p_waic))

    return {
        "waic": waic,
        "lppd": lppd,
        "p_waic": p_waic,
        "ll_mean": lppd,
        "corr_log": 0.0,
        "r_mean": r_hat,
        "K_summary": "1 (no blocks)",
    }


# ==============================================================================
# 2. LOAD EMPIRICAL NETWORK Y^{I,J} & FULL MODEL (M3.1) RESULTS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
PKL_M31 = BASE_DIR / "icews_yij_m31_results.pkl"

with open(BASE_DIR / "ICEWS_top50_projections_metadata.json", "r", encoding="utf-8") as f:
    proj_meta = json.load(f)
countries = proj_meta["countries"]
N = len(countries)

npz_ij = np.load(BASE_DIR / "ICEWS_top50_proj_IJ.npz", allow_pickle=True)
Y = npz_ij["A"].item().toarray().astype(np.int64)
np.fill_diagonal(Y, 0)

# Load full M3.1 posterior trace from pickle
if not PKL_M31.exists():
    raise FileNotFoundError(
        f"Could not find {PKL_M31}. Please run code_m.py first to generate the M3.1 pickle."
    )

with open(PKL_M31, "rb") as f_pkl:
    res_m31 = pickle.load(f_pkl)

tr_m31 = res_m31["trace"]
metrics_m31 = compute_waic_and_metrics(
    Y,
    tr_m31["partitions"],
    tr_m31["mu0"],
    tr_m31["a_out"],
    tr_m31["a_in"],
    tr_m31["A"],
    tr_m31["r"],
    n_ppc_draws=500,
)
K_m31_mode = int(res_m31["summaries"]["K_mode"])
K_m31_prob = float(np.mean(tr_m31["K"] == K_m31_mode))
metrics_m31["K_summary"] = f"{K_m31_mode} ({100*K_m31_prob:.1f}\\%)"


# ==============================================================================
# 3. ABLATION 1: NULL NEGATIVE BINOMIAL BASELINE (M3.0a)
# ==============================================================================
print("[1/3] Evaluating Null Negative Binomial Baseline (M3.0a)...")
metrics_null = fit_null_nb_baseline(Y)

# ==============================================================================
# 4. ABLATION 2: DEGREE-ONLY NEGATIVE BINOMIAL MODEL (M3.0b: K = 1, NO BLOCKS)
# ==============================================================================
print("[2/3] Running Degree-Only NB Model (M3.0b: K = 1, no block structure)...")
cfg_deg = _core.PartitionMoveConfig()
cfg_deg.m_aux = 1               # Minimum required by C++ validator
cfg_deg.n_rgsm_scans = 1        # Minimum required by C++ validator
cfg_deg.do_split_merge = False

sampler_deg = _core.StaticParallelTemperingSampler(
    Y,
    n_chains=8,
    beta_min=0.10,
    gamma=1.0 - 1e-12,        # In Gnedin prior, K*(K - gamma) -> 0 as gamma -> 1 when K=1
    sigma_a=1.0,
    m0=6.4,
    sigma_mu0=2.0,
    sigma_A=1e-6,             # Shrinks scalar A_{0,0} -> 0
    a_r=2.0,
    b_r=2.0,
    initial_r=1.39,
    move_cfg=cfg_deg,
    seed=101,
)
for c in range(8):
    sampler_deg.set_chain_initial_partition(c, np.zeros(N, dtype=np.int32).tolist())

res_deg = sampler_deg.run(n_samples=1500, burn_in=2000, thin=5, swap_every=2)
tr_deg = res_deg.cold_trace
K_deg_arr = np.asarray(tr_deg.K, dtype=np.int32)
assert np.all(K_deg_arr == 1), f"Expected K=1 fixed, got unique K={np.unique(K_deg_arr)}"

metrics_deg = compute_waic_and_metrics(
    Y,
    np.asarray(tr_deg.partitions, dtype=np.int32),
    np.asarray(tr_deg.mu0, dtype=np.float64),
    np.asarray(tr_deg.a_out, dtype=np.float64),
    np.asarray(tr_deg.a_in, dtype=np.float64),
    [np.asarray(m, dtype=np.float64) for m in tr_deg.A],
    np.asarray(tr_deg.r, dtype=np.float64),
    n_ppc_draws=400,
)
metrics_deg["K_summary"] = "1 (fixed)"

# ==============================================================================
# 5. ABLATION 3: STANDARD NB-SBM WITHOUT DEGREE CORRECTION (M3.0c: a_out=a_in=0)
# ==============================================================================
print("[3/3] Running Standard NB-SBM without Degree Correction (M3.0c: a_out=a_in=0)...")
cfg_sbm = _core.PartitionMoveConfig()
cfg_sbm.m_aux = 3
cfg_sbm.n_rgsm_scans = 10
cfg_sbm.do_split_merge = True

N_CHAINS_SBM = 16
sampler_sbm = _core.StaticParallelTemperingSampler(
    Y,
    n_chains=N_CHAINS_SBM,
    beta_min=0.05,
    gamma=0.5,
    sigma_a=1e-6,             # Contracts node degree effects a_out, a_in -> 0
    m0=6.4,
    sigma_mu0=2.0,
    sigma_A=1.0,
    a_r=2.0,
    b_r=2.0,
    initial_r=1.33,
    move_cfg=cfg_sbm,
    seed=202,
)

W_log = np.log1p(Y)
G = nx.from_numpy_array(W_log, create_using=nx.DiGraph)
resolutions = np.linspace(0.60, 1.40, N_CHAINS_SBM)
for c, res in enumerate(resolutions):
    comms = nx.community.louvain_communities(
        G, weight="weight", resolution=float(res), seed=202 + c
    )
    z_c = np.zeros(N, dtype=np.int32)
    for k, comm in enumerate(comms):
        for node in comm:
            z_c[node] = k
    sampler_sbm.set_chain_initial_partition(c, z_c.tolist())

res_sbm = sampler_sbm.run(n_samples=1500, burn_in=2500, thin=5, swap_every=2)
tr_sbm = res_sbm.cold_trace
K_sbm_arr = np.asarray(tr_sbm.K, dtype=np.int32)
K_sbm_vals, K_sbm_cnts = np.unique(K_sbm_arr, return_counts=True)
K_sbm_mode = int(K_sbm_vals[np.argmax(K_sbm_cnts)])
K_sbm_prob = float(np.mean(K_sbm_arr == K_sbm_mode))

metrics_sbm = compute_waic_and_metrics(
    Y,
    np.asarray(tr_sbm.partitions, dtype=np.int32),
    np.asarray(tr_sbm.mu0, dtype=np.float64),
    np.asarray(tr_sbm.a_out, dtype=np.float64),
    np.asarray(tr_sbm.a_in, dtype=np.float64),
    [np.asarray(m, dtype=np.float64) for m in tr_sbm.A],
    np.asarray(tr_sbm.r, dtype=np.float64),
    n_ppc_draws=400,
)
metrics_sbm["K_summary"] = f"{K_sbm_mode} ({100*K_sbm_prob:.1f}\\%)"


# ==============================================================================
# 6. PRINT ABLATION COMPARISON & READY-TO-PASTE LATEX TABLE
# ==============================================================================
models = [
    ("M3.0a: Null NB ($\\mu_0, r$ only)", metrics_null),
    ("M3.0b: Degree-only NB ($K = 1$)", metrics_deg),
    ("M3.0c: Standard NB-SBM ($a^{\\mathrm{out}}=a^{\\mathrm{in}}=0$)", metrics_sbm),
    ("M3.1: Static NB-DC-SBM (Full)", metrics_m31),
]

waic_best = metrics_m31["waic"]

print("\n" + "=" * 96)
print("ABLATION STUDY — STATIC NB-DC-SBM (M3.1) VS. NESTED BASELINES ON ICEWS Y^{I,J}")
print("=" * 96)
print(
    f"{'Model Specification':<42s} | {'K (Mode)':<12s} | {'r':>6s} | "
    f"{'lppd':>10s} | {'p_WAIC':>7s} | {'WAIC':>10s} | {'Delta WAIC':>11s} | {'r_log':>6s}"
)
print("-" * 96)
for name, m in models:
    d_waic = m["waic"] - waic_best
    k_clean = m["K_summary"].replace("\\%", "%")
    print(
        f"{name:<42s} | {k_clean:<12s} | {m['r_mean']:6.3f} | "
        f"{m['lppd']:10.2f} | {m['p_waic']:7.2f} | {m['waic']:10.2f} | "
        f"{d_waic:+11.2f} | {m['corr_log']:6.4f}"
    )
print("=" * 96)

print("\n% --- READY-TO-PASTE LATEX ABLATION TABLE (CHAPTER 3) ---")
print(r"\begin{table}[htbp]")
print(r"\centering")
print(r"\caption{Model ablation study on the aggregated ICEWS network $\mathcal{Y}^{\{I,J\}}$ ($N = 50$). Lower WAIC indicates superior out-of-sample predictive accuracy; $\Delta\mathrm{WAIC} = \mathrm{WAIC} - \mathrm{WAIC}_{\mathbf{M3.1}}$.}")
print(r"\label{tab:icews_ij_ablation}")
print(r"\begin{tabular}{@{}lccccccc@{}}")
print(r"\toprule")
print(r"\textbf{Model Specification} & \textbf{Mode $K$} & $\hat{r}$ & $\mathrm{lppd}$ & $p_{\mathrm{WAIC}}$ & \textbf{WAIC} & $\Delta\textbf{WAIC}$ & $r_{\log}$ \\")
print(r"\midrule")
for idx, (name, m) in enumerate(models):
    d_waic = m["waic"] - waic_best
    d_str = "$0.00$" if idx == len(models) - 1 else f"$+{d_waic:,.2f}$"
    row_name = f"\\textbf{{{name}}}" if idx == len(models) - 1 else name
    print(
        f"{row_name} & {m['K_summary']} & ${m['r_mean']:.3f}$ & "
        f"${m['lppd']:,.2f}$ & ${m['p_waic']:.2f}$ & ${m['waic']:,.2f}$ & "
        f"{d_str} & ${m['corr_log']:.4f}$ \\\\"
    )
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")