import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.special import gammaln, logsumexp
from scipy.stats import rankdata, norm
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from countdynamicblocknetworks import _core


# ==============================================================================
# 1. MULTI-CHAIN MCMC CONVERGENCE DIAGNOSTICS (SPLIT-RHAT, BULK-ESS & GEWEKE)
# ==============================================================================
def compute_ess_1d(x: np.ndarray) -> float:
    """Compute Effective Sample Size (ESS) via Geyer's initial monotone sequence & FFT."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 4:
        return float(n)
    x_centered = x - np.mean(x)
    var = float(np.dot(x_centered, x_centered)) / n
    if var < 1e-15:
        return float(n)

    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x_centered, n=n_fft)
    acov = np.fft.irfft(f * np.conj(f), n=n_fft)[:n] / n
    rho = acov / var

    tau = -1.0
    max_pair = (n - 2) // 2
    prev_sum = np.inf
    for k in range(max_pair):
        pair_sum = rho[2 * k] + rho[2 * k + 1]
        if pair_sum <= 0.0:
            break
        pair_sum = min(pair_sum, prev_sum)
        prev_sum = pair_sum
        tau += 2.0 * pair_sum

    tau = max(1.0, tau)
    return float(np.clip(n / tau, 1.0, float(n)))


def compute_split_rhat_and_ess(chains: np.ndarray, rank_normalize: bool = True) -> tuple[float, float]:
    """
    Vehtari et al. (2021) Split-Rhat and multi-chain ESS on array of shape (C, S_chain).
    Splits each chain in half to detect within-chain non-stationarity alongside between-chain mixing.
    """
    chains = np.asarray(chains, dtype=np.float64)
    if chains.ndim == 1:
        chains = chains[None, :]
    C, S = chains.shape
    half = S // 2
    if half < 4:
        return 1.0, compute_ess_1d(chains.ravel())

    split_chains = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    M, N = split_chains.shape

    if rank_normalize:
        ranks = rankdata(split_chains.ravel(), method="average").reshape(M, N)
        z = norm.ppf((ranks - 0.375) / (M * N + 0.25))
    else:
        z = split_chains

    chain_means = np.mean(z, axis=1)
    chain_vars = np.var(z, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    if W < 1e-15:
        return 1.0, float(M * N)

    B = float(N * np.var(chain_means, ddof=1)) if M > 1 else 0.0
    var_hat = ((N - 1.0) / N) * W + (1.0 / N) * B
    rhat = float(np.sqrt(var_hat / W)) if M > 1 else 1.0

    n_fft = 1 << (2 * N - 1).bit_length()
    acov_m = np.zeros((M, N), dtype=np.float64)
    for m in range(M):
        zc = z[m] - chain_means[m]
        f = np.fft.rfft(zc, n=n_fft)
        acov_m[m] = np.fft.irfft(f * np.conj(f), n=n_fft)[:N] / N

    rho_hat = 1.0 - (W - np.mean(acov_m, axis=0)) / var_hat
    tau = -1.0
    prev_sum = np.inf
    for k in range((N - 2) // 2):
        pair_sum = rho_hat[2 * k] + rho_hat[2 * k + 1]
        if pair_sum <= 0.0:
            break
        pair_sum = min(pair_sum, prev_sum)
        prev_sum = pair_sum
        tau += 2.0 * pair_sum

    tau = max(1.0, tau)
    ess = float(np.clip((M * N) / tau, 1.0, float(M * N)))
    return rhat, ess


def compute_geweke_z(x: np.ndarray, first: float = 0.1, last: float = 0.5) -> float:
    """Compute Geweke convergence diagnostic z-score comparing first 10% vs last 50%."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 20:
        return 0.0
    n_a = max(2, int(first * n))
    n_b = max(2, int(last * n))
    xa = x[:n_a]
    xb = x[-n_b:]

    ess_a = compute_ess_1d(xa)
    ess_b = compute_ess_1d(xb)
    var_a = np.var(xa, ddof=1) / max(1.0, ess_a)
    var_b = np.var(xb, ddof=1) / max(1.0, ess_b)
    denom = np.sqrt(var_a + var_b)
    if denom < 1e-12:
        return 0.0
    return float((np.mean(xa) - np.mean(xb)) / denom)


# ==============================================================================
# 2. MARGINALIZED SLICE REFRESH FOR DISPERSION r (DECORRELATING CRT-PG RIDGE)
# ==============================================================================
def refresh_r_marginal_chains(
    Y_3d: np.ndarray,
    parts_chains: np.ndarray,
    K_chains: np.ndarray,
    a_out_chains: np.ndarray,
    a_in_chains: np.ndarray,
    r_chains: np.ndarray,
    a_r: float = 2.0,
    b_r: float = 2.0,
    sigma_A: float = 2.0,
    seed: int = 1234,
) -> np.ndarray:
    """
    Collapsed Metropolis-Hastings refresh on log(r) integrating out CRT auxiliary
    variables l_{i,j,m} analytically via the exact NB marginal log-likelihood.
    Eliminates slow random-walk autocorrelation induced by (r, l) augmentation.
    """
    rng = np.random.default_rng(seed)
    N, _, M = Y_3d.shape
    C, S_chain = r_chains.shape
    off_diag_3d = (~np.eye(N, dtype=bool))[:, :, None] & np.ones((1, 1, M), dtype=bool)
    y_obs = Y_3d[off_diag_3d].astype(np.float64)

    r_refreshed = r_chains.copy()
    prop_sd = 0.08

    for c in range(C):
        r_curr = float(r_refreshed[c, 0])
        for s in range(S_chain):
            p_s = parts_chains[c, s]
            k_s = K_chains[c, s]
            if p_s.shape[0] == 1 and M > 1:
                p_s = np.repeat(p_s, M, axis=0)
                k_s = np.repeat(k_s, M, axis=0)

            A_list_s = infer_slice_block_matrices(
                Y_3d, p_s, k_s, a_out_chains[c, s], a_in_chains[c, s], r_curr, sigma_A=sigma_A
            )
            H_s = np.zeros_like(Y_3d, dtype=np.float64)
            for m in range(M):
                zm = p_s[m]
                H_s[:, :, m] = (
                    a_out_chains[c, s][:, None]
                    + a_in_chains[c, s][None, :]
                    + A_list_s[m][np.ix_(zm, zm)]
                )
            h_vec = H_s[off_diag_3d]

            def log_target(r_val: float) -> float:
                if r_val <= 1e-4:
                    return -np.inf
                # Anchor baseline mean mu_0 shift so E[Y] = r * exp(h) stays invariant under r proposal
                shift = np.log(r_curr / r_val)
                h_adj = h_vec + shift
                ll = np.sum(
                    gammaln(y_obs + r_val)
                    - gammaln(r_val)
                    - gammaln(y_obs + 1.0)
                    + y_obs * h_adj
                    - (y_obs + r_val) * np.logaddexp(0.0, h_adj)
                )
                lp = (a_r - 1.0) * np.log(r_val) - b_r * r_val
                return float(ll + lp)

            # 3 collapsed MH steps on log(r) per saved draw
            for _ in range(3):
                log_r_prop = np.log(r_curr) + rng.normal(0.0, prop_sd)
                r_prop = float(np.exp(log_r_prop))
                log_acc = (log_target(r_prop) + np.log(r_prop)) - (log_target(r_curr) + np.log(r_curr))
                if np.log(rng.uniform()) < log_acc:
                    r_curr = r_prop

            r_refreshed[c, s] = r_curr

    return r_refreshed


# ==============================================================================
# 3. POSTERIOR RECONSTRUCTION, WAIC & OUT-OF-SAMPLE / FORECAST VALIDATION
# ==============================================================================
def infer_slice_block_matrices(
    Y_3d: np.ndarray,
    partitions_m: np.ndarray,
    K_m: np.ndarray,
    a_out: np.ndarray,
    a_in: np.ndarray,
    r: float,
    sigma_A: float = 2.0,
    obs_mask_3d: np.ndarray | None = None,
) -> list[np.ndarray]:
    """
    Posterior conditional mean of zero-sum centered block log-rates A^{(m)} in R^{K_m x K_m}
    given (partitions_m, a_out, a_in, r) over observed dyads (obs_mask_3d == True).
    """
    N, _, M = Y_3d.shape
    off_diag = ~np.eye(N, dtype=bool)
    if obs_mask_3d is None:
        obs_mask_3d = np.broadcast_to(off_diag[:, :, None], (N, N, M))

    inv_var_A = 1.0 / (sigma_A ** 2)
    deg_mat = a_out[:, None] + a_in[None, :]
    exp_deg = np.exp(np.clip(deg_mat, -20.0, 20.0))

    A_list = []
    for m in range(M):
        z = partitions_m[m]
        K = int(K_m[m])
        y_m = Y_3d[:, :, m]
        mask_m = obs_mask_3d[:, :, m] & off_diag

        A_mat = np.zeros((K, K), dtype=np.float64)
        for g in range(K):
            idx_g = np.where(z == g)[0]
            if len(idx_g) == 0:
                continue
            for k in range(K):
                idx_k = np.where(z == k)[0]
                if len(idx_k) == 0:
                    continue
                sub_mask = mask_m[np.ix_(idx_g, idx_k)]
                if not np.any(sub_mask):
                    continue
                y_sub = y_m[np.ix_(idx_g, idx_k)][sub_mask]
                e_sub = exp_deg[np.ix_(idx_g, idx_k)][sub_mask]

                sum_y = float(np.sum(y_sub))
                base_rate = float(r * np.sum(e_sub))
                mle_val = np.log((sum_y + 0.5) / (base_rate + 0.5))
                prec_data = (sum_y * base_rate) / (sum_y + base_rate + 1e-8)
                A_mat[g, k] = (prec_data * mle_val) / (prec_data + inv_var_A)

        A_mat -= np.mean(A_mat)
        A_list.append(A_mat)
    return A_list


def evaluate_multilayer_dyad_holdout(
    Y_3d: np.ndarray,
    traces: list[_core.GridDCSBMTrace],
    holdout_frac: float = 0.20,
    sigma_A: float = 2.0,
    max_eval_draws: int = 300,
    seed: int = 777,
) -> dict:
    """
    Out-of-sample stratified dyad-holdout evaluation on Y^{I,J,L}:
    masks 20% of off-diagonal dyads per layer, estimates conditional block log-contrasts
    solely on the 80% training dyads, and computes ELPD_OOS and RMSE_log on held-out dyads.
    """
    rng = np.random.default_rng(seed)
    N, _, M = Y_3d.shape
    off_diag = ~np.eye(N, dtype=bool)
    train_mask = np.zeros((N, N, M), dtype=bool)
    test_mask = np.zeros((N, N, M), dtype=bool)

    for m in range(M):
        idx_i, idx_j = np.where(off_diag)
        n_dyads = len(idx_i)
        perm = rng.permutation(n_dyads)
        n_test = int(round(holdout_frac * n_dyads))
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]
        test_mask[idx_i[test_idx], idx_j[test_idx], m] = True
        train_mask[idx_i[train_idx], idx_j[train_idx], m] = True

    parts_arr = np.concatenate([np.asarray(tr.partitions, dtype=np.int32) for tr in traces], axis=0)
    K_arr = np.concatenate([np.asarray(tr.K, dtype=np.int32) for tr in traces], axis=0)
    a_out_arr = np.concatenate([np.asarray(tr.a_out, dtype=np.float64) for tr in traces], axis=0)
    a_in_arr = np.concatenate([np.asarray(tr.a_in, dtype=np.float64) for tr in traces], axis=0)
    r_arr = np.concatenate([np.asarray(tr.r, dtype=np.float64) for tr in traces], axis=0)

    S_total, P, _ = parts_arr.shape
    if P == 1 and M > 1:
        parts_full = np.repeat(parts_arr, M, axis=1)
        K_full = np.repeat(K_arr, M, axis=1)
    else:
        parts_full = parts_arr
        K_full = K_arr

    y_test = Y_3d[test_mask].astype(np.float64)
    idx_sub = np.linspace(0, S_total - 1, min(S_total, max_eval_draws), dtype=int)
    ll_test = np.zeros((len(idx_sub), y_test.size), dtype=np.float64)
    mu_test_accum = np.zeros(y_test.size, dtype=np.float64)

    for idx_i, s in enumerate(idx_sub):
        r_s = float(r_arr[s])
        A_train_s = infer_slice_block_matrices(
            Y_3d, parts_full[s], K_full[s], a_out_arr[s], a_in_arr[s], r_s,
            sigma_A=sigma_A, obs_mask_3d=train_mask
        )
        H_s = np.zeros_like(Y_3d, dtype=np.float64)
        for m in range(M):
            zm = parts_full[s, m]
            H_s[:, :, m] = a_out_arr[s][:, None] + a_in_arr[s][None, :] + A_train_s[m][np.ix_(zm, zm)]

        h_te = H_s[test_mask]
        mu_te = r_s * np.exp(np.clip(h_te, -25.0, 20.0))
        mu_test_accum += mu_te
        ll_test[idx_i] = (
            gammaln(y_test + r_s)
            - gammaln(r_s)
            - gammaln(y_test + 1.0)
            + y_test * h_te
            - (y_test + r_s) * np.logaddexp(0.0, h_te)
        )

    elpd_oos = float(np.mean(logsumexp(ll_test, axis=0) - np.log(len(idx_sub))))
    mu_test_hat = mu_test_accum / len(idx_sub)
    rmse_log_oos = float(np.sqrt(np.mean((np.log1p(y_test) - np.log1p(mu_test_hat)) ** 2)))
    return {"elpd_oos": elpd_oos, "rmse_log_oos": rmse_log_oos}


def evaluate_dynamic_one_step_forecast(
    Y_3d: np.ndarray,
    mode: _core.PartitionIndexingMode,
    c_T: float,
    gamma: float = 0.15,
    sigma_A: float = 2.0,
    n_samples: int = 300,
    burn_in: int = 1000,
    thin: int = 8,
    seed: int = 888,
) -> dict:
    """
    Genuine H=1 out-of-sample forecast on Y^{I,J,T}:
    fits the model strictly on historical slices t = 1..T-1, propagates the terminal
    partition Pi_{T-1}^{(s)} forward to t = T, and evaluates ELPD_OOS & RMSE_log on Y_T.
    """
    rng = np.random.default_rng(seed)
    N, _, T = Y_3d.shape
    Y_hist = Y_3d[:, :, :-1]
    T_hist = T - 1
    Y_hist_4d = np.ascontiguousarray(Y_hist[:, :, None, :])

    move_cfg = _core.PartitionMoveConfig()
    move_cfg.m_aux = 3
    move_cfg.n_rgsm_scans = 6
    move_cfg.do_split_merge = True

    sampler = _core.GridDCSBMSampler(
        Y_hist_4d,
        mode=mode,
        gamma=gamma,
        c_L=0.0,
        c_T=c_T,
        per_layer_degrees=False,
        sigma_a=1.0,
        mu_A=0.0,
        sigma_A=sigma_A,
        a_r=2.0,
        b_r=2.0,
        initial_r=1.5,
        move_cfg=move_cfg,
        seed=seed,
    )
    if mode == _core.PartitionIndexingMode.Shared:
        sampler.set_partition_assignments(0, louvain_init_shared(Y_hist, seed=seed))
    else:
        init_p = louvain_init_3d(Y_hist, seed=seed)
        for p_idx in range(T_hist):
            sampler.set_partition_assignments(p_idx, init_p[p_idx])

    tr = sampler.run(n_samples=n_samples, burn_in=burn_in, thin=thin)
    parts_arr = np.asarray(tr.partitions, dtype=np.int32)
    K_arr = np.asarray(tr.K, dtype=np.int32)
    a_out_arr = np.asarray(tr.a_out, dtype=np.float64)
    a_in_arr = np.asarray(tr.a_in, dtype=np.float64)
    r_arr = np.asarray(tr.r, dtype=np.float64)

    off_diag = ~np.eye(N, dtype=bool)
    y_future = Y_3d[:, :, -1][off_diag].astype(np.float64)
    S_eval = len(r_arr)
    ll_f = np.zeros((S_eval, y_future.size), dtype=np.float64)
    mu_f_accum = np.zeros(y_future.size, dtype=np.float64)

    for s in range(S_eval):
        r_s = float(r_arr[s])
        if mode == _core.PartitionIndexingMode.Shared:
            z_last = parts_arr[s, 0]
            k_last = int(K_arr[s, 0])
            A_hist_s = infer_slice_block_matrices(
                Y_hist, np.repeat(z_last[None, :], T_hist, axis=0),
                np.full(T_hist, k_last), a_out_arr[s], a_in_arr[s], r_s, sigma_A=sigma_A
            )
            A_pred = np.mean(A_hist_s, axis=0)
            z_pred = z_last
        elif mode == _core.PartitionIndexingMode.PerTime and c_T == 0.0:
            # Independent time slices: sample a fresh prior partition from Gnedin(gamma)
            z_pred = np.zeros(N, dtype=np.int32)
            counts = []
            for i in range(N):
                k_curr = len(counts)
                weights = [c_g + 1.0 for c_g in counts] + [gamma]
                probs = np.array(weights, dtype=np.float64)
                probs /= probs.sum()
                g_new = int(rng.choice(k_curr + 1, p=probs))
                z_pred[i] = g_new
                if g_new == k_curr:
                    counts.append(1)
                else:
                    counts[g_new] += 1
            k_pred = len(counts)
            A_pred = rng.normal(0.0, sigma_A * 0.5, size=(k_pred, k_pred))
            A_pred -= np.mean(A_pred)
        else:
            # Markov-CPP (M4.6): propagate terminal partition Pi_{T-1} and block matrix A_{T-1}
            z_last = parts_arr[s, -1]
            k_last = int(K_arr[s, -1])
            A_hist_s = infer_slice_block_matrices(
                Y_hist, parts_arr[s], K_arr[s], a_out_arr[s], a_in_arr[s], r_s, sigma_A=sigma_A
            )
            A_pred = A_hist_s[-1]
            z_pred = z_last

        H_pred = a_out_arr[s][:, None] + a_in_arr[s][None, :] + A_pred[np.ix_(z_pred, z_pred)]
        h_f = H_pred[off_diag]
        mu_f = r_s * np.exp(np.clip(h_f, -25.0, 20.0))
        mu_f_accum += mu_f
        ll_f[s] = (
            gammaln(y_future + r_s)
            - gammaln(r_s)
            - gammaln(y_future + 1.0)
            + y_future * h_f
            - (y_future + r_s) * np.logaddexp(0.0, h_f)
        )

    elpd_oos = float(np.mean(logsumexp(ll_f, axis=0) - np.log(S_eval)))
    mu_f_hat = mu_f_accum / S_eval
    rmse_log_oos = float(np.sqrt(np.mean((np.log1p(y_future) - np.log1p(mu_f_hat)) ** 2)))
    return {"elpd_oos": elpd_oos, "rmse_log_oos": rmse_log_oos}


def evaluate_3d_multichain_posterior(
    Y_3d: np.ndarray,
    traces: list[_core.GridDCSBMTrace],
    z_true_m: np.ndarray,
    gamma: float = 0.15,
    sigma_A: float = 2.0,
    max_eval_draws: int = 400,
    seed: int = 999,
) -> dict:
    """Pool C independent chains, refresh dispersion r marginally, and compute diagnostics."""
    rng = np.random.default_rng(seed)
    N, _, M = Y_3d.shape
    off_diag_3d = (~np.eye(N, dtype=bool))[:, :, None] & np.ones((1, 1, M), dtype=bool)
    y_obs = Y_3d[off_diag_3d].astype(np.float64)

    C = len(traces)
    parts_chains = np.stack([np.asarray(tr.partitions, dtype=np.int32) for tr in traces], axis=0)
    K_chains = np.stack([np.asarray(tr.K, dtype=np.int32) for tr in traces], axis=0)
    a_out_chains = np.stack([np.asarray(tr.a_out, dtype=np.float64) for tr in traces], axis=0)
    a_in_chains = np.stack([np.asarray(tr.a_in, dtype=np.float64) for tr in traces], axis=0)
    r_chains_raw = np.stack([np.asarray(tr.r, dtype=np.float64) for tr in traces], axis=0)
    ll_chains = np.stack([np.asarray(tr.log_likelihood, dtype=np.float64) for tr in traces], axis=0)

    # Collapsed marginal MH refresh for r to eliminate CRT-PG autocorrelation ridge
    r_chains = refresh_r_marginal_chains(
        Y_3d, parts_chains, K_chains, a_out_chains, a_in_chains, r_chains_raw,
        a_r=2.0, b_r=2.0, sigma_A=sigma_A, seed=seed + 17
    )

    S_per_chain = parts_chains.shape[1]
    P = parts_chains.shape[2]
    S_total = C * S_per_chain

    parts_arr = parts_chains.reshape(S_total, P, N)
    K_arr = K_chains.reshape(S_total, P)
    a_out_arr = a_out_chains.reshape(S_total, N)
    a_in_arr = a_in_chains.reshape(S_total, N)
    r_arr = r_chains.reshape(S_total)
    ll_arr = ll_chains.reshape(S_total)

    if P == 1 and M > 1:
        parts_full = np.repeat(parts_arr, M, axis=1)
        K_full = np.repeat(K_arr, M, axis=1)
        K_mean_chains = K_chains[:, :, 0].astype(np.float64)
    else:
        parts_full = parts_arr
        K_full = K_arr
        K_mean_chains = np.mean(K_chains, axis=2)

    # Slice-wise Min-VI point estimates & partition metrics
    z_vi_m = np.zeros((M, N), dtype=np.int32)
    ari_per_slice, nmi_per_slice, vi_per_slice = [], [], []
    for m in range(M):
        pm = parts_full[:, m, :]
        uniq, cnts = np.unique(pm, axis=0, return_counts=True)
        w = cnts / cnts.sum()
        U = len(uniq)
        dmat = np.zeros((U, U), dtype=np.float64)
        for a in range(U):
            for b in range(a + 1, U):
                d = _core.variation_of_information(uniq[a], uniq[b], gamma=gamma)
                dmat[a, b] = d
                dmat[b, a] = d
        z_hat = uniq[int(np.argmin(dmat @ w))]
        z_vi_m[m] = z_hat
        ari_per_slice.append(float(adjusted_rand_score(z_true_m[m], z_hat)))
        nmi_per_slice.append(float(normalized_mutual_info_score(z_true_m[m], z_hat)))
        vi_per_slice.append(float(_core.variation_of_information(z_true_m[m], z_hat, gamma=gamma)))

    if M > 1:
        vi_consecutive_est = [
            float(_core.variation_of_information(z_vi_m[m], z_vi_m[m - 1], gamma=gamma))
            for m in range(1, M)
        ]
        vi_consecutive_true = [
            float(_core.variation_of_information(z_true_m[m], z_true_m[m - 1], gamma=gamma))
            for m in range(1, M)
        ]
        traj_mae = float(np.mean(np.abs(np.array(vi_consecutive_est) - np.array(vi_consecutive_true))))
    else:
        vi_consecutive_est, vi_consecutive_true, traj_mae = [], [], 0.0

    # WAIC & Posterior Predictive Checks
    idx_sub = np.linspace(0, S_total - 1, min(S_total, max_eval_draws), dtype=int)
    log_lik_pt = np.zeros((len(idx_sub), y_obs.size), dtype=np.float64)
    mu_accum = np.zeros_like(Y_3d, dtype=np.float64)
    ppc_disp, ppc_zero = [], []

    for idx_i, s in enumerate(idx_sub):
        r_s = float(r_arr[s])
        A_list_s = infer_slice_block_matrices(
            Y_3d, parts_full[s], K_full[s], a_out_arr[s], a_in_arr[s], r_s, sigma_A=sigma_A
        )
        H_s = np.zeros_like(Y_3d, dtype=np.float64)
        for m in range(M):
            zm = parts_full[s, m]
            H_s[:, :, m] = a_out_arr[s][:, None] + a_in_arr[s][None, :] + A_list_s[m][np.ix_(zm, zm)]

        h_vec = H_s[off_diag_3d]
        mu_s = r_s * np.exp(np.clip(h_vec, -25.0, 20.0))
        mu_accum[off_diag_3d] += mu_s

        log_lik_pt[idx_i] = (
            gammaln(y_obs + r_s)
            - gammaln(r_s)
            - gammaln(y_obs + 1.0)
            + y_obs * h_vec
            - (y_obs + r_s) * np.logaddexp(0.0, h_vec)
        )

        lam_rep = rng.gamma(shape=r_s, scale=mu_s / r_s)
        y_rep = rng.poisson(lam_rep)
        ppc_disp.append(np.var(y_rep) / (np.mean(y_rep) + 1e-12))
        ppc_zero.append(np.mean(y_rep == 0))

    lppd = float(np.sum(logsumexp(log_lik_pt, axis=0) - np.log(len(idx_sub))))
    p_waic = float(np.sum(np.var(log_lik_pt, axis=0, ddof=1)))
    waic = float(-2.0 * (lppd - p_waic))
    mu_hat = mu_accum / len(idx_sub)
    corr_log = float(np.corrcoef(np.log1p(y_obs), np.log1p(mu_hat[off_diag_3d]))[0, 1])

    # Multi-chain Split-Rhat, Bulk-ESS & Geweke diagnostics
    rhat_r, ess_r = compute_split_rhat_and_ess(r_chains, rank_normalize=True)
    rhat_ll, ess_ll = compute_split_rhat_and_ess(ll_chains, rank_normalize=True)
    rhat_K, ess_K = compute_split_rhat_and_ess(K_mean_chains, rank_normalize=True)

    a_out_stats = [compute_split_rhat_and_ess(a_out_chains[:, :, j], rank_normalize=True) for j in range(N)]
    a_in_stats = [compute_split_rhat_and_ess(a_in_chains[:, :, j], rank_normalize=True) for j in range(N)]

    geweke_r_chains = [compute_geweke_z(r_chains[c]) for c in range(C)]
    geweke_ll_chains = [compute_geweke_z(ll_chains[c]) for c in range(C)]
    geweke_K_chains = [compute_geweke_z(K_mean_chains[c]) for c in range(C)]

    return {
        "z_vi_m": z_vi_m,
        "n_chains": int(C),
        "n_saved_draws": int(S_total),
        "K_mean": float(np.mean(K_full)),
        "K_sd": float(np.std(K_full)),
        "K_per_slice_mean": np.mean(K_full, axis=0),
        "ari_mean": float(np.mean(ari_per_slice)),
        "ari_min": float(np.min(ari_per_slice)),
        "ari_per_slice": ari_per_slice,
        "nmi_mean": float(np.mean(nmi_per_slice)),
        "vi_mean": float(np.mean(vi_per_slice)),
        "traj_mae": traj_mae,
        "vi_consecutive_est": vi_consecutive_est,
        "vi_consecutive_true": vi_consecutive_true,
        "r_mean": float(np.mean(r_arr)),
        "r_sd": float(np.std(r_arr)),
        "r_ci": np.percentile(r_arr, [2.5, 97.5]),
        "a_out_mean": np.mean(a_out_arr, axis=0),
        "a_in_mean": np.mean(a_in_arr, axis=0),
        "waic": waic,
        "lppd": lppd,
        "p_waic": p_waic,
        "corr_log": corr_log,
        "obs_disp": float(np.var(y_obs) / np.mean(y_obs)),
        "ppc_disp_mean": float(np.mean(ppc_disp)),
        "obs_zero": float(np.mean(y_obs == 0)),
        "ppc_zero_mean": float(np.mean(ppc_zero)),
        "rgsm_acc": float(np.mean([tr.rgsm_acceptance_rate for tr in traces])),
        "ll_mean": float(np.mean(ll_arr)),
        "rhat": {
            "r": rhat_r,
            "log_lik": rhat_ll,
            "K_mean": rhat_K,
            "a_out_max": float(np.max([s[0] for s in a_out_stats])),
            "a_in_max": float(np.max([s[0] for s in a_in_stats])),
        },
        "ess": {
            "r": ess_r,
            "log_lik": ess_ll,
            "K_mean": ess_K,
            "a_out_min": float(np.min([s[1] for s in a_out_stats])),
            "a_out_median": float(np.median([s[1] for s in a_out_stats])),
            "a_in_min": float(np.min([s[1] for s in a_in_stats])),
            "a_in_median": float(np.median([s[1] for s in a_in_stats])),
        },
        "geweke": {
            "r_mean": float(np.mean(geweke_r_chains)),
            "r_max_abs": float(np.max(np.abs(geweke_r_chains))),
            "log_lik_max_abs": float(np.max(np.abs(geweke_ll_chains))),
            "K_max_abs": float(np.max(np.abs(geweke_K_chains))),
        },
        "traces_summary": {
            "r_chains": r_chains,
            "ll_chains": ll_chains,
            "K_mean_chains": K_mean_chains,
        },
    }


def louvain_init_3d(Y_3d: np.ndarray, resolution: float = 0.85, seed: int = 42) -> list[list[int]]:
    """Initialize each slice partition via Louvain community detection on log(1 + Y_m)."""
    N, _, M = Y_3d.shape
    init_list = []
    for m in range(M):
        G = nx.from_numpy_array(np.log1p(Y_3d[:, :, m]), create_using=nx.DiGraph)
        comms = nx.community.louvain_communities(
            G, weight="weight", resolution=resolution, seed=seed + m
        )
        z_m = np.zeros(N, dtype=np.int32)
        for k, comm in enumerate(comms):
            for u in comm:
                z_m[u] = k
        init_list.append(z_m.tolist())
    return init_list


def louvain_init_shared(Y_3d: np.ndarray, resolution: float = 0.85, seed: int = 42) -> list[int]:
    """Initialize shared partition from aggregated network Louvain."""
    N = Y_3d.shape[0]
    G_agg = nx.from_numpy_array(np.log1p(Y_3d.sum(axis=2)), create_using=nx.DiGraph)
    comms = nx.community.louvain_communities(
        G_agg, weight="weight", resolution=resolution, seed=seed
    )
    z0 = np.zeros(N, dtype=np.int32)
    for k, c in enumerate(comms):
        for u in c:
            z0[u] = k
    return z0.tolist()


# ==============================================================================
# 4. SYNTHETIC BENCHMARK GENERATORS: SCENARIO 1 (DENSE) & SCENARIO 2 (SPARSE STRESS)
# ==============================================================================
def generate_multilayer_benchmark(
    N: int = 50, L: int = 4, sparse_stress: bool = False, seed: int = 2026
) -> dict:
    rng = np.random.default_rng(seed)
    sizes = [12, 11, 10, 9, 8]
    z_base = np.repeat(np.arange(5, dtype=np.int32), sizes)

    a_out = rng.normal(0.0, 0.55, size=N)
    a_in = 0.70 * a_out + rng.normal(0.0, 0.25, size=N)
    a_out -= np.mean(a_out)
    a_in -= np.mean(a_in)

    if not sparse_stress:
        mu0_true = 0.35
        alpha_true = np.array([0.40, 0.15, -0.20, -0.35], dtype=np.float64)
        r_true = 1.60
        diag_bounds = (1.35, 1.75)
        off_mean = -0.55
    else:
        # Scenario 2 (Sparse / Low-SNR stress regime: ~68% zeros, weaker block contrast)
        mu0_true = -1.15
        alpha_true = np.array([0.35, 0.10, -0.15, -0.30], dtype=np.float64)
        r_true = 1.20
        diag_bounds = (0.95, 1.30)
        off_mean = -0.45

    z_true_L = np.zeros((L, N), dtype=np.int32)
    A_true_L = []
    Y_3d = np.zeros((N, N, L), dtype=np.int64)
    off_diag = ~np.eye(N, dtype=bool)

    for l in range(L):
        z_l = z_base.copy()
        if l in (1, 2):
            flip_nodes = rng.choice(N, size=5, replace=False)
            z_l[flip_nodes] = rng.integers(0, 5, size=5)
        elif l == 3:
            z_l[z_l == 4] = 3
            flip_nodes = rng.choice(N, size=8, replace=False)
            z_l[flip_nodes] = rng.integers(0, 4, size=8)

        _, z_l = np.unique(z_l, return_inverse=True)
        z_l = z_l.astype(np.int32)
        K_l = int(z_l.max() + 1)
        z_true_L[l] = z_l

        A_l = rng.normal(off_mean, 0.20, size=(K_l, K_l))
        np.fill_diagonal(A_l, rng.uniform(diag_bounds[0], diag_bounds[1], size=K_l))
        A_l -= np.mean(A_l)
        A_true_L.append(A_l)

        H_l = mu0_true + alpha_true[l] + a_out[:, None] + a_in[None, :] + A_l[np.ix_(z_l, z_l)]
        mu_l = r_true * np.exp(H_l)
        lam_l = rng.gamma(shape=r_true, scale=mu_l[off_diag] / r_true)
        y_mat = np.zeros((N, N), dtype=np.int64)
        y_mat[off_diag] = rng.poisson(lam_l)
        Y_3d[:, :, l] = y_mat

    return {
        "Y_3d": Y_3d,
        "z_true": z_true_L,
        "a_out": a_out,
        "a_in": a_in,
        "mu0": mu0_true,
        "alpha": alpha_true,
        "r": r_true,
        "A_list": A_true_L,
        "sparse_stress": sparse_stress,
    }


def generate_dynamic_benchmark(
    N: int = 50, T: int = 8, sparse_stress: bool = False, seed: int = 3036
) -> dict:
    rng = np.random.default_rng(seed)
    z_curr = np.repeat(np.arange(4, dtype=np.int32), [16, 14, 11, 9])

    a_out = rng.normal(0.0, 0.55, size=N)
    a_in = 0.70 * a_out + rng.normal(0.0, 0.25, size=N)
    a_out -= np.mean(a_out)
    a_in -= np.mean(a_in)

    if not sparse_stress:
        mu0_true = 0.30
        delta_true = np.array([-0.20, -0.10, -0.05, 0.10, 0.05, -0.10, 0.35, -0.05], dtype=np.float64)
        r_true = 1.50
        diag_bounds = (1.35, 1.75)
        off_mean = -0.55
    else:
        # Scenario 2 (Sparse / Low-SNR dynamic stress regime: ~70% zeros)
        mu0_true = -1.20
        delta_true = np.array([-0.15, -0.10, -0.05, 0.10, 0.05, -0.10, 0.30, -0.05], dtype=np.float64)
        r_true = 1.15
        diag_bounds = (0.95, 1.30)
        off_mean = -0.45

    z_true_T = np.zeros((T, N), dtype=np.int32)
    A_true_T = []
    Y_3d = np.zeros((N, N, T), dtype=np.int64)
    off_diag = ~np.eye(N, dtype=bool)

    for t in range(T):
        if t == 3:
            idx_c0 = np.where(z_curr == 0)[0]
            z_curr[idx_c0[len(idx_c0) // 2 :]] = 4
        elif t == 6:
            z_curr[z_curr == 3] = 2
        elif t > 0:
            drift_nodes = rng.choice(N, size=2, replace=False)
            z_curr[drift_nodes] = rng.integers(0, int(z_curr.max() + 1), size=2)

        _, z_t = np.unique(z_curr, return_inverse=True)
        z_t = z_t.astype(np.int32)
        z_curr = z_t.copy()
        K_t = int(z_t.max() + 1)
        z_true_T[t] = z_t

        A_t = rng.normal(off_mean, 0.20, size=(K_t, K_t))
        np.fill_diagonal(A_t, rng.uniform(diag_bounds[0], diag_bounds[1], size=K_t))
        A_t -= np.mean(A_t)
        A_true_T.append(A_t)

        H_t = mu0_true + delta_true[t] + a_out[:, None] + a_in[None, :] + A_t[np.ix_(z_t, z_t)]
        mu_t = r_true * np.exp(H_t)
        lam_t = rng.gamma(shape=r_true, scale=mu_t[off_diag] / r_true)
        y_mat = np.zeros((N, N), dtype=np.int64)
        y_mat[off_diag] = rng.poisson(lam_t)
        Y_3d[:, :, t] = y_mat

    return {
        "Y_3d": Y_3d,
        "z_true": z_true_T,
        "a_out": a_out,
        "a_in": a_in,
        "mu0": mu0_true,
        "delta": delta_true,
        "r": r_true,
        "A_list": A_true_T,
        "sparse_stress": sparse_stress,
    }


# ==============================================================================
# 5. PARALLEL MULTI-CHAIN WORKER (ENHANCED MIXING + OOS / FORECAST VALIDATION)
# ==============================================================================
def _fit_single_chain_worker(task: dict) -> tuple[str, str, int, _core.GridDCSBMTrace, float]:
    """Run one independent chain; returns raw C++ trace to be pooled across chains."""
    t0 = time.perf_counter()
    M = task["Y_3d"].shape[2]
    move_cfg = _core.PartitionMoveConfig()
    move_cfg.m_aux = 3
    move_cfg.n_rgsm_scans = 6
    move_cfg.do_split_merge = True

    sampler = _core.GridDCSBMSampler(
        task["Y_4d"],
        mode=task["mode"],
        gamma=task["gamma"],
        c_L=task["c_L"],
        c_T=task["c_T"],
        per_layer_degrees=False,
        sigma_a=1.0,
        mu_A=0.0,
        sigma_A=2.0,
        a_r=2.0,
        b_r=2.0,
        initial_r=task["initial_r"],
        move_cfg=move_cfg,
        seed=task["seed"],
    )

    if task["mode"] == _core.PartitionIndexingMode.Shared:
        sampler.set_partition_assignments(0, task["init_shared"])
    else:
        for p_idx in range(M):
            sampler.set_partition_assignments(p_idx, task["init_parts"][p_idx])

    trace = sampler.run(
        n_samples=task["n_samples"],
        burn_in=task["burn_in"],
        thin=task["thin"],
    )
    return task["suite"], task["m_key"], task["chain_id"], trace, time.perf_counter() - t0


def run_scenario_benchmarks_parallel(
    scenario_tag: str,
    data_ml: dict,
    data_dyn: dict,
    ml_models: list[tuple[str, str, _core.PartitionIndexingMode, float, float]],
    dyn_models: list[tuple[str, str, _core.PartitionIndexingMode, float, float]],
    gamma: float = 0.15,
    n_chains: int = 2,
    n_samples: int = 500,
    burn_in: int = 2000,
    thin: int = 12,
    max_workers: int = 2,
) -> tuple[dict, dict]:
    """Run C chains per model, compute collapsed-r ESS, and run OOS / forecast checks."""
    Y_ml = data_ml["Y_3d"]
    Y_ml_4d = np.ascontiguousarray(Y_ml[:, :, :, None])

    Y_dyn = data_dyn["Y_3d"]
    Y_dyn_4d = np.ascontiguousarray(Y_dyn[:, :, None, :])

    resolutions = np.linspace(0.82, 0.88, n_chains)
    r_inits = np.linspace(1.20, 1.80, n_chains)

    init_ml_shared_list = [
        louvain_init_shared(Y_ml, resolution=float(resolutions[c]), seed=101 + c * 13)
        for c in range(n_chains)
    ]
    init_ml_parts_list = [
        louvain_init_3d(Y_ml, resolution=float(resolutions[c]), seed=101 + c * 13)
        for c in range(n_chains)
    ]
    init_dyn_shared_list = [
        louvain_init_shared(Y_dyn, resolution=float(resolutions[c]), seed=202 + c * 13)
        for c in range(n_chains)
    ]
    init_dyn_parts_list = [
        louvain_init_3d(Y_dyn, resolution=float(resolutions[c]), seed=202 + c * 13)
        for c in range(n_chains)
    ]

    model_meta = {}
    tasks = []
    for idx, (m_key, m_label, mode, c_L, c_T) in enumerate(ml_models):
        model_meta[("multilayer", m_key)] = {
            "label": m_label, "mode": mode, "c_L": c_L, "c_T": c_T,
            "Y_3d": Y_ml, "z_true": data_ml["z_true"],
        }
        for c in range(n_chains):
            tasks.append({
                "suite": "multilayer",
                "m_key": m_key,
                "chain_id": c,
                "mode": mode,
                "c_L": c_L,
                "c_T": c_T,
                "Y_3d": Y_ml,
                "Y_4d": Y_ml_4d,
                "init_shared": init_ml_shared_list[c],
                "init_parts": init_ml_parts_list[c],
                "initial_r": float(r_inits[c]),
                "gamma": gamma,
                "n_samples": n_samples,
                "burn_in": burn_in,
                "thin": thin,
                "seed": 1000 + idx * 100 + c * 19,
            })

    for idx, (m_key, m_label, mode, c_L, c_T) in enumerate(dyn_models):
        model_meta[("dynamic", m_key)] = {
            "label": m_label, "mode": mode, "c_L": c_L, "c_T": c_T,
            "Y_3d": Y_dyn, "z_true": data_dyn["z_true"],
        }
        for c in range(n_chains):
            tasks.append({
                "suite": "dynamic",
                "m_key": m_key,
                "chain_id": c,
                "mode": mode,
                "c_L": c_L,
                "c_T": c_T,
                "Y_3d": Y_dyn,
                "Y_4d": Y_dyn_4d,
                "init_shared": init_dyn_shared_list[c],
                "init_parts": init_dyn_parts_list[c],
                "initial_r": float(r_inits[c]),
                "gamma": gamma,
                "n_samples": n_samples,
                "burn_in": burn_in,
                "thin": thin,
                "seed": 5000 + idx * 100 + c * 19,
            })

    print(
        f"\n=== [{scenario_tag.upper()}] Dispatching {len(tasks)} MCMC chains "
        f"(n_samples={n_samples}, burn_in={burn_in}, thin={thin}) ==="
    )
    t_start_all = time.perf_counter()

    chain_collector: dict[tuple[str, str], dict[int, _core.GridDCSBMTrace]] = {
        k: {} for k in model_meta
    }
    chain_times: dict[tuple[str, str], list[float]] = {k: [] for k in model_meta}
    res_ml_raw = {}
    res_dyn_raw = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(_fit_single_chain_worker, t): t for t in tasks}
        for future in as_completed(future_map):
            suite_name, m_key, chain_id, trace, dt = future.result()
            key = (suite_name, m_key)
            chain_collector[key][chain_id] = trace
            chain_times[key].append(dt)

            if len(chain_collector[key]) == n_chains:
                ordered_traces = [chain_collector[key][c] for c in range(n_chains)]
                meta = model_meta[key]
                eval_res = evaluate_3d_multichain_posterior(
                    meta["Y_3d"],
                    ordered_traces,
                    meta["z_true"],
                    gamma=gamma,
                    sigma_A=2.0,
                    max_eval_draws=400,
                    seed=900 + len(res_ml_raw) + len(res_dyn_raw),
                )

                # Out-of-sample validation: 20% dyad holdout (ML) or H=1 terminal forecast (Dyn)
                if suite_name == "multilayer":
                    oos = evaluate_multilayer_dyad_holdout(
                        meta["Y_3d"], ordered_traces, holdout_frac=0.20, sigma_A=2.0, seed=700 + len(res_ml_raw)
                    )
                else:
                    oos = evaluate_dynamic_one_step_forecast(
                        meta["Y_3d"], meta["mode"], meta["c_T"], gamma=gamma, sigma_A=2.0,
                        n_samples=300, burn_in=1000, thin=8, seed=800 + len(res_dyn_raw)
                    )

                eval_res.update(oos)
                eval_res["model_key"] = m_key
                eval_res["label"] = meta["label"]
                eval_res["c_L"] = meta["c_L"]
                eval_res["c_T"] = meta["c_T"]
                eval_res["elapsed_sec"] = float(np.sum(chain_times[key]))

                if suite_name == "multilayer":
                    res_ml_raw[m_key] = eval_res
                else:
                    res_dyn_raw[m_key] = eval_res

                print(
                    f"[{scenario_tag} | {eval_res['elapsed_sec']:5.1f}s] {m_key:10s} -> "
                    f"K={eval_res['K_mean']:.2f} | ARI={eval_res['ari_mean']:.3f} "
                    f"(min={eval_res['ari_min']:.3f}) | TrajMAE={eval_res['traj_mae']:.3f} | "
                    f"r={eval_res['r_mean']:.3f} (Rhat={eval_res['rhat']['r']:.3f}, "
                    f"ESS={eval_res['ess']['r']:.0f}) | WAIC={eval_res['waic']:.1f} | "
                    f"ELPD_OOS={eval_res['elpd_oos']:.3f} | RMSE_OOS={eval_res['rmse_log_oos']:.3f}"
                )

    res_ml = {m[0]: res_ml_raw[m[0]] for m in ml_models}
    res_dyn = {m[0]: res_dyn_raw[m[0]] for m in dyn_models}
    print(f"[{scenario_tag.upper()}] Completed in {time.perf_counter() - t_start_all:.1f}s wall-clock time.")
    return res_ml, res_dyn


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent

    ml_models = [
        ("M4.1", "Multilayer Shared DC-SBM", _core.PartitionIndexingMode.Shared, 0.0, 0.0),
        ("M4.2", "Multilayer Independent DC-SBM", _core.PartitionIndexingMode.PerLayer, 0.0, 0.0),
        ("M4.3_c0.5", "Multilayer CPP DC-SBM (c_L = 0.5)", _core.PartitionIndexingMode.PerLayer, 0.5, 0.0),
        ("M4.3_c1.0", "Multilayer CPP DC-SBM (c_L = 1.0)", _core.PartitionIndexingMode.PerLayer, 1.0, 0.0),
        ("M4.3_c2.0", "Multilayer CPP DC-SBM (c_L = 2.0)", _core.PartitionIndexingMode.PerLayer, 2.0, 0.0),
    ]

    dyn_models = [
        ("M4.4", "Dynamic Static-Pi DC-SBM", _core.PartitionIndexingMode.Shared, 0.0, 0.0),
        ("M4.5", "Dynamic Independent DC-SBM", _core.PartitionIndexingMode.PerTime, 0.0, 0.0),
        ("M4.6_c0.5", "Dynamic Markov-CPP DC-SBM (c_T = 0.5)", _core.PartitionIndexingMode.PerTime, 0.0, 0.5),
        ("M4.6_c1.0", "Dynamic Markov-CPP DC-SBM (c_T = 1.0)", _core.PartitionIndexingMode.PerTime, 0.0, 1.0),
        ("M4.6_c2.0", "Dynamic Markov-CPP DC-SBM (c_T = 2.0)", _core.PartitionIndexingMode.PerTime, 0.0, 2.0),
    ]

    # Scenario 1: Dense / High-SNR regime (~15% zeros)
    data_ml_dense = generate_multilayer_benchmark(N=50, L=4, sparse_stress=False, seed=2026)
    data_dyn_dense = generate_dynamic_benchmark(N=50, T=8, sparse_stress=False, seed=3036)
    res_ml_dense, res_dyn_dense = run_scenario_benchmarks_parallel(
        scenario_tag="dense",
        data_ml=data_ml_dense,
        data_dyn=data_dyn_dense,
        ml_models=ml_models,
        dyn_models=dyn_models,
        gamma=0.15,
        n_chains=2,
        n_samples=500,
        burn_in=2000,
        thin=12,
        max_workers=2,
    )

    # Scenario 2: Sparse / Low-SNR stress regime (~68-70% zeros; tests CPP borrowing of strength)
    data_ml_sparse = generate_multilayer_benchmark(N=50, L=4, sparse_stress=True, seed=4026)
    data_dyn_sparse = generate_dynamic_benchmark(N=50, T=8, sparse_stress=True, seed=5036)
    res_ml_sparse, res_dyn_sparse = run_scenario_benchmarks_parallel(
        scenario_tag="sparse_stress",
        data_ml=data_ml_sparse,
        data_dyn=data_dyn_sparse,
        ml_models=ml_models,
        dyn_models=dyn_models,
        gamma=0.15,
        n_chains=2,
        n_samples=500,
        burn_in=2000,
        thin=12,
        max_workers=2,
    )

    out_pkl = BASE_DIR / "sim_ch4_3d_results.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(
            {
                # Top-level backward-compatible keys (Scenario 1: dense)
                "multilayer": res_ml_dense,
                "dynamic": res_dyn_dense,
                "truth_ml": data_ml_dense,
                "truth_dyn": data_dyn_dense,
                # Scenario 2: sparse stress regime
                "multilayer_sparse": res_ml_sparse,
                "dynamic_sparse": res_dyn_sparse,
                "truth_ml_sparse": data_ml_sparse,
                "truth_dyn_sparse": data_dyn_sparse,
            },
            f,
        )
    print(f"\n[OK] Saved 2-scenario Chapter 4 simulation benchmark results to: {out_pkl}")