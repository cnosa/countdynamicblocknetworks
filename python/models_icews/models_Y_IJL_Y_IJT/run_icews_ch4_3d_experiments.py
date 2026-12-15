import json
import os
import pickle
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.special import expit, gammaln, logsumexp
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from countdynamicblocknetworks import _core


# ==============================================================================
# 1. DATA LOADING & METADATA EXTRACTION FOR ICEWS PROJECTIONS
# ==============================================================================
def _extract_array_from_npz(npz_path: Path) -> np.ndarray:
    """Extract a 3D integer count tensor (N, N, M) from dense or indexed sparse-slice .npz formats."""
    with np.load(npz_path, allow_pickle=True) as data:
        a_keys = sorted(
            [k for k in data.files if k.startswith("A_") and k[2:].isdigit()],
            key=lambda s: int(s[2:]),
        )
        if a_keys:
            slices = []
            for k in a_keys:
                obj = data[k]
                item = obj.item() if (isinstance(obj, np.ndarray) and obj.ndim == 0) else obj
                mat = item.toarray() if hasattr(item, "toarray") else np.asarray(item)
                slices.append(np.asarray(mat, dtype=np.int64))
            return np.stack(slices, axis=2)

        for k in ["Y", "Y_IJL", "Y_IJT", "tensor", "counts", "data", "A", "arr_0"]:
            if k in data.files:
                obj = data[k]
                if isinstance(obj, np.ndarray) and obj.ndim == 3 and obj.dtype != object:
                    return np.asarray(obj, dtype=np.int64)

        for k in data.files:
            obj = data[k]
            if isinstance(obj, np.ndarray) and obj.ndim == 3 and obj.dtype != object:
                return np.asarray(obj, dtype=np.int64)

        for k in data.files:
            obj = data[k]
            if isinstance(obj, np.ndarray) and obj.dtype == object:
                if obj.ndim == 0 and hasattr(obj.item(), "toarray"):
                    arr = obj.item().toarray()
                    if arr.ndim == 3:
                        return np.asarray(arr, dtype=np.int64)
                elif obj.ndim == 1 and len(obj) > 0:
                    slices = [
                        item.toarray() if hasattr(item, "toarray") else np.asarray(item)
                        for item in obj
                    ]
                    if all(s.ndim == 2 for s in slices):
                        return np.stack(slices, axis=2).astype(np.int64)

        summary = {
            k: (type(data[k]).__name__, getattr(data[k], "shape", None), getattr(data[k], "dtype", None))
            for k in data.files
        }
        raise ValueError(f"Could not extract 3D array from {npz_path}. Keys found: {summary}")


def load_icews_3d_projections(base_dir: Path) -> dict[str, Any]:
    ijl_path = base_dir / "ICEWS_top50_proj_IJL.npz"
    ijt_path = base_dir / "ICEWS_top50_proj_IJT.npz"
    meta_path = base_dir / "ICEWS_top50_projections_metadata.json"

    Y_IJL = _extract_array_from_npz(ijl_path)
    Y_IJT = _extract_array_from_npz(ijt_path)

    N = Y_IJL.shape[0]
    L = Y_IJL.shape[2]
    T = Y_IJT.shape[2]

    for l in range(L):
        np.fill_diagonal(Y_IJL[:, :, l], 0)
    for t in range(T):
        np.fill_diagonal(Y_IJT[:, :, t], 0)

    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    actors = (
        metadata.get("actors")
        or metadata.get("countries")
        or metadata.get("nodes")
        or [f"Actor_{i:02d}" for i in range(N)]
    )
    layers = (
        metadata.get("layers")
        or metadata.get("cameo_layers")
        or [
            "Verbal Cooperation",
            "Material Cooperation",
            "Verbal Conflict",
            "Material Conflict",
        ][:L]
    )
    time_labels = (
        metadata.get("time_labels")
        or metadata.get("dates")
        or metadata.get("periods")
        or [f"t_{t:03d}" for t in range(T)]
    )

    return {
        "Y_IJL": Y_IJL,
        "Y_IJT": Y_IJT,
        "N": N,
        "L": L,
        "T": T,
        "actors": list(actors),
        "layers": list(layers),
        "time_labels": list(time_labels),
        "metadata": metadata,
    }


def compute_empirical_mu_A(Y_3d: np.ndarray, initial_r: float = 1.5) -> float:
    """Compute empirical log-rate center mu_A = log(mean_off_diag(Y) / initial_r)."""
    N, _, M = Y_3d.shape
    off_diag_3d = (~np.eye(N, dtype=bool))[:, :, None] & np.ones((1, 1, M), dtype=bool)
    mean_y = float(np.mean(Y_3d[off_diag_3d]))
    return float(np.log(max(mean_y / max(initial_r, 1e-6), 1e-4)))


# ==============================================================================
# 2. MCMC CONVERGENCE DIAGNOSTICS (ESS, GEWEKE) & POSTERIOR SUMMARY HELPERS
# ==============================================================================
def compute_ess_1d(x: np.ndarray) -> float:
    """Compute Effective Sample Size (ESS) via Geyer's initial monotone sequence estimator."""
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


def infer_slice_block_matrices(
    Y_3d: np.ndarray,
    partitions_m: np.ndarray,
    K_m: np.ndarray,
    a_out: np.ndarray,
    a_in: np.ndarray,
    r: float,
    mu_A: float = 0.0,
    sigma_A: float = 2.5,
    n_newton: int = 8,
) -> list[np.ndarray]:
    """Exact conditional Laplace mode (damped Newton-Raphson) of block log-rates A^{(m)}_{g,k}."""
    N, _, M = Y_3d.shape
    off_diag = ~np.eye(N, dtype=bool)
    inv_var_A = 1.0 / (sigma_A ** 2)
    per_layer_deg = a_out.ndim == 2

    A_list = []
    for m in range(M):
        z = partitions_m[m]
        K = int(K_m[m])
        y_m = Y_3d[:, :, m]

        ao = a_out[m] if per_layer_deg else a_out
        ai = a_in[m] if per_layer_deg else a_in
        deg_mat = ao[:, None] + ai[None, :]

        A_mat = np.full((K, K), mu_A, dtype=np.float64)
        for g in range(K):
            idx_g = np.where(z == g)[0]
            if len(idx_g) == 0:
                continue
            for k in range(K):
                idx_k = np.where(z == k)[0]
                if len(idx_k) == 0:
                    continue
                sub_mask = off_diag[np.ix_(idx_g, idx_k)]
                if not np.any(sub_mask):
                    continue
                y_sub = y_m[np.ix_(idx_g, idx_k)][sub_mask].astype(np.float64)
                d_sub = deg_mat[np.ix_(idx_g, idx_k)][sub_mask]
                yr_sub = y_sub + r

                sum_y = float(np.sum(y_sub))
                base_rate = float(r * np.sum(np.exp(np.clip(d_sub, -15.0, 15.0))))
                a_val = float(np.clip(np.log((sum_y + 0.5) / (base_rate + 0.5)), mu_A - 8.0, mu_A + 8.0))

                for _ in range(n_newton):
                    eta = np.clip(d_sub + a_val, -25.0, 25.0)
                    p = expit(eta)
                    grad = -(a_val - mu_A) * inv_var_A + float(np.sum(y_sub - yr_sub * p))
                    hess = -inv_var_A - float(np.sum(yr_sub * p * (1.0 - p)))
                    step = np.clip(-grad / min(hess, -1e-8), -2.5, 2.5)
                    a_val = float(np.clip(a_val + step, mu_A - 12.0, mu_A + 12.0))
                    if abs(step) < 1e-7:
                        break

                A_mat[g, k] = a_val

        A_list.append(A_mat)
    return A_list


def compute_min_vi_partition(pm: np.ndarray, gamma: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Compute Posterior Similarity Matrix (PSM) and Min-VI point partition estimate."""
    S, N = pm.shape
    psm = np.mean(pm[:, :, None] == pm[:, None, :], axis=0, dtype=np.float64)

    uniq, cnts = np.unique(pm, axis=0, return_counts=True)
    w = cnts / cnts.sum()
    U = len(uniq)

    if U > 300:
        top_idx = np.argsort(-cnts)[:300]
        uniq = uniq[top_idx]
        w = cnts[top_idx] / cnts[top_idx].sum()
        U = len(uniq)

    dmat = np.zeros((U, U), dtype=np.float64)
    for a in range(U):
        for b in range(a + 1, U):
            d = _core.variation_of_information(uniq[a], uniq[b], gamma=gamma)
            dmat[a, b] = d
            dmat[b, a] = d
    z_hat = uniq[int(np.argmin(dmat @ w))]
    return z_hat.astype(np.int32), psm


def louvain_init_3d(Y_3d: np.ndarray, resolution: float = 0.85, seed: int = 42) -> list[list[int]]:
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
# 2B. PARALLEL TEMPERING (PT-MCMC) ENGINE FOR MULTILAYER Y^{I,J,L} (L = 4)
# ==============================================================================
class _ColdTraceContainer:
    """Trace container mirroring _core.GridDCSBMTrace for downstream compatibility."""

    def __init__(self, partitions, K, a_out, a_in, r, log_likelihood, rgsm_acc):
        self.partitions = partitions
        self.K = K
        self.a_out = a_out
        self.a_in = a_in
        self.r = r
        self.log_likelihood = log_likelihood
        self.rgsm_acceptance_rate = rgsm_acc


def run_multilayer_parallel_tempering(
    Y_3d: np.ndarray,
    Y_4d: np.ndarray,
    mode: _core.PartitionIndexingMode,
    gamma: float,
    c_L: float,
    per_layer_degrees: bool,
    sigma_a: float,
    mu_A: float,
    sigma_A: float,
    a_r: float,
    b_r: float,
    initial_r: float,
    n_samples: int = 500,
    burn_in: int = 2500,
    thin: int = 8,
    n_chains: int = 10,
    beta_min: float = 0.08,
    swap_every: int = 2,
    seed: int = 42,
) -> tuple[Any, float, float, dict[str, Any]]:
    """
    Parallel Tempering MCMC for dense multilayer count tensors Y^{I,J,L}.
    Maintains C=10 tempered replicas over a geometric inverse-temperature ladder
    beta_c in [beta_min, 1.0], initialized with multi-resolution Louvain partitions
    and performing exact Metropolis-Hastings replica exchanges every `swap_every` sweeps.
    """
    if hasattr(_core, "GridParallelTemperingSampler"):
        move_cfg = _core.PartitionMoveConfig()
        move_cfg.m_aux = 3
        move_cfg.n_rgsm_scans = 6
        move_cfg.do_split_merge = True
        pt_sampler = _core.GridParallelTemperingSampler(
            Y_4d,
            n_chains=n_chains,
            beta_min=beta_min,
            mode=mode,
            gamma=gamma,
            c_L=c_L,
            c_T=0.0,
            per_layer_degrees=per_layer_degrees,
            sigma_a=sigma_a,
            mu_A=mu_A,
            sigma_A=sigma_A,
            a_r=a_r,
            b_r=b_r,
            initial_r=initial_r,
            move_cfg=move_cfg,
            seed=seed,
        )
        resolutions = np.linspace(0.55, 1.45, n_chains)
        for c, res in enumerate(resolutions):
            if mode == _core.PartitionIndexingMode.Shared:
                pt_sampler.set_chain_initial_partition(
                    c, 0, louvain_init_shared(Y_3d, resolution=float(res), seed=seed + c)
                )
            else:
                parts_c = louvain_init_3d(Y_3d, resolution=float(res), seed=seed + c)
                for l in range(Y_3d.shape[2]):
                    pt_sampler.set_chain_initial_partition(c, l, parts_c[l])
        pt_res = pt_sampler.run(n_samples=n_samples, burn_in=burn_in, thin=thin, swap_every=swap_every)
        cold = pt_res.cold_trace
        pt_meta = {
            "n_chains": n_chains,
            "beta_min": beta_min,
            "betas": np.asarray(pt_res.betas, dtype=np.float64),
            "swap_rates": np.asarray(pt_res.swap_acceptance_rates, dtype=np.float64),
            "engine": "native_cpp_pt",
        }
        return cold, float(pt_sampler.psi_L), float(pt_sampler.psi_T), pt_meta

    rng = np.random.default_rng(seed)
    N, _, L = Y_3d.shape
    off_diag_3d = (~np.eye(N, dtype=bool))[:, :, None] & np.ones((1, 1, L), dtype=bool)
    y_obs = Y_3d[off_diag_3d].astype(np.float64)

    betas = np.geomspace(1.0, beta_min, n_chains)
    resolutions = np.linspace(0.55, 1.45, n_chains)

    samplers = []
    current_parts = []
    for c in range(n_chains):
        beta_c = float(betas[c])
        Y_4d_c = np.ascontiguousarray(np.round(Y_4d * beta_c).astype(np.int64))
        move_cfg = _core.PartitionMoveConfig()
        move_cfg.m_aux = 3
        move_cfg.n_rgsm_scans = 6 if c == 0 else 4
        move_cfg.do_split_merge = True

        samp_c = _core.GridDCSBMSampler(
            Y_4d_c,
            mode=mode,
            gamma=gamma,
            c_L=c_L * beta_c,
            c_T=0.0,
            per_layer_degrees=per_layer_degrees,
            sigma_a=sigma_a,
            mu_A=mu_A,
            sigma_A=sigma_A,
            a_r=a_r,
            b_r=b_r,
            initial_r=initial_r,
            move_cfg=move_cfg,
            seed=seed + c * 313,
        )
        if mode == _core.PartitionIndexingMode.Shared:
            z_init = louvain_init_shared(Y_3d, resolution=float(resolutions[c]), seed=seed + c)
            samp_c.set_partition_assignments(0, z_init)
            current_parts.append([list(z_init)])
        else:
            z_init_3d = louvain_init_3d(Y_3d, resolution=float(resolutions[c]), seed=seed + c)
            for l in range(L):
                samp_c.set_partition_assignments(l, z_init_3d[l])
            current_parts.append([list(z) for z in z_init_3d])
        samplers.append(samp_c)

    def _exact_cold_log_target(
        parts_list: list[list[int]],
        r_val: float,
        a_out_v: np.ndarray,
        a_in_v: np.ndarray,
    ) -> float:
        P_len = len(parts_list)
        parts_np = np.asarray(parts_list, dtype=np.int32)
        if P_len == 1 and L > 1:
            parts_full = np.repeat(parts_np, L, axis=0)
        else:
            parts_full = parts_np
        K_full = np.array([int(parts_full[l].max() + 1) for l in range(L)], dtype=np.int32)

        if per_layer_degrees and a_out_v.size == N * L:
            ao_mat = a_out_v.reshape(L, N)
            ai_mat = a_in_v.reshape(L, N)
        else:
            ao_mat = a_out_v
            ai_mat = a_in_v

        A_s = infer_slice_block_matrices(
            Y_3d, parts_full, K_full, ao_mat, ai_mat, r_val, mu_A=mu_A, sigma_A=sigma_A, n_newton=5
        )
        H_s = np.zeros_like(Y_3d, dtype=np.float64)
        for l in range(L):
            zl = parts_full[l]
            ao = ao_mat[l] if per_layer_degrees else ao_mat
            ai = ai_mat[l] if per_layer_degrees else ai_mat
            H_s[:, :, l] = ao[:, None] + ai[None, :] + A_s[l][np.ix_(zl, zl)]

        h_vec = H_s[off_diag_3d]
        ll = float(np.sum(
            gammaln(y_obs + r_val)
            - gammaln(r_val)
            - gammaln(y_obs + 1.0)
            + y_obs * h_vec
            - (y_obs + r_val) * np.logaddexp(0.0, h_vec)
        ))
        lp_vi = 0.0
        if c_L > 0.0 and P_len > 1:
            for l in range(1, P_len):
                lp_vi -= c_L * _core.variation_of_information(parts_np[l], parts_np[l - 1], gamma=gamma)
        return ll + lp_vi

    total_iters = burn_in + n_samples * thin
    swap_attempts = np.zeros(n_chains - 1, dtype=np.int64)
    swap_accepts = np.zeros(n_chains - 1, dtype=np.int64)

    cold_partitions = []
    cold_K = []
    cold_a_out = []
    cold_a_in = []
    cold_r = []
    cold_ll = []
    cold_rgsm_rates = []

    step = 0
    while step < total_iters:
        chunk = min(swap_every, total_iters - step)
        last_traces = [None] * n_chains
        for c in range(n_chains):
            tr_c = samplers[c].run(n_samples=1, burn_in=max(0, chunk - 1), thin=1)
            last_traces[c] = tr_c
            p_last = np.asarray(tr_c.partitions[-1], dtype=np.int32)
            current_parts[c] = [p_last[p_i].tolist() for p_i in range(p_last.shape[0])]

        step += chunk

        parity = (step // max(1, swap_every)) % 2
        for c in range(parity, n_chains - 1, 2):
            swap_attempts[c] += 1
            tr_lo = last_traces[c]
            tr_hi = last_traces[c + 1]
            lp_lo = _exact_cold_log_target(
                current_parts[c],
                float(tr_lo.r[-1]),
                np.asarray(tr_lo.a_out[-1], dtype=np.float64),
                np.asarray(tr_lo.a_in[-1], dtype=np.float64),
            )
            lp_hi = _exact_cold_log_target(
                current_parts[c + 1],
                float(tr_hi.r[-1]),
                np.asarray(tr_hi.a_out[-1], dtype=np.float64),
                np.asarray(tr_hi.a_in[-1], dtype=np.float64),
            )
            log_alpha = (betas[c] - betas[c + 1]) * (lp_hi - lp_lo)
            if np.log(rng.uniform()) < log_alpha:
                swap_accepts[c] += 1
                current_parts[c], current_parts[c + 1] = current_parts[c + 1], current_parts[c]
                for p_i, z_vec in enumerate(current_parts[c]):
                    samplers[c].set_partition_assignments(p_i, z_vec)
                for p_i, z_vec in enumerate(current_parts[c + 1]):
                    samplers[c + 1].set_partition_assignments(p_i, z_vec)

        if step > burn_in and ((step - burn_in) % thin == 0):
            tr0 = samplers[0].run(n_samples=1, burn_in=1, thin=1)
            p0 = np.asarray(tr0.partitions[-1], dtype=np.int32)
            current_parts[0] = [p0[p_i].tolist() for p_i in range(p0.shape[0])]
            cold_partitions.append(p0)
            cold_K.append(np.asarray(tr0.K[-1], dtype=np.int32))
            cold_a_out.append(np.asarray(tr0.a_out[-1], dtype=np.float64))
            cold_a_in.append(np.asarray(tr0.a_in[-1], dtype=np.float64))
            cold_r.append(float(tr0.r[-1]))
            cold_ll.append(float(tr0.log_likelihood[-1]))
            cold_rgsm_rates.append(float(tr0.rgsm_acceptance_rate))

    swap_rates = swap_accepts / np.maximum(swap_attempts, 1)
    cold_trace = _ColdTraceContainer(
        partitions=np.stack(cold_partitions, axis=0),
        K=np.stack(cold_K, axis=0),
        a_out=np.stack(cold_a_out, axis=0),
        a_in=np.stack(cold_a_in, axis=0),
        r=np.asarray(cold_r, dtype=np.float64),
        log_likelihood=np.asarray(cold_ll, dtype=np.float64),
        rgsm_acc=float(np.mean(cold_rgsm_rates)) if cold_rgsm_rates else 0.0,
    )
    pt_meta = {
        "n_chains": n_chains,
        "beta_min": beta_min,
        "betas": betas,
        "swap_rates": swap_rates,
        "engine": "replica_exchange_cpp_pt",
    }
    return cold_trace, float(samplers[0].psi_L), float(samplers[0].psi_T), pt_meta


# ==============================================================================
# 3. COMPREHENSIVE POSTERIOR EVALUATION FOR REAL ICEWS 3D TENSORS
# ==============================================================================
def evaluate_icews_3d_trace(
    Y_3d: np.ndarray,
    trace: Any,
    z_ch3_ref: np.ndarray | None = None,
    per_layer_degrees: bool = False,
    gamma: float = 0.15,
    c_L: float = 0.0,
    c_T: float = 0.0,
    sigma_a: float = 1.0,
    mu_A: float = 0.0,
    sigma_A: float = 2.5,
    a_r: float = 2.0,
    b_r: float = 2.0,
    max_eval_draws: int = 300,
    store_full_psm: bool = True,
    seed: int = 999,
) -> dict[str, Any]:
    """Full Bayesian evaluation on real ICEWS 3D tensors with ESS & Geweke for r, LL, and Log-Posterior."""
    rng = np.random.default_rng(seed)
    N, _, M = Y_3d.shape
    off_diag_2d = ~np.eye(N, dtype=bool)
    off_diag_3d = off_diag_2d[:, :, None] & np.ones((1, 1, M), dtype=bool)
    y_obs = Y_3d[off_diag_3d].astype(np.float64)

    parts_arr = np.asarray(trace.partitions, dtype=np.int32)
    K_arr = np.asarray(trace.K, dtype=np.int32)
    a_out_raw = np.asarray(trace.a_out, dtype=np.float64)
    a_in_raw = np.asarray(trace.a_in, dtype=np.float64)
    r_arr = np.asarray(trace.r, dtype=np.float64)
    ll_arr = np.asarray(trace.log_likelihood, dtype=np.float64)

    S, P, _ = parts_arr.shape
    if per_layer_degrees and a_out_raw.shape[1] == N * M:
        a_out_arr = a_out_raw.reshape(S, M, N)
        a_in_arr = a_in_raw.reshape(S, M, N)
    else:
        a_out_arr = a_out_raw
        a_in_arr = a_in_raw

    if P == 1 and M > 1:
        parts_full = np.repeat(parts_arr, M, axis=1)
        K_full = np.repeat(K_arr, M, axis=1)
    else:
        parts_full = parts_arr
        K_full = K_arr

    if hasattr(trace, "log_posterior") and len(getattr(trace, "log_posterior")) == S:
        lpost_arr = np.asarray(getattr(trace, "log_posterior"), dtype=np.float64)
    else:
        lpost_arr = np.zeros(S, dtype=np.float64)
        inv_var_a = 1.0 / (sigma_a ** 2)
        c_pen = max(c_L, c_T)
        for s in range(S):
            r_s = float(r_arr[s])
            lp_r = (a_r - 1.0) * np.log(max(r_s, 1e-12)) - b_r * r_s
            lp_deg = -0.5 * inv_var_a * (
                float(np.sum(a_out_arr[s] ** 2)) + float(np.sum(a_in_arr[s] ** 2))
            )
            lp_vi = 0.0
            if c_pen > 0.0 and P > 1:
                for m in range(1, P):
                    lp_vi -= c_pen * _core.variation_of_information(
                        parts_arr[s, m], parts_arr[s, m - 1], gamma=gamma
                    )
            lpost_arr[s] = ll_arr[s] + lp_r + lp_deg + lp_vi

    # 1. Min-VI point estimates & PSMs
    z_vi_m = np.zeros((M, N), dtype=np.int32)
    psm_list = []
    if P == 1:
        z0, psm0 = compute_min_vi_partition(parts_arr[:, 0, :], gamma=gamma)
        z_vi_m[:] = z0[None, :]
        if store_full_psm:
            psm_list = [psm0]
        else:
            psm_mean = psm0
    else:
        psm_accum = np.zeros((N, N), dtype=np.float64)
        for m in range(M):
            zm, psm_m = compute_min_vi_partition(parts_full[:, m, :], gamma=gamma)
            z_vi_m[m] = zm
            psm_accum += psm_m
            if store_full_psm:
                psm_list.append(psm_m)
        psm_mean = psm_accum / M

    # 1B. Agreement with Chapter 3 Aggregated Partition (z_ch3_ref)
    if z_ch3_ref is not None:
        ari_vs_ch3 = np.array([adjusted_rand_score(z_ch3_ref, z_vi_m[m]) for m in range(M)])
        nmi_vs_ch3 = np.array([normalized_mutual_info_score(z_ch3_ref, z_vi_m[m]) for m in range(M)])
        vi_vs_ch3 = np.array([
            _core.variation_of_information(z_ch3_ref, z_vi_m[m], gamma=gamma) for m in range(M)
        ])
    else:
        ari_vs_ch3 = np.array([])
        nmi_vs_ch3 = np.array([])
        vi_vs_ch3 = np.array([])

    # 2. Structural continuity & cross-slice agreement metrics
    if M > 1:
        vi_consec = np.array([
            _core.variation_of_information(z_vi_m[m], z_vi_m[m - 1], gamma=gamma)
            for m in range(1, M)
        ])
        ari_consec = np.array([
            adjusted_rand_score(z_vi_m[m], z_vi_m[m - 1])
            for m in range(1, M)
        ])
        nmi_consec = np.array([
            normalized_mutual_info_score(z_vi_m[m], z_vi_m[m - 1])
            for m in range(1, M)
        ])
        if M <= 20:
            ari_mat = np.eye(M, dtype=np.float64)
            vi_mat = np.zeros((M, M), dtype=np.float64)
            for a in range(M):
                for b in range(a + 1, M):
                    ari_ab = adjusted_rand_score(z_vi_m[a], z_vi_m[b])
                    vi_ab = _core.variation_of_information(z_vi_m[a], z_vi_m[b], gamma=gamma)
                    ari_mat[a, b] = ari_mat[b, a] = ari_ab
                    vi_mat[a, b] = vi_mat[b, a] = vi_ab
        else:
            ari_mat = None
            vi_mat = None
    else:
        vi_consec = np.array([])
        ari_consec = np.array([])
        nmi_consec = np.array([])
        ari_mat = None
        vi_mat = None

    # 3. WAIC & Posterior Predictive Checks (PPC)
    idx_sub = np.linspace(0, S - 1, min(S, max_eval_draws), dtype=int)
    n_eval = len(idx_sub)
    log_lik_pt = np.zeros((n_eval, y_obs.size), dtype=np.float64)
    mu_accum = np.zeros_like(Y_3d, dtype=np.float64)
    ppc_disp, ppc_zero, ppc_max, ppc_outdeg_corr = [], [], [], []
    obs_outdeg = Y_3d.sum(axis=(1, 2)).astype(np.float64)

    for idx_i, s in enumerate(idx_sub):
        r_s = float(r_arr[s])
        A_list_s = infer_slice_block_matrices(
            Y_3d,
            parts_full[s],
            K_full[s],
            a_out_arr[s],
            a_in_arr[s],
            r_s,
            mu_A=mu_A,
            sigma_A=sigma_A,
        )
        H_s = np.zeros_like(Y_3d, dtype=np.float64)
        for m in range(M):
            zm = parts_full[s, m]
            ao = a_out_arr[s, m] if per_layer_degrees else a_out_arr[s]
            ai = a_in_arr[s, m] if per_layer_degrees else a_in_arr[s]
            H_s[:, :, m] = ao[:, None] + ai[None, :] + A_list_s[m][np.ix_(zm, zm)]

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
        y_rep_vec = rng.poisson(lam_rep)
        ppc_disp.append(np.var(y_rep_vec) / (np.mean(y_rep_vec) + 1e-12))
        ppc_zero.append(np.mean(y_rep_vec == 0))
        ppc_max.append(float(np.max(y_rep_vec)))

        Y_rep_3d = np.zeros_like(Y_3d, dtype=np.float64)
        Y_rep_3d[off_diag_3d] = y_rep_vec
        rep_outdeg = Y_rep_3d.sum(axis=(1, 2))
        ppc_outdeg_corr.append(float(np.corrcoef(obs_outdeg, rep_outdeg)[0, 1]))

    lppd = float(np.sum(logsumexp(log_lik_pt, axis=0) - np.log(n_eval)))
    p_waic = float(np.sum(np.var(log_lik_pt, axis=0, ddof=1)))
    waic = float(-2.0 * (lppd - p_waic))
    mu_hat = mu_accum / n_eval
    corr_log = float(np.corrcoef(np.log1p(y_obs), np.log1p(mu_hat[off_diag_3d]))[0, 1])
    rmse_log = float(np.sqrt(np.mean((np.log1p(y_obs) - np.log1p(mu_hat[off_diag_3d])) ** 2)))

    Y_agg_obs = Y_3d.sum(axis=2)[off_diag_2d].astype(np.float64)
    mu_agg_hat = mu_hat.sum(axis=2)[off_diag_2d]
    corr_log_agg_2d = float(np.corrcoef(np.log1p(Y_agg_obs), np.log1p(mu_agg_hat))[0, 1])
    rmse_log_agg_2d = float(np.sqrt(np.mean((np.log1p(Y_agg_obs) - np.log1p(mu_agg_hat)) ** 2)))

    # 4. MCMC Convergence Diagnostics (ESS & Geweke)
    K_mean_per_draw = np.mean(K_full, axis=1)
    ess_r = compute_ess_1d(r_arr)
    ess_ll = compute_ess_1d(ll_arr)
    ess_lpost = compute_ess_1d(lpost_arr)
    ess_K = compute_ess_1d(K_mean_per_draw)
    geweke_r = compute_geweke_z(r_arr)
    geweke_ll = compute_geweke_z(ll_arr)
    geweke_lpost = compute_geweke_z(lpost_arr)
    geweke_K = compute_geweke_z(K_mean_per_draw)

    a_out_2d = a_out_arr.reshape(S, -1)
    a_in_2d = a_in_arr.reshape(S, -1)
    ess_a_out = [compute_ess_1d(a_out_2d[:, j]) for j in range(a_out_2d.shape[1])]
    ess_a_in = [compute_ess_1d(a_in_2d[:, j]) for j in range(a_in_2d.shape[1])]

    A_vi_mean = infer_slice_block_matrices(
        Y_3d,
        z_vi_m,
        np.array([int(z_vi_m[m].max() + 1) for m in range(M)]),
        np.mean(a_out_arr, axis=0),
        np.mean(a_in_arr, axis=0),
        float(np.mean(r_arr)),
        mu_A=mu_A,
        sigma_A=sigma_A,
    )

    return {
        "z_vi_m": z_vi_m,
        "A_vi_mean": A_vi_mean,
        "psm_list": psm_list if store_full_psm else None,
        "psm_mean": psm_mean if not store_full_psm else np.mean(psm_list, axis=0),
        "K_mean": float(np.mean(K_full)),
        "K_sd": float(np.std(K_full)),
        "K_per_slice_mean": np.mean(K_full, axis=0),
        "K_per_slice_ci": np.percentile(K_full, [2.5, 97.5], axis=0),
        "ari_vs_ch3": ari_vs_ch3,
        "nmi_vs_ch3": nmi_vs_ch3,
        "vi_vs_ch3": vi_vs_ch3,
        "vi_consec": vi_consec,
        "ari_consec": ari_consec,
        "nmi_consec": nmi_consec,
        "ari_mat": ari_mat,
        "vi_mat": vi_mat,
        "a_out_mean": np.mean(a_out_arr, axis=0),
        "a_out_ci": np.percentile(a_out_arr, [2.5, 97.5], axis=0),
        "a_in_mean": np.mean(a_in_arr, axis=0),
        "a_in_ci": np.percentile(a_in_arr, [2.5, 97.5], axis=0),
        "r_mean": float(np.mean(r_arr)),
        "r_sd": float(np.std(r_arr)),
        "r_ci": np.percentile(r_arr, [2.5, 97.5]),
        "waic": waic,
        "lppd": lppd,
        "p_waic": p_waic,
        "corr_log": corr_log,
        "rmse_log": rmse_log,
        "corr_log_agg_2d": corr_log_agg_2d,
        "rmse_log_agg_2d": rmse_log_agg_2d,
        "obs_disp": float(np.var(y_obs) / np.mean(y_obs)),
        "ppc_disp_mean": float(np.mean(ppc_disp)),
        "ppc_disp_ci": np.percentile(ppc_disp, [2.5, 97.5]),
        "obs_zero": float(np.mean(y_obs == 0)),
        "ppc_zero_mean": float(np.mean(ppc_zero)),
        "ppc_zero_ci": np.percentile(ppc_zero, [2.5, 97.5]),
        "obs_max": float(np.max(y_obs)),
        "ppc_max_mean": float(np.mean(ppc_max)),
        "ppc_outdeg_corr_mean": float(np.mean(ppc_outdeg_corr)),
        "rgsm_acc": float(trace.rgsm_acceptance_rate),
        "ll_mean": float(np.mean(ll_arr)),
        "lpost_mean": float(np.mean(lpost_arr)),
        "ess": {
            "r": ess_r,
            "log_lik": ess_ll,
            "log_posterior": ess_lpost,
            "K_mean": ess_K,
            "a_out_min": float(np.min(ess_a_out)),
            "a_out_median": float(np.median(ess_a_out)),
            "a_in_min": float(np.min(ess_a_in)),
            "a_in_median": float(np.median(ess_a_in)),
        },
        "geweke": {
            "r": geweke_r,
            "log_lik": geweke_ll,
            "log_posterior": geweke_lpost,
            "K_mean": geweke_K,
        },
        "traces_summary": {
            "r_trace": r_arr,
            "ll_trace": ll_arr,
            "lpost_trace": lpost_arr,
            "K_mean_trace": K_mean_per_draw,
        },
    }


# ==============================================================================
# 4. CHAPTER 3 BASELINE LOADER
# ==============================================================================
def load_and_align_chapter3_baseline(
    base_dir: Path,
    Y_IJL: np.ndarray,
    max_eval_draws: int = 400,
) -> dict[str, Any]:
    ch3_dir = base_dir.parent / "models_Y_IJ"
    m31_pkl = ch3_dir / "icews_yij_m31_results.pkl"
    cv3_pkl = ch3_dir / "icews_yij_ablation_5fold_cv.pkl"

    if not m31_pkl.exists():
        raise FileNotFoundError(f"Saved Chapter 3 results not found at: {m31_pkl}")

    with open(m31_pkl, "rb") as f:
        m31_data = pickle.load(f)

    ch3_cv_data = None
    if cv3_pkl.exists():
        with open(cv3_pkl, "rb") as f:
            ch3_cv_data = pickle.load(f)

    trace = m31_data["trace"]
    summaries = m31_data["summaries"]
    diag_ppc = summaries["diag_ppc"]

    parts = np.asarray(trace["partitions"], dtype=np.int32)
    K_arr = np.asarray(trace["K"], dtype=np.int32)
    mu0_arr = np.asarray(trace["mu0"], dtype=np.float64)
    a_out_arr = np.asarray(trace["a_out"], dtype=np.float64)
    a_in_arr = np.asarray(trace["a_in"], dtype=np.float64)
    A_list_trace = trace["A"]
    r_arr = np.asarray(trace["r"], dtype=np.float64)

    N, _, L = Y_IJL.shape
    off_diag_3d = (~np.eye(N, dtype=bool))[:, :, None] & np.ones((1, 1, L), dtype=bool)
    y_obs_3d = Y_IJL[off_diag_3d].astype(np.float64)

    layer_totals = Y_IJL.sum(axis=(0, 1)).astype(np.float64)
    layer_shares = layer_totals / np.sum(layer_totals)
    log_layer_shares = np.log(np.maximum(layer_shares, 1e-12))
    log_L = np.log(float(L))

    S = len(r_arr)
    idx_sub = np.linspace(0, S - 1, min(S, max_eval_draws), dtype=int)
    n_eval = len(idx_sub)

    ll_pt_uniform = np.zeros((n_eval, y_obs_3d.size), dtype=np.float64)
    ll_pt_proportional = np.zeros((n_eval, y_obs_3d.size), dtype=np.float64)

    for idx_i, s in enumerate(idx_sub):
        r_s = float(r_arr[s])
        zs = parts[s]
        As = np.asarray(A_list_trace[s], dtype=np.float64)
        H_2d = mu0_arr[s] + a_out_arr[s][:, None] + a_in_arr[s][None, :] + As[np.ix_(zs, zs)]

        h_u = np.repeat((H_2d - log_L)[:, :, None], L, axis=2)[off_diag_3d]
        ll_pt_uniform[idx_i] = (
            gammaln(y_obs_3d + r_s)
            - gammaln(r_s)
            - gammaln(y_obs_3d + 1.0)
            + y_obs_3d * h_u
            - (y_obs_3d + r_s) * np.logaddexp(0.0, h_u)
        )

        h_p = (H_2d[:, :, None] + log_layer_shares[None, None, :])[off_diag_3d]
        ll_pt_proportional[idx_i] = (
            gammaln(y_obs_3d + r_s)
            - gammaln(r_s)
            - gammaln(y_obs_3d + 1.0)
            + y_obs_3d * h_p
            - (y_obs_3d + r_s) * np.logaddexp(0.0, h_p)
        )

    lppd_unif = float(np.sum(logsumexp(ll_pt_uniform, axis=0) - np.log(n_eval)))
    p_waic_unif = float(np.sum(np.var(ll_pt_uniform, axis=0, ddof=1)))
    waic_unif = float(-2.0 * (lppd_unif - p_waic_unif))

    lppd_prop = float(np.sum(logsumexp(ll_pt_proportional, axis=0) - np.log(n_eval)))
    p_waic_prop = float(np.sum(np.var(ll_pt_proportional, axis=0, ddof=1)))
    waic_prop = float(-2.0 * (lppd_prop - p_waic_prop))

    return {
        "source_pkl": str(m31_pkl),
        "model_key": m31_data.get("model", "M3.1_Static_NB_DCSBM"),
        "label": "Ch.3 Static NB DC-SBM (PT-MCMC, Y^{I,J})",
        "z_vi": np.asarray(summaries["z_vi"], dtype=np.int32),
        "K_vi": int(summaries["K_vi"]),
        "K_mean": float(np.mean(K_arr)),
        "K_mode": int(summaries["K_mode"]),
        "K_ci": np.asarray(summaries["K_ci"]),
        "P_sim": np.asarray(summaries["P_sim"]),
        "mu0_mean": float(summaries["mu0_mean"]),
        "mu0_ci": np.asarray(summaries["mu0_ci"]),
        "mu0_ess": float(summaries["mu0_ess"]),
        "r_mean": float(summaries["r_mean"]),
        "r_ci": np.asarray(summaries["r_ci"]),
        "r_ess": float(summaries["r_ess"]),
        "ll_ess": float(summaries["ll_ess"]),
        "a_out_mean": np.asarray(summaries["a_out_mean"]),
        "a_in_mean": np.asarray(summaries["a_in_mean"]),
        "A_mean_sorted": np.asarray(summaries["A_mean_sorted"]),
        "waic_2d_original": float(diag_ppc["waic"]),
        "lppd_2d_original": float(diag_ppc["lppd"]),
        "p_waic_2d_original": float(diag_ppc["p_waic"]),
        "waic_lifted_uniform": waic_unif,
        "lppd_lifted_uniform": lppd_unif,
        "p_waic_lifted_uniform": p_waic_unif,
        "waic_lifted_proportional": waic_prop,
        "lppd_lifted_proportional": lppd_prop,
        "p_waic_lifted_proportional": p_waic_prop,
        "layer_shares": layer_shares,
        "corr_y_mu_2d": float(summaries["corr_y_mu"]),
        "rgsm_acc": float(trace["rgsm_acceptance_rate"]),
        "ch3_5fold_cv": ch3_cv_data,
    }


# ==============================================================================
# 5. OUT-OF-SAMPLE CROSS-VALIDATION (ROLLING FORECAST & PT DYAD HOLDOUT)
# ==============================================================================
def run_temporal_forecast_cv(
    Y_IJT: np.ndarray,
    models_spec: list[tuple[str, str, _core.PartitionIndexingMode, float]],
    horizon: int = 15,
    gamma: float = 0.15,
    initial_r: float = 0.37,
    n_samples: int = 250,
    burn_in: int = 600,
    thin: int = 5,
    seed: int = 707,
) -> dict[str, Any]:
    N, _, T = Y_IJT.shape
    T_train = T - horizon
    Y_train = Y_IJT[:, :, :T_train]
    Y_test = Y_IJT[:, :, T_train:]

    mu_A_train = compute_empirical_mu_A(Y_train, initial_r=initial_r)
    sigma_A_val = 2.5

    off_diag_2d = ~np.eye(N, dtype=bool)
    off_diag_test = off_diag_2d[:, :, None] & np.ones((1, 1, horizon), dtype=bool)
    y_test_obs = Y_test[off_diag_test].astype(np.float64)

    Y_train_4d = np.ascontiguousarray(Y_train[:, :, None, :])
    init_shared = louvain_init_shared(Y_train, resolution=0.85, seed=seed)
    init_parts = louvain_init_3d(Y_train, resolution=0.85, seed=seed)

    cv_results = {}
    for idx, (m_key, m_label, mode, c_T) in enumerate(models_spec):
        t0 = time.perf_counter()
        move_cfg = _core.PartitionMoveConfig()
        move_cfg.m_aux = 3
        move_cfg.n_rgsm_scans = 3
        move_cfg.do_split_merge = True

        sampler = _core.GridDCSBMSampler(
            Y_train_4d,
            mode=mode,
            gamma=gamma,
            c_L=0.0,
            c_T=c_T,
            per_layer_degrees=False,
            sigma_a=1.0,
            mu_A=mu_A_train,
            sigma_A=sigma_A_val,
            a_r=2.0,
            b_r=2.0,
            initial_r=initial_r,
            move_cfg=move_cfg,
            seed=seed + idx * 53,
        )
        if mode == _core.PartitionIndexingMode.Shared:
            sampler.set_partition_assignments(0, init_shared)
        else:
            for t in range(T_train):
                sampler.set_partition_assignments(t, init_parts[t])

        trace = sampler.run(n_samples=n_samples, burn_in=burn_in, thin=thin)

        parts_arr = np.asarray(trace.partitions, dtype=np.int32)
        K_arr = np.asarray(trace.K, dtype=np.int32)
        a_out_arr = np.asarray(trace.a_out, dtype=np.float64)
        a_in_arr = np.asarray(trace.a_in, dtype=np.float64)
        r_arr = np.asarray(trace.r, dtype=np.float64)

        S = parts_arr.shape[0]
        idx_sub = np.linspace(0, S - 1, min(S, 200), dtype=int)
        n_eval = len(idx_sub)
        log_pred_pt = np.zeros((n_eval, y_test_obs.size), dtype=np.float64)
        mu_pred_accum = np.zeros_like(Y_test, dtype=np.float64)

        W = min(5, T_train)
        Y_tail = Y_train[:, :, -W:]

        for i_eval, s in enumerate(idx_sub):
            r_s = float(r_arr[s])
            if mode == _core.PartitionIndexingMode.Shared:
                z_last = parts_arr[s, 0]
                K_last = int(K_arr[s, 0])
            else:
                z_last = parts_arr[s, -1]
                K_last = int(K_arr[s, -1])

            parts_tail = np.repeat(z_last[None, :], W, axis=0)
            K_tail = np.full(W, K_last, dtype=np.int32)
            A_tail = infer_slice_block_matrices(
                Y_tail,
                parts_tail,
                K_tail,
                a_out_arr[s],
                a_in_arr[s],
                r_s,
                mu_A=mu_A_train,
                sigma_A=sigma_A_val,
            )
            A_forecast = np.mean(A_tail, axis=0)

            H_pred_2d = a_out_arr[s][:, None] + a_in_arr[s][None, :] + A_forecast[np.ix_(z_last, z_last)]
            H_pred_3d = np.repeat(H_pred_2d[:, :, None], horizon, axis=2)
            h_vec = H_pred_3d[off_diag_test]

            mu_s = r_s * np.exp(np.clip(h_vec, -25.0, 20.0))
            mu_pred_accum[off_diag_test] += mu_s

            log_pred_pt[i_eval] = (
                gammaln(y_test_obs + r_s)
                - gammaln(r_s)
                - gammaln(y_test_obs + 1.0)
                + y_test_obs * h_vec
                - (y_test_obs + r_s) * np.logaddexp(0.0, h_vec)
            )

        elpd_oos = float(np.sum(logsumexp(log_pred_pt, axis=0) - np.log(n_eval)))
        mu_pred_hat = mu_pred_accum / n_eval
        rmse_log_oos = float(
            np.sqrt(np.mean((np.log1p(y_test_obs) - np.log1p(mu_pred_hat[off_diag_test])) ** 2))
        )
        mae_log_oos = float(
            np.mean(np.abs(np.log1p(y_test_obs) - np.log1p(mu_pred_hat[off_diag_test])))
        )

        cv_results[m_key] = {
            "model_key": m_key,
            "label": m_label,
            "c_T": c_T,
            "T_train": T_train,
            "horizon": horizon,
            "elpd_oos": elpd_oos,
            "rmse_log_oos": rmse_log_oos,
            "mae_log_oos": mae_log_oos,
            "elapsed_sec": time.perf_counter() - t0,
        }
        print(
            f"  [CV-Forecast {cv_results[m_key]['elapsed_sec']:5.1f}s] {m_key:10s} -> "
            f"OOS ELPD={elpd_oos:.1f} | OOS Log-RMSE={rmse_log_oos:.4f} | OOS Log-MAE={mae_log_oos:.4f}",
            flush=True,
        )

    return cv_results


def run_multilayer_dyad_kfold_cv(
    Y_IJL: np.ndarray,
    models_spec: list[tuple[str, str, _core.PartitionIndexingMode, float]],
    n_folds: int = 5,
    gamma: float = 0.15,
    initial_r: float = 1.15,
    n_samples: int = 350,
    burn_in: int = 1200,
    thin: int = 6,
    n_pt_chains: int = 6,
    seed: int = 808,
) -> dict[str, Any]:
    """5-Fold Dyad Holdout Cross-Validation on Y^{I,J,L} using Parallel Tempering."""
    rng = np.random.default_rng(seed)
    N, _, L = Y_IJL.shape
    off_diag = ~np.eye(N, dtype=bool)
    dyad_indices = np.argwhere(off_diag)
    perm = rng.permutation(len(dyad_indices))
    folds = np.array_split(perm, n_folds)
    sigma_A_val = 2.5

    cv_accum = {
        m[0]: {"label": m[1], "c_L": m[3], "fold_elpd": [], "fold_rmse_log": []}
        for m in models_spec
    }

    for fold_id, test_idx in enumerate(folds):
        test_mask_2d = np.zeros((N, N), dtype=bool)
        for idx_pair in test_idx:
            u, v = dyad_indices[idx_pair]
            test_mask_2d[u, v] = True
        test_mask_3d = test_mask_2d[:, :, None] & np.ones((1, 1, L), dtype=bool)
        y_test = Y_IJL[test_mask_3d].astype(np.float64)

        Y_train = Y_IJL.copy()
        Y_train[test_mask_3d] = 0
        mu_A_fold = compute_empirical_mu_A(Y_train, initial_r=initial_r)
        Y_train_4d = np.ascontiguousarray(Y_train[:, :, :, None])

        for idx_m, (m_key, m_label, mode, c_L) in enumerate(models_spec):
            trace, _, _, _ = run_multilayer_parallel_tempering(
                Y_3d=Y_train,
                Y_4d=Y_train_4d,
                mode=mode,
                gamma=gamma,
                c_L=c_L,
                per_layer_degrees=False,
                sigma_a=1.0,
                mu_A=mu_A_fold,
                sigma_A=sigma_A_val,
                a_r=2.0,
                b_r=2.0,
                initial_r=initial_r,
                n_samples=n_samples,
                burn_in=burn_in,
                thin=thin,
                n_chains=n_pt_chains,
                beta_min=0.10,
                swap_every=2,
                seed=seed + fold_id * 100 + idx_m * 17,
            )
            parts_arr = np.asarray(trace.partitions, dtype=np.int32)
            K_arr = np.asarray(trace.K, dtype=np.int32)
            a_out_arr = np.asarray(trace.a_out, dtype=np.float64)
            a_in_arr = np.asarray(trace.a_in, dtype=np.float64)
            r_arr = np.asarray(trace.r, dtype=np.float64)

            S = parts_arr.shape[0]
            if parts_arr.shape[1] == 1:
                parts_full = np.repeat(parts_arr, L, axis=1)
                K_full = np.repeat(K_arr, L, axis=1)
            else:
                parts_full = parts_arr
                K_full = K_arr

            idx_sub = np.linspace(0, S - 1, min(S, 200), dtype=int)
            log_pred = np.zeros((len(idx_sub), y_test.size), dtype=np.float64)
            mu_accum = np.zeros_like(Y_IJL, dtype=np.float64)

            for i_e, s in enumerate(idx_sub):
                r_s = float(r_arr[s])
                A_s = infer_slice_block_matrices(
                    Y_train,
                    parts_full[s],
                    K_full[s],
                    a_out_arr[s],
                    a_in_arr[s],
                    r_s,
                    mu_A=mu_A_fold,
                    sigma_A=sigma_A_val,
                )
                H_s = np.zeros_like(Y_IJL, dtype=np.float64)
                for l in range(L):
                    zl = parts_full[s, l]
                    H_s[:, :, l] = a_out_arr[s][:, None] + a_in_arr[s][None, :] + A_s[l][np.ix_(zl, zl)]
                h_vec = H_s[test_mask_3d]
                mu_s = r_s * np.exp(np.clip(h_vec, -25.0, 20.0))
                mu_accum[test_mask_3d] += mu_s
                log_pred[i_e] = (
                    gammaln(y_test + r_s)
                    - gammaln(r_s)
                    - gammaln(y_test + 1.0)
                    + y_test * h_vec
                    - (y_test + r_s) * np.logaddexp(0.0, h_vec)
                )

            elpd_fold = float(np.sum(logsumexp(log_pred, axis=0) - np.log(len(idx_sub))))
            mu_hat = mu_accum[test_mask_3d] / len(idx_sub)
            rmse_fold = float(np.sqrt(np.mean((np.log1p(y_test) - np.log1p(mu_hat)) ** 2)))
            cv_accum[m_key]["fold_elpd"].append(elpd_fold)
            cv_accum[m_key]["fold_rmse_log"].append(rmse_fold)

        print(f"  [CV-5Fold PT IJL] Completed Fold {fold_id + 1}/{n_folds}", flush=True)

    for m_key, res in cv_accum.items():
        res["mean_elpd"] = float(np.mean(res["fold_elpd"]))
        res["se_elpd"] = float(np.std(res["fold_elpd"], ddof=1) / np.sqrt(n_folds))
        res["mean_rmse_log"] = float(np.mean(res["fold_rmse_log"]))
    return cv_accum


# ==============================================================================
# 6. WORKER FOR FULL-SAMPLE FITS (PT FOR IJL, HIGH-ESS GIBBS FOR IJT)
# ==============================================================================
def _fit_icews_task_worker(task: dict) -> tuple[str, str, dict[str, Any]]:
    t0 = time.perf_counter()
    group = task["group"]
    m_key = task["m_key"]
    m_label = task["m_label"]
    mode = task["mode"]
    c_L = task["c_L"]
    c_T = task["c_T"]
    gamma = task["gamma"]
    per_layer_deg = task["per_layer_degrees"]
    mu_A = task["mu_A"]
    sigma_A = task["sigma_A"]
    initial_r = task["initial_r"]
    Y_3d = task["Y_3d"]
    Y_4d = task["Y_4d"]
    z_ch3_ref = task["z_ch3_ref"]
    n_samples = task["n_samples"]
    burn_in = task["burn_in"]
    thin = task["thin"]
    store_full_psm = task["store_full_psm"]
    use_pt = task.get("use_pt", False)
    seed = task["seed"]

    M = Y_3d.shape[2]
    pt_meta = None

    if use_pt:
        trace, psi_L, psi_T, pt_meta = run_multilayer_parallel_tempering(
            Y_3d=Y_3d,
            Y_4d=Y_4d,
            mode=mode,
            gamma=gamma,
            c_L=c_L,
            per_layer_degrees=per_layer_deg,
            sigma_a=1.0,
            mu_A=mu_A,
            sigma_A=sigma_A,
            a_r=2.0,
            b_r=2.0,
            initial_r=initial_r,
            n_samples=n_samples,
            burn_in=burn_in,
            thin=thin,
            n_chains=task.get("n_pt_chains", 10),
            beta_min=task.get("beta_min", 0.08),
            swap_every=2,
            seed=seed,
        )
    else:
        move_cfg = _core.PartitionMoveConfig()
        move_cfg.m_aux = task.get("m_aux", 3)
        move_cfg.n_rgsm_scans = task.get("n_rgsm_scans", 4)
        move_cfg.do_split_merge = True

        sampler = _core.GridDCSBMSampler(
            Y_4d,
            mode=mode,
            gamma=gamma,
            c_L=c_L,
            c_T=c_T,
            per_layer_degrees=per_layer_deg,
            sigma_a=1.0,
            mu_A=mu_A,
            sigma_A=sigma_A,
            a_r=2.0,
            b_r=2.0,
            initial_r=initial_r,
            move_cfg=move_cfg,
            seed=seed,
        )

        if mode == _core.PartitionIndexingMode.Shared:
            sampler.set_partition_assignments(0, task["init_shared"])
        else:
            for p_idx in range(M):
                sampler.set_partition_assignments(p_idx, task["init_parts"][p_idx])

        trace = sampler.run(n_samples=n_samples, burn_in=burn_in, thin=thin)
        psi_L = float(sampler.psi_L)
        psi_T = float(sampler.psi_T)

    eval_res = evaluate_icews_3d_trace(
        Y_3d,
        trace,
        z_ch3_ref=z_ch3_ref,
        per_layer_degrees=per_layer_deg,
        gamma=gamma,
        c_L=c_L,
        c_T=c_T,
        sigma_a=1.0,
        mu_A=mu_A,
        sigma_A=sigma_A,
        a_r=2.0,
        b_r=2.0,
        max_eval_draws=300,
        store_full_psm=store_full_psm,
        seed=seed + 500,
    )
    eval_res["model_key"] = m_key
    eval_res["label"] = m_label
    eval_res["c_L"] = c_L
    eval_res["c_T"] = c_T
    eval_res["gamma"] = gamma
    eval_res["mu_A"] = mu_A
    eval_res["sigma_A"] = sigma_A
    eval_res["initial_r"] = initial_r
    eval_res["per_layer_degrees"] = per_layer_deg
    eval_res["psi_L"] = psi_L
    eval_res["psi_T"] = psi_T
    eval_res["pt_meta"] = pt_meta
    eval_res["elapsed_sec"] = time.perf_counter() - t0
    return group, m_key, eval_res


def save_checkpoint(out_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = out_path.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, out_path)


# ==============================================================================
# 7. MAIN EXECUTION ORCHESTRATOR (PT ON Y^{I,J,L} + HIGH-ESS ON Y^{I,J,T})
# ==============================================================================
if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent
    OUT_PKL = BASE_DIR / "icews_ch4_3d_results.pkl"

    # Modes:
    # - "PT_IJL_AND_CONVERGENCE_IJT": keeps ch3_baseline & cv_IJT_forecast from existing OUT_PKL,
    #   re-runs multilayer_IJL, ablation_IJL & cv_IJL_5fold with Parallel Tempering (C=10),
    #   and re-runs dynamic_IJT with extended burn-in (2500), higher thinning (14), and 4 RGSM scans.
    # - "FULL_FRESH": runs everything from scratch.
    RERUN_MODE = "PT_IJL_AND_CONVERGENCE_IJT"

    print("=================================================================")
    print("  CHAPTER 4 EMPIRICAL SUITE: PT-MCMC (Y^{I,J,L}) & HIGH-ESS (Y^{I,J,T})")
    print("=================================================================")

    icews = load_icews_3d_projections(BASE_DIR)
    Y_IJL = icews["Y_IJL"]
    Y_IJT = icews["Y_IJT"]
    N, L, T = icews["N"], icews["L"], icews["T"]

    init_r_ijl = 1.15
    init_r_ijt = 0.37
    mu_A_ijl = compute_empirical_mu_A(Y_IJL, initial_r=init_r_ijl)
    mu_A_ijt = compute_empirical_mu_A(Y_IJT, initial_r=init_r_ijt)
    sigma_A_val = 2.5

    print(
        f"Loaded Y_IJL shape={Y_IJL.shape} "
        f"(total events={Y_IJL.sum():,}, init_r={init_r_ijl}, empirical mu_A={mu_A_ijl:.3f})"
    )
    print(
        f"Loaded Y_IJT shape={Y_IJT.shape} "
        f"(total events={Y_IJT.sum():,}, init_r={init_r_ijt}, empirical mu_A={mu_A_ijt:.3f})"
    )

    if RERUN_MODE == "FULL_FRESH" and OUT_PKL.exists():
        backup_pkl = BASE_DIR / f"icews_ch4_3d_results_backup_{time.strftime('%Y%m%d_%H%M%S')}.pkl"
        shutil.move(str(OUT_PKL), str(backup_pkl))
        print(f"[FRESH RUN] Backed up previous results to: {backup_pkl.name}")

    if OUT_PKL.exists():
        print(f"\n[CHECKPOINT] Loading existing checkpoint from: {OUT_PKL}")
        with open(OUT_PKL, "rb") as f:
            results_bundle = pickle.load(f)
        for grp_name in ["ch3_baseline", "multilayer_IJL", "ablation_IJL", "dynamic_IJT", "cv_IJL_5fold", "cv_IJT_forecast"]:
            results_bundle.setdefault(grp_name, {})

        if RERUN_MODE == "PT_IJL_AND_CONVERGENCE_IJT":
            backup_pkl = BASE_DIR / f"icews_ch4_3d_pre_v4_backup_{time.strftime('%Y%m%d_%H%M%S')}.pkl"
            shutil.copy2(str(OUT_PKL), str(backup_pkl))
            print(f"[UPGRADE] Backed up checkpoint to {backup_pkl.name}.")
            print("[UPGRADE] Keeping ch3_baseline & cv_IJT_forecast; refreshing IJL (PT) and dynamic_IJT (High-ESS).")
            results_bundle["multilayer_IJL"] = {}
            results_bundle["ablation_IJL"] = {}
            results_bundle["cv_IJL_5fold"] = {}
            results_bundle["dynamic_IJT"] = {}
            save_checkpoint(OUT_PKL, results_bundle)
    else:
        results_bundle = {
            "metadata": {
                "N": N,
                "L": L,
                "T": T,
                "init_r_ijl": init_r_ijl,
                "init_r_ijt": init_r_ijt,
                "mu_A_ijl": mu_A_ijl,
                "mu_A_ijt": mu_A_ijt,
                "sigma_A": sigma_A_val,
                "actors": icews["actors"],
                "layers": icews["layers"],
                "time_labels": icews["time_labels"],
                "raw_metadata": icews["metadata"],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "ch3_baseline": {},
            "multilayer_IJL": {},
            "ablation_IJL": {},
            "dynamic_IJT": {},
            "cv_IJL_5fold": {},
            "cv_IJT_forecast": {},
        }

    # --------------------------------------------------------------------------
    # STEP 1: Load Saved Chapter 3 Static Baseline
    # --------------------------------------------------------------------------
    if not results_bundle["ch3_baseline"]:
        print("\n[1/5] Loading saved Chapter 3 Static Baseline (M3.1 PT-MCMC) & aligning metrics...")
        res_ch3 = load_and_align_chapter3_baseline(BASE_DIR, Y_IJL, max_eval_draws=400)
        results_bundle["ch3_baseline"] = res_ch3
        save_checkpoint(OUT_PKL, results_bundle)
    else:
        print("\n[1/5] Chapter 3 Static Baseline already present in checkpoint. Skipping.")
        res_ch3 = results_bundle["ch3_baseline"]
    z_ch3_ref = res_ch3["z_vi"]

    # --------------------------------------------------------------------------
    # STEP 2: Multilayer Suite (M4.1 - M4.3) + Ablation Study via PARALLEL TEMPERING
    # --------------------------------------------------------------------------
    Y_IJL_4d = np.ascontiguousarray(Y_IJL[:, :, :, None])

    ijl_specs = [
        ("multilayer_IJL", "M4.1", "Multilayer Shared DC-SBM (PT)", _core.PartitionIndexingMode.Shared, 0.0, 0.0, 0.15, False),
        ("multilayer_IJL", "M4.2", "Multilayer Independent DC-SBM (PT)", _core.PartitionIndexingMode.PerLayer, 0.0, 0.0, 0.15, False),
        ("multilayer_IJL", "M4.3_c0.25", "Multilayer CPP DC-SBM (c_L = 0.25, PT)", _core.PartitionIndexingMode.PerLayer, 0.25, 0.0, 0.15, False),
        ("multilayer_IJL", "M4.3_c0.5", "Multilayer CPP DC-SBM (c_L = 0.50, PT)", _core.PartitionIndexingMode.PerLayer, 0.50, 0.0, 0.15, False),
        ("multilayer_IJL", "M4.3_c1.0", "Multilayer CPP DC-SBM (c_L = 1.00, PT)", _core.PartitionIndexingMode.PerLayer, 1.00, 0.0, 0.15, False),
        ("multilayer_IJL", "M4.3_c2.0", "Multilayer CPP DC-SBM (c_L = 2.00, PT)", _core.PartitionIndexingMode.PerLayer, 2.00, 0.0, 0.15, False),
        ("ablation_IJL", "ABL_LayerDeg_c0.5", "CPP (c_L=0.5) + Layer-Specific Degrees (PT)", _core.PartitionIndexingMode.PerLayer, 0.50, 0.0, 0.15, True),
        ("ablation_IJL", "ABL_LayerDeg_Indep", "Independent + Layer-Specific Degrees (PT)", _core.PartitionIndexingMode.PerLayer, 0.00, 0.0, 0.15, True),
        ("ablation_IJL", "ABL_Gamma0.05_c0.5", "CPP (c_L=0.5) + Gnedin gamma=0.05 (PT)", _core.PartitionIndexingMode.PerLayer, 0.50, 0.0, 0.05, False),
        ("ablation_IJL", "ABL_Gamma0.30_c0.5", "CPP (c_L=0.5) + Gnedin gamma=0.30 (PT)", _core.PartitionIndexingMode.PerLayer, 0.50, 0.0, 0.30, False),
    ]

    ijl_tasks = []
    for idx, (grp, m_key, m_label, mode, c_L, c_T, gam, pld) in enumerate(ijl_specs):
        if m_key in results_bundle[grp]:
            continue
        ijl_tasks.append({
            "group": grp,
            "m_key": m_key,
            "m_label": m_label,
            "mode": mode,
            "c_L": c_L,
            "c_T": c_T,
            "gamma": gam,
            "per_layer_degrees": pld,
            "mu_A": mu_A_ijl,
            "sigma_A": sigma_A_val,
            "initial_r": init_r_ijl,
            "Y_3d": Y_IJL,
            "Y_4d": Y_IJL_4d,
            "z_ch3_ref": z_ch3_ref,
            "n_samples": 500,
            "burn_in": 2500,
            "thin": 8,
            "n_pt_chains": 10,
            "beta_min": 0.08,
            "use_pt": True,
            "store_full_psm": True,
            "seed": 1100 + idx * 71,
        })

    if ijl_tasks:
        print(f"\n[2/5] Running {len(ijl_tasks)} Multilayer/Ablation models on Y^{{I,J,L}} via PARALLEL TEMPERING (C=10, n_samples=500, burn_in=2500, thin=8)...")
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(_fit_icews_task_worker, t) for t in ijl_tasks]
            for fut in as_completed(futures):
                grp, m_key, res = fut.result()
                results_bundle[grp][m_key] = res
                save_checkpoint(OUT_PKL, results_bundle)
                mean_ari_ch3 = float(np.mean(res["ari_vs_ch3"]))
                swap_mean = float(np.mean(res["pt_meta"]["swap_rates"])) if res.get("pt_meta") else 0.0
                print(
                    f"  [DONE-PT {res['elapsed_sec']:5.1f}s] {m_key:18s} -> "
                    f"Mean K={res['K_mean']:.2f} | r={res['r_mean']:.3f} | "
                    f"WAIC={res['waic']:.1f} | ARI_vs_Ch3={mean_ari_ch3:.3f} | "
                    f"SwapAcc={swap_mean:.2f} | "
                    f"ESS(r/LL/LP)={res['ess']['r']:.0f}/{res['ess']['log_lik']:.0f}/{res['ess']['log_posterior']:.0f}",
                    flush=True,
                )
    else:
        print("\n[2/5] All 10 Multilayer & Ablation PT models already completed in checkpoint. Skipping.")

    # --------------------------------------------------------------------------
    # STEP 3: Longitudinal Suite (M4.4 - M4.6) on Y^{I,J,T} (High-ESS Config)
    # --------------------------------------------------------------------------
    Y_IJT_4d = np.ascontiguousarray(Y_IJT[:, :, None, :])
    init_ijt_shared = louvain_init_shared(Y_IJT, resolution=0.75, seed=202)
    init_ijt_parts = louvain_init_3d(Y_IJT, resolution=0.85, seed=202)

    ijt_specs = [
        ("dynamic_IJT", "M4.4", "Dynamic Static-Pi DC-SBM", _core.PartitionIndexingMode.Shared, 0.0, 0.0, 0.15, False),
        ("dynamic_IJT", "M4.5", "Dynamic Independent DC-SBM", _core.PartitionIndexingMode.PerTime, 0.0, 0.0, 0.15, False),
        ("dynamic_IJT", "M4.6_c0.5", "Dynamic Markov-CPP DC-SBM (c_T = 0.5)", _core.PartitionIndexingMode.PerTime, 0.0, 0.5, 0.15, False),
        ("dynamic_IJT", "M4.6_c1.0", "Dynamic Markov-CPP DC-SBM (c_T = 1.0)", _core.PartitionIndexingMode.PerTime, 0.0, 1.0, 0.15, False),
        ("dynamic_IJT", "M4.6_c2.0", "Dynamic Markov-CPP DC-SBM (c_T = 2.0)", _core.PartitionIndexingMode.PerTime, 0.0, 2.0, 0.15, False),
        ("dynamic_IJT", "M4.6_c4.0", "Dynamic Markov-CPP DC-SBM (c_T = 4.0)", _core.PartitionIndexingMode.PerTime, 0.0, 4.0, 0.15, False),
    ]

    ijt_tasks = []
    for idx, (grp, m_key, m_label, mode, c_L, c_T, gam, pld) in enumerate(ijt_specs):
        if m_key in results_bundle[grp]:
            continue
        is_shared = mode == _core.PartitionIndexingMode.Shared
        ijt_tasks.append({
            "group": grp,
            "m_key": m_key,
            "m_label": m_label,
            "mode": mode,
            "c_L": c_L,
            "c_T": c_T,
            "gamma": gam,
            "per_layer_degrees": pld,
            "mu_A": mu_A_ijt,
            "sigma_A": sigma_A_val,
            "initial_r": init_r_ijt,
            "Y_3d": Y_IJT,
            "Y_4d": Y_IJT_4d,
            "z_ch3_ref": z_ch3_ref,
            "init_shared": init_ijt_shared,
            "init_parts": init_ijt_parts,
            "n_samples": 300 if is_shared else 400,
            "burn_in": 1000 if is_shared else 2500,
            "thin": 8 if is_shared else 14,
            "m_aux": 3,
            "n_rgsm_scans": 4,
            "use_pt": False,
            "store_full_psm": False,
            "seed": 2200 + idx * 79,
        })

    if ijt_tasks:
        print(f"\n[3/5] Running {len(ijt_tasks)} Dynamic models on Y^{{I,J,T}} (High-ESS: burn_in=2500, n_samples=400, thin=14, 4 RGSM scans)...")
        for t in ijt_tasks:
            print(f"  -> Starting {t['m_key']}...", flush=True)
            grp, m_key, res = _fit_icews_task_worker(t)
            results_bundle[grp][m_key] = res
            save_checkpoint(OUT_PKL, results_bundle)
            mean_vi_step = float(np.mean(res["vi_consec"])) if res["vi_consec"].size > 0 else 0.0
            mean_ari_ch3 = float(np.mean(res["ari_vs_ch3"]))
            print(
                f"  [DONE {res['elapsed_sec']:5.1f}s] {m_key:12s} -> "
                f"Mean K={res['K_mean']:.2f} | r={res['r_mean']:.3f} | "
                f"WAIC={res['waic']:.1f} | Step-VI={mean_vi_step:.3f} | "
                f"ARI_vs_Ch3={mean_ari_ch3:.3f} | "
                f"ESS(r/LL/LP)={res['ess']['r']:.0f}/{res['ess']['log_lik']:.0f}/{res['ess']['log_posterior']:.0f}",
                flush=True,
            )
    else:
        print("\n[3/5] All Dynamic models already completed in checkpoint. Skipping.")

    # --------------------------------------------------------------------------
    # STEP 4: 5-Fold Dyad Holdout Cross-Validation on Y^{I,J,L} (PT-MCMC)
    # --------------------------------------------------------------------------
    if not results_bundle["cv_IJL_5fold"]:
        print("\n[4/5] Running 5-Fold Dyad Holdout Cross-Validation on Y^{I,J,L} (PT-MCMC)...")
        cv_ijl_models = [
            ("M4.1", "Multilayer Shared DC-SBM (PT)", _core.PartitionIndexingMode.Shared, 0.0),
            ("M4.2", "Multilayer Independent DC-SBM (PT)", _core.PartitionIndexingMode.PerLayer, 0.0),
            ("M4.3_c0.5", "Multilayer CPP (c_L = 0.5, PT)", _core.PartitionIndexingMode.PerLayer, 0.5),
            ("M4.3_c1.0", "Multilayer CPP (c_L = 1.0, PT)", _core.PartitionIndexingMode.PerLayer, 1.0),
        ]
        results_bundle["cv_IJL_5fold"] = run_multilayer_dyad_kfold_cv(
            Y_IJL,
            models_spec=cv_ijl_models,
            n_folds=5,
            gamma=0.15,
            initial_r=init_r_ijl,
            n_samples=350,
            burn_in=1200,
            thin=6,
            n_pt_chains=6,
            seed=808,
        )
        save_checkpoint(OUT_PKL, results_bundle)
    else:
        print("\n[4/5] 5-Fold Dyad CV already completed in checkpoint. Skipping.")

    # --------------------------------------------------------------------------
    # STEP 5: Out-of-Sample Temporal Forecast Validation (H=15) on Y^{I,J,T}
    # --------------------------------------------------------------------------
    if not results_bundle["cv_IJT_forecast"]:
        print("\n[5/5] Running Out-of-Sample Temporal Forecast Validation (Last H=15 periods)...")
        cv_ijt_models = [
            ("M4.4", "Dynamic Static-Pi DC-SBM", _core.PartitionIndexingMode.Shared, 0.0),
            ("M4.5", "Dynamic Independent DC-SBM", _core.PartitionIndexingMode.PerTime, 0.0),
            ("M4.6_c1.0", "Dynamic Markov-CPP (c_T = 1.0)", _core.PartitionIndexingMode.PerTime, 1.0),
            ("M4.6_c2.0", "Dynamic Markov-CPP (c_T = 2.0)", _core.PartitionIndexingMode.PerTime, 2.0),
        ]
        results_bundle["cv_IJT_forecast"] = run_temporal_forecast_cv(
            Y_IJT,
            models_spec=cv_ijt_models,
            horizon=15,
            gamma=0.15,
            initial_r=init_r_ijt,
            n_samples=250,
            burn_in=600,
            thin=5,
            seed=707,
        )
        save_checkpoint(OUT_PKL, results_bundle)
    else:
        print("\n[5/5] Temporal Forecast CV already completed in checkpoint. Skipping.")

    print("\n=================================================================")
    print(f"  [SUCCESS] All ICEWS Ch.4 results saved to: {OUT_PKL}")
    print("=================================================================")