import json
import pickle
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from sklearn.model_selection import KFold
from countdynamicblocknetworks import _core


# ==============================================================================
# 1. HELD-OUT DYADIC EVALUATION & WAIC HELPERS
# ==============================================================================
def evaluate_heldout_dyads(
    Y_true: np.ndarray,
    test_mask: np.ndarray,
    partitions: np.ndarray,
    mu0_arr: np.ndarray,
    a_out_arr: np.ndarray,
    a_in_arr: np.ndarray,
    A_list: list[np.ndarray],
    r_arr: np.ndarray,
) -> dict:
    """Evaluate out-of-sample ELPD and log-count prediction errors on `test_mask`."""
    S = len(r_arr)
    y_test = Y_true[test_mask].astype(np.float64)
    n_test = len(y_test)

    log_pred_mat = np.zeros((S, n_test), dtype=np.float64)
    mu_test_accum = np.zeros(n_test, dtype=np.float64)

    for s in range(S):
        z_s = partitions[s]
        mu0_s = float(mu0_arr[s])
        a_out_s = a_out_arr[s]
        a_in_s = a_in_arr[s]
        A_s = A_list[s]
        r_s = float(r_arr[s])

        H_s = mu0_s + a_out_s[:, None] + a_in_s[None, :] + A_s[np.ix_(z_s, z_s)]
        h_test = H_s[test_mask]
        mu_test_accum += r_s * np.exp(h_test)

        log_pred_mat[s] = (
            gammaln(y_test + r_s)
            - gammaln(r_s)
            - gammaln(y_test + 1.0)
            + y_test * h_test
            - (y_test + r_s) * np.logaddexp(0.0, h_test)
        )

    elpd_pointwise = logsumexp(log_pred_mat, axis=0) - np.log(S)
    mu_hat_test = mu_test_accum / S

    rmse_log = float(np.sqrt(np.mean((np.log1p(y_test) - np.log1p(mu_hat_test)) ** 2)))
    mae_log = float(np.mean(np.abs(np.log1p(y_test) - np.log1p(mu_hat_test))))
    corr_log = (
        float(np.corrcoef(np.log1p(y_test), np.log1p(mu_hat_test))[0, 1])
        if np.std(mu_hat_test) > 1e-12
        else 0.0
    )

    return {
        "elpd_total": float(np.sum(elpd_pointwise)),
        "elpd_mean": float(np.mean(elpd_pointwise)),
        "rmse_log": rmse_log,
        "mae_log": mae_log,
        "corr_log": corr_log,
    }


def evaluate_null_nb_fold(
    Y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> dict:
    """Analytical / MLE Negative Binomial baseline (M3.0a: mu0 + r only) per fold."""
    y_train = Y[train_mask].astype(np.float64)
    y_test = Y[test_mask].astype(np.float64)
    mean_y = float(np.mean(y_train))

    def neg_ll(params):
        r = np.exp(params[0])
        mu0 = np.log(mean_y / r)
        ll = np.sum(
            gammaln(y_train + r)
            - gammaln(r)
            - gammaln(y_train + 1.0)
            + y_train * mu0
            - (y_train + r) * np.logaddexp(0.0, mu0)
        )
        return -ll

    res = minimize(neg_ll, x0=[0.0], method="BFGS")
    r_hat = float(np.exp(res.x[0]))
    mu0_hat = float(np.log(mean_y / r_hat))

    ll_test = (
        gammaln(y_test + r_hat)
        - gammaln(r_hat)
        - gammaln(y_test + 1.0)
        + y_test * mu0_hat
        - (y_test + r_hat) * np.logaddexp(0.0, mu0_hat)
    )
    mu_hat_test = np.full_like(y_test, mean_y)

    return {
        "elpd_total": float(np.sum(ll_test)),
        "elpd_mean": float(np.mean(ll_test)),
        "rmse_log": float(np.sqrt(np.mean((np.log1p(y_test) - np.log1p(mu_hat_test)) ** 2))),
        "mae_log": float(np.mean(np.abs(np.log1p(y_test) - np.log1p(mu_hat_test)))),
        "corr_log": 0.0,
        "K_mean": 1.0,
        "r_mean": r_hat,
    }


# ==============================================================================
# 2. K-FOLD CROSS-VALIDATION RUNNER FOR ABLATION VARIANTS
# ==============================================================================
def run_kfold_cv_ablation(
    Y: np.ndarray,
    model_key: str,
    spec: dict,
    n_splits: int = 5,
    n_da_rounds: int = 5,
    seed: int = 42,
) -> dict:
    """
    5-fold dyadic cross-validation using Data Augmentation on held-out entries
    for nested ablation specifications (M3.0a, M3.0b, M3.0c, M3.1).
    """
    N = Y.shape[0]
    off_diag_indices = np.argwhere(~np.eye(N, dtype=bool))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)

    fold_results = []
    print("\n" + "=" * 86)
    print(f"RUNNING {n_splits}-FOLD DYADIC CV — {spec['label']} ({model_key})")
    print("=" * 86)

    for fold_idx, (_, test_idx) in enumerate(kf.split(off_diag_indices), 1):
        test_pairs = off_diag_indices[test_idx]
        test_mask = np.zeros((N, N), dtype=bool)
        test_mask[test_pairs[:, 0], test_pairs[:, 1]] = True
        train_mask = (~np.eye(N, dtype=bool)) & (~test_mask)

        if model_key == "M3.0a":
            metrics = evaluate_null_nb_fold(Y, train_mask, test_mask)
            metrics["fold"] = fold_idx
            fold_results.append(metrics)
            print(
                f"Fold {fold_idx}/{n_splits} | ELPD/dyad = {metrics['elpd_mean']:.4f} | "
                f"RMSE_log = {metrics['rmse_log']:.4f} | MAE_log = {metrics['mae_log']:.4f}"
            )
            continue

        # Initialize Y_work with degree-corrected neutral expectation on held-out dyads
        Y_work = Y.copy()
        row_mean = np.sum(Y * train_mask, axis=1) / np.maximum(np.sum(train_mask, axis=1), 1)
        col_mean = np.sum(Y * train_mask, axis=0) / np.maximum(np.sum(train_mask, axis=0), 1)
        global_mean = np.sum(Y * train_mask) / np.sum(train_mask)
        init_pred = np.outer(row_mean, col_mean) / max(global_mean, 1e-6)
        Y_work[test_mask] = np.round(init_pred[test_mask]).astype(np.int64)
        np.fill_diagonal(Y_work, 0)

        move_cfg = _core.PartitionMoveConfig()
        move_cfg.m_aux = spec["m_aux"]
        move_cfg.n_rgsm_scans = spec["n_rgsm_scans"]
        move_cfg.do_split_merge = spec["do_split_merge"]

        n_chains = spec["n_chains"]
        init_parts = []
        if spec["single_cluster"]:
            init_parts = [np.zeros(N, dtype=np.int32).tolist() for _ in range(n_chains)]
        else:
            W_log = np.log1p(Y_work)
            G = nx.from_numpy_array(W_log, create_using=nx.DiGraph)
            resolutions = np.linspace(0.60, 1.40, n_chains)
            for c, res in enumerate(resolutions):
                comms = nx.community.louvain_communities(
                    G, weight="weight", resolution=float(res), seed=seed + fold_idx * 100 + c
                )
                z_c = np.zeros(N, dtype=np.int32)
                for k, comm in enumerate(comms):
                    for node in comm:
                        z_c[node] = k
                init_parts.append(z_c.tolist())

        samples_per_round = max(250, spec["n_samples"] // n_da_rounds)
        all_parts, all_mu0, all_aout, all_ain, all_A, all_r = [], [], [], [], [], []

        for da_round in range(n_da_rounds):
            sampler = _core.StaticParallelTemperingSampler(
                Y_work,
                n_chains=n_chains,
                beta_min=spec["beta_min"],
                gamma=spec["gamma"],
                sigma_a=spec["sigma_a"],
                m0=6.4,
                sigma_mu0=2.0,
                sigma_A=spec["sigma_A"],
                a_r=2.0,
                b_r=2.0,
                initial_r=spec["initial_r"],
                move_cfg=move_cfg,
                seed=seed + fold_idx * 1000 + da_round,
            )
            for c in range(n_chains):
                sampler.set_chain_initial_partition(c, init_parts[c])

            cur_burn = spec["burn_in"] if da_round == 0 else max(400, spec["burn_in"] // 4)
            res = sampler.run(
                n_samples=samples_per_round,
                burn_in=cur_burn,
                thin=spec["thin"],
                swap_every=2,
            )
            tr = res.cold_trace

            # Impute held-out dyads from current posterior predictive draw
            last_z = np.asarray(tr.partitions[-1], dtype=np.int32)
            last_mu0 = float(tr.mu0[-1])
            last_aout = np.asarray(tr.a_out[-1], dtype=np.float64)
            last_ain = np.asarray(tr.a_in[-1], dtype=np.float64)
            last_A = np.asarray(tr.A[-1], dtype=np.float64)
            last_r = float(tr.r[-1])

            H_last = (
                last_mu0
                + last_aout[:, None]
                + last_ain[None, :]
                + last_A[np.ix_(last_z, last_z)]
            )
            h_clip = np.clip(H_last[test_mask], -20.0, 15.0)
            mu_imp = last_r * np.exp(h_clip)
            lam_imp = rng.gamma(shape=last_r, scale=mu_imp / last_r)
            Y_work[test_mask] = rng.poisson(lam_imp)

            if da_round >= 1 or n_da_rounds == 1:
                all_parts.append(np.asarray(tr.partitions, dtype=np.int32))
                all_mu0.append(np.asarray(tr.mu0, dtype=np.float64))
                all_aout.append(np.asarray(tr.a_out, dtype=np.float64))
                all_ain.append(np.asarray(tr.a_in, dtype=np.float64))
                all_A.extend([np.asarray(m, dtype=np.float64) for m in tr.A])
                all_r.append(np.asarray(tr.r, dtype=np.float64))

        partitions_fold = np.concatenate(all_parts, axis=0)
        mu0_fold = np.concatenate(all_mu0, axis=0)
        aout_fold = np.concatenate(all_aout, axis=0)
        ain_fold = np.concatenate(all_ain, axis=0)
        r_fold = np.concatenate(all_r, axis=0)

        metrics = evaluate_heldout_dyads(
            Y_true=Y,
            test_mask=test_mask,
            partitions=partitions_fold,
            mu0_arr=mu0_fold,
            a_out_arr=aout_fold,
            a_in_arr=ain_fold,
            A_list=all_A,
            r_arr=r_fold,
        )
        metrics["fold"] = fold_idx
        metrics["K_mean"] = float(np.mean([len(np.unique(p)) for p in partitions_fold]))
        metrics["r_mean"] = float(np.mean(r_fold))
        fold_results.append(metrics)

        print(
            f"Fold {fold_idx}/{n_splits} | ELPD/dyad = {metrics['elpd_mean']:.4f} | "
            f"RMSE_log = {metrics['rmse_log']:.4f} | MAE_log = {metrics['mae_log']:.4f} | "
            f"r_log = {metrics['corr_log']:.4f} | K_mean = {metrics['K_mean']:.2f}"
        )

    elpd_means = [f["elpd_mean"] for f in fold_results]
    rmse_logs = [f["rmse_log"] for f in fold_results]
    mae_logs = [f["mae_log"] for f in fold_results]
    corr_logs = [f["corr_log"] for f in fold_results]

    summary = {
        "model_key": model_key,
        "label": spec["label"],
        "latex_label": spec["latex_label"],
        "n_splits": n_splits,
        "folds": fold_results,
        "elpd_total_sum": float(np.sum([f["elpd_total"] for f in fold_results])),
        "elpd_mean_avg": float(np.mean(elpd_means)),
        "elpd_mean_sd": float(np.std(elpd_means, ddof=1)),
        "rmse_log_avg": float(np.mean(rmse_logs)),
        "rmse_log_sd": float(np.std(rmse_logs, ddof=1)),
        "mae_log_avg": float(np.mean(mae_logs)),
        "mae_log_sd": float(np.std(mae_logs, ddof=1)),
        "corr_log_avg": float(np.mean(corr_logs)),
        "corr_log_sd": float(np.std(corr_logs, ddof=1)),
        "K_mean_avg": float(np.mean([f["K_mean"] for f in fold_results])),
        "r_mean_avg": float(np.mean([f["r_mean"] for f in fold_results])),
    }

    print("-" * 86)
    print(
        f"SUMMARY [{model_key}]: Total ELPD = {summary['elpd_total_sum']:.2f} | "
        f"ELPD/dyad = {summary['elpd_mean_avg']:.4f} ± {summary['elpd_mean_sd']:.4f} | "
        f"RMSE_log = {summary['rmse_log_avg']:.4f} ± {summary['rmse_log_sd']:.4f}"
    )
    print("=" * 86)
    return summary


# ==============================================================================
# 3. LOAD ICEWS Y^{I,J} & EXECUTE 5-FOLD ABLATION SUITE
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
with open(BASE_DIR / "ICEWS_top50_projections_metadata.json", "r", encoding="utf-8") as f:
    proj_meta = json.load(f)
N = len(proj_meta["countries"])

npz_ij = np.load(BASE_DIR / "ICEWS_top50_proj_IJ.npz", allow_pickle=True)
Y = npz_ij["A"].item().toarray().astype(np.int64)
np.fill_diagonal(Y, 0)

ABLATION_SPECS = {
    "M3.0a": {
        "label": "Null NB (mu0, r only)",
        "latex_label": r"M3.0a: Null NB ($\mu_0, r$ only)",
    },
    "M3.0b": {
        "label": "Degree-only NB (K = 1)",
        "latex_label": r"M3.0b: Degree-only NB ($K = 1$)",
        "n_chains": 8,
        "beta_min": 0.10,
        "gamma": 1.0 - 1e-12,
        "sigma_a": 1.0,
        "sigma_A": 1e-6,
        "initial_r": 1.39,
        "m_aux": 1,
        "n_rgsm_scans": 1,
        "do_split_merge": False,
        "single_cluster": True,
        "n_samples": 1500,
        "burn_in": 2000,
        "thin": 5,
    },
    "M3.0c": {
        "label": "Standard NB-SBM (a_out = a_in = 0)",
        "latex_label": r"M3.0c: Standard NB-SBM ($a^{\mathrm{out}}=a^{\mathrm{in}}=0$)",
        "n_chains": 16,
        "beta_min": 0.05,
        "gamma": 0.5,
        "sigma_a": 1e-6,
        "sigma_A": 1.0,
        "initial_r": 1.33,
        "m_aux": 3,
        "n_rgsm_scans": 10,
        "do_split_merge": True,
        "single_cluster": False,
        "n_samples": 1500,
        "burn_in": 2500,
        "thin": 5,
    },
    "M3.1": {
        "label": "Static NB-DC-SBM (Full)",
        "latex_label": r"M3.1: Static NB-DC-SBM (Full)",
        "n_chains": 16,
        "beta_min": 0.05,
        "gamma": 0.5,
        "sigma_a": 1.0,
        "sigma_A": 1.0,
        "initial_r": 1.33,
        "m_aux": 3,
        "n_rgsm_scans": 10,
        "do_split_merge": True,
        "single_cluster": False,
        "n_samples": 2000,
        "burn_in": 3000,
        "thin": 5,
    },
}

cv_ablation_results = {}
for m_key, m_spec in ABLATION_SPECS.items():
    cv_ablation_results[m_key] = run_kfold_cv_ablation(
        Y=Y,
        model_key=m_key,
        spec=m_spec,
        n_splits=5,
        n_da_rounds=5,
        seed=42,
    )

CV_PKL_PATH = BASE_DIR / "icews_yij_ablation_5fold_cv.pkl"
with open(CV_PKL_PATH, "wb") as f_out:
    pickle.dump(cv_ablation_results, f_out, protocol=pickle.HIGHEST_PROTOCOL)
print(f"\n[OK] Saved 5-fold ablation CV results to: {CV_PKL_PATH}")


# ==============================================================================
# 4. PRINT COMPARATIVE TABLE & READY-TO-PASTE LATEX TABLE
# ==============================================================================
model_order = ["M3.0a", "M3.0b", "M3.0c", "M3.1"]
elpd_best = cv_ablation_results["M3.1"]["elpd_total_sum"]

print("\n" + "=" * 108)
print("5-FOLD OUT-OF-SAMPLE ABLATION STUDY — ICEWS Y^{I,J} (N = 50, 2,450 DIRECTED DYADS)")
print("=" * 108)
print(
    f"{'Model Specification':<38s} | {'Mean K':>6s} | {'r':>6s} | {'Total ELPD':>10s} | "
    f"{'Delta ELPD':>10s} | {'ELPD/Dyad':>15s} | {'RMSE_log':>13s} | {'r_log':>6s}"
)
print("-" * 108)
for m_key in model_order:
    res = cv_ablation_results[m_key]
    d_elpd = res["elpd_total_sum"] - elpd_best
    print(
        f"{res['label']:<38s} | {res['K_mean_avg']:6.2f} | {res['r_mean_avg']:6.3f} | "
        f"{res['elpd_total_sum']:10.2f} | {d_elpd:+10.2f} | "
        f"{res['elpd_mean_avg']:7.4f}±{res['elpd_mean_sd']:.4f} | "
        f"{res['rmse_log_avg']:6.4f}±{res['rmse_log_sd']:.4f} | {res['corr_log_avg']:6.3f}"
    )
print("=" * 108)

print("\n% --- READY-TO-PASTE LATEX 5-FOLD CV ABLATION TABLE (CHAPTER 3) ---")
print(r"\begin{table}[htbp]")
print(r"\centering")
print(r"\caption{Five-fold out-of-sample dyadic cross-validation comparison across nested ablation variants on the aggregated ICEWS network $\mathcal{Y}^{\{I,J\}}$ ($N = 50$, $2{,}450$ directed dyads). Higher $\mathrm{ELPD}$ indicates superior predictive accuracy; $\Delta\mathrm{ELPD} = \mathrm{ELPD} - \mathrm{ELPD}_{\mathbf{M3.1}}$.}")
print(r"\label{tab:icews_ij_ablation_cv}")
print(r"\footnotesize")
print(r"\begin{tabular}{@{}lccccccc@{}}")
print(r"\toprule")
print(r"\textbf{Model Specification} & \textbf{Mean $K$} & $\hat{r}$ & \textbf{Total ELPD} & $\Delta\textbf{ELPD}$ & \textbf{ELPD / Dyad} & $\mathbf{RMSE}_{\log}$ & $r_{\log}$ \\")
print(r"\midrule")
for m_key in model_order:
    res = cv_ablation_results[m_key]
    d_elpd = res["elpd_total_sum"] - elpd_best
    d_str = "$0.00$" if m_key == "M3.1" else f"${d_elpd:+,.2f}$"
    row_name = f"\\textbf{{{res['latex_label']}}}" if m_key == "M3.1" else res["latex_label"]
    print(
        f"{row_name} & ${res['K_mean_avg']:.2f}$ & ${res['r_mean_avg']:.3f}$ & "
        f"${res['elpd_total_sum']:,.2f}$ & {d_str} & "
        f"${res['elpd_mean_avg']:.4f} \\pm {res['elpd_mean_sd']:.4f}$ & "
        f"${res['rmse_log_avg']:.4f} \\pm {res['rmse_log_sd']:.4f}$ & "
        f"${res['corr_log_avg']:.3f}$ \\\\"
    )
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")