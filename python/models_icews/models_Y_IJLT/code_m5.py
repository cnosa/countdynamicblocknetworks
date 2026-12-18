import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

import countdynamicblocknetworks._core as cdbn  # Ajusta si tu import es distinto


def make_centered_block_matrix(K, diag_val=1.35, off_val=-0.85):
    """Construye una matriz de bloques KxK con restricción suma cero."""
    A = np.full((K, K), off_val, dtype=np.float64)
    np.fill_diagonal(A, diag_val)
    A -= A.mean()
    return A


def build_mltr_covariates(Y, t_start=1, n_lags=1, n_cov=1):
    """
    Construye el tensor de covariables X con forma (N, N, L, P, Q, T_eff)
    en orden row-major (C) compatible con MLTREffect::X(i, j, l, p, q, t_off):
      - p = 0..n_lags-1: rezago temporal log1p(Y_{t - (p+1)})
      - q = 0..n_cov-1:  canales/covariables del modo 5 (ej. q=0: log1p(Y), q=1: indicador > 0)
    """
    N, _, L, T = Y.shape
    T_eff = T - t_start
    if t_start < n_lags:
        raise ValueError(f"Se requiere t_start ({t_start}) >= n_lags ({n_lags})")

    X = np.zeros((N, N, L, n_lags, n_cov, T_eff), dtype=np.float64)
    for t_off in range(T_eff):
        t = t_start + t_off
        for p in range(n_lags):
            Y_lag = Y[:, :, :, t - (p + 1)]
            # Canal 0: conteo transformado log(1 + Y)
            X[:, :, :, p, 0, t_off] = np.log1p(Y_lag)
            # Canal 1 (si n_cov >= 2): indicador binario de arista activa
            if n_cov >= 2:
                X[:, :, :, p, 1, t_off] = (Y_lag > 0).astype(np.float64)
            # Canales extra si n_cov > 2 (placeholder o tus propias covariables)
            for q in range(2, n_cov):
                X[:, :, :, p, q, t_off] = np.log1p(Y_lag)
    return X


def simulate_time_varying_tensor(N=15, L=2, T=8, r_true=2.5, rho_ar=(0.18, 0.08), seed=123):
    """
    Escenario A: Comunidades que varían en el tiempo (PerTime verdadero).
    Soporta múltiples rezagos vía tupla/lista rho_ar.
    """
    rng = np.random.default_rng(seed)

    z_by_time = []
    for t in range(T):
        if t <= 2:
            z = np.array([0] * 8 + [1] * 7, dtype=np.int32)
        elif t <= 4:
            z = np.array([0] * 5 + [1] * 5 + [2] * 5, dtype=np.int32)
        else:
            z = np.array([0] * 3 + [1] * 9 + [2] * 3, dtype=np.int32)
        z_by_time.append(z)

    a_out = rng.normal(0.0, 0.30, size=N)
    a_out -= a_out.mean()
    a_in = rng.normal(0.0, 0.30, size=N)
    a_in -= a_in.mean()

    mu0_true = -0.25
    alpha_true = np.array([0.2, -0.2])
    delta_true = np.linspace(-0.2, 0.2, T)
    delta_true -= delta_true.mean()

    Y = np.zeros((N, N, L, T), dtype=np.int64)
    for t in range(T):
        zt = z_by_time[t]
        Kt = int(zt.max()) + 1
        At = make_centered_block_matrix(Kt, diag_val=1.35, off_val=-0.85)
        for l in range(L):
            for i in range(N):
                for j in range(N):
                    if i == j:
                        continue
                    eta = (
                        mu0_true
                        + alpha_true[l]
                        + delta_true[t]
                        + a_out[i]
                        + a_in[j]
                        + At[zt[i], zt[j]]
                    )
                    for lag, rho in enumerate(rho_ar, start=1):
                        if t >= lag:
                            eta += rho * np.log1p(Y[i, j, l, t - lag])
                    p = 1.0 / (1.0 + np.exp(-eta))
                    Y[i, j, l, t] = rng.negative_binomial(r_true, 1.0 - p)

    return Y, z_by_time, r_true, mu0_true


def simulate_layer_varying_tensor(N=15, L=2, T=8, r_true=2.5, rho_ar=(0.18, 0.08), seed=456):
    """
    Escenario B: Comunidades que varían entre capas (PerLayer verdadero).
    """
    rng = np.random.default_rng(seed)

    z_by_layer = [
        np.array([0] * 8 + [1] * 7, dtype=np.int32),
        np.array([0] * 5 + [1] * 5 + [2] * 5, dtype=np.int32),
    ]

    a_out = rng.normal(0.0, 0.30, size=N)
    a_out -= a_out.mean()
    a_in = rng.normal(0.0, 0.30, size=N)
    a_in -= a_in.mean()

    mu0_true = -0.25
    alpha_true = np.array([0.15, -0.15])
    delta_true = np.linspace(-0.15, 0.15, T)
    delta_true -= delta_true.mean()

    Y = np.zeros((N, N, L, T), dtype=np.int64)
    for t in range(T):
        for l in range(L):
            zl = z_by_layer[l]
            Kl = int(zl.max()) + 1
            Al = make_centered_block_matrix(Kl, diag_val=1.35, off_val=-0.85)
            for i in range(N):
                for j in range(N):
                    if i == j:
                        continue
                    eta = (
                        mu0_true
                        + alpha_true[l]
                        + delta_true[t]
                        + a_out[i]
                        + a_in[j]
                        + Al[zl[i], zl[j]]
                    )
                    for lag, rho in enumerate(rho_ar, start=1):
                        if t >= lag:
                            eta += rho * np.log1p(Y[i, j, l, t - lag])
                    p = 1.0 / (1.0 + np.exp(-eta))
                    Y[i, j, l, t] = rng.negative_binomial(r_true, 1.0 - p)

    return Y, z_by_layer, r_true, mu0_true


def make_holdout_mask(N, L, T, t_test=None):
    mask = np.zeros((N, N, L, T), dtype=np.uint8)
    for i in range(N):
        for j in range(N):
            if i != j:
                mask[i, j, :, t_test] = 1
    return mask


def get_model_specs(base_seed=100):
    return [
        {
            "short": "M5.1",
            "name": "M5.1. NB-DC-MLTR",
            "use_blocks": False,
            "partition_mode": None,
            "use_mltr": True,
            "c_L": 0.0,
            "c_T": 0.0,
            "seed": base_seed + 1,
        },
        {
            "short": "M5.2",
            "name": "M5.2. Multilayer CPP DC-SBM",
            "use_blocks": True,
            "partition_mode": cdbn.PartitionIndexingMode.PerLayer,
            "use_mltr": False,
            "c_L": 0.5,
            "c_T": 0.0,
            "seed": base_seed + 2,
        },
        {
            "short": "M5.3",
            "name": "M5.3. Dynamic Markov-CPP DC-SBM",
            "use_blocks": True,
            "partition_mode": cdbn.PartitionIndexingMode.PerTime,
            "use_mltr": False,
            "c_L": 0.0,
            "c_T": 0.5,
            "seed": base_seed + 3,
        },
        {
            "short": "M5.4",
            "name": "M5.4. Multilayer NB-DC-SBM-MLTR",
            "use_blocks": True,
            "partition_mode": cdbn.PartitionIndexingMode.PerLayer,
            "use_mltr": True,
            "c_L": 0.5,
            "c_T": 0.0,
            "seed": base_seed + 4,
        },
        {
            "short": "M5.5",
            "name": "M5.5. Dynamic NB-DC-SBM-MLTR",
            "use_blocks": True,
            "partition_mode": cdbn.PartitionIndexingMode.PerTime,
            "use_mltr": True,
            "c_L": 0.0,
            "c_T": 0.5,
            "seed": base_seed + 5,
        },
    ]


def compute_mean_ari(trace, spec, truth_list, truth_type, t_start=1):
    if not spec["use_blocks"]:
        return np.nan

    S = trace.partitions.shape[0]
    if spec["partition_mode"] == cdbn.PartitionIndexingMode.PerTime:
        if truth_type == "time":
            aris = [
                adjusted_rand_score(truth_list[t], trace.partitions[s, t, :])
                for s in range(S)
                for t in range(t_start, len(truth_list))
            ]
        else:
            aris = [
                adjusted_rand_score(truth_list[0], trace.partitions[s, t, :])
                for s in range(S)
                for t in range(t_start, trace.partitions.shape[1])
            ]
    else:  # PerLayer
        if truth_type == "layer":
            aris = [
                adjusted_rand_score(truth_list[l], trace.partitions[s, l, :])
                for s in range(S)
                for l in range(len(truth_list))
            ]
        else:
            aris = [
                adjusted_rand_score(truth_list[-1], trace.partitions[s, l, :])
                for s in range(S)
                for l in range(trace.partitions.shape[1])
            ]
    return float(np.mean(aris))


def run_scenario(
    title,
    Y,
    truth_list,
    truth_type,
    n_lags=2,
    n_cov=1,
    sigma_B1=0.015,
    sigma_B2=0.015,
    sigma_B3=0.15,
    n_samples=300,
    burn_in=400,
    thin=2,
    base_seed=100,
):
    N, _, L, T = Y.shape
    t_start = max(1, n_lags)
    mask = make_holdout_mask(N, L, T, t_test=T - 1)
    specs = get_model_specs(base_seed=base_seed)

    # Tensor 6D: (N, N, L, P, Q, T_eff)
    custom_X = build_mltr_covariates(Y, t_start=t_start, n_lags=n_lags, n_cov=n_cov)

    print(f"\n{'#' * 92}")
    print(f"### {title}")
    print(
        f"### Y shape={Y.shape}, n_lags={n_lags}, n_cov={n_cov}, t_start={t_start}, "
        f"sigma_B1={sigma_B1}, sigma_B2={sigma_B2}, sigma_B3={sigma_B3}, "
        f"n_samples={n_samples}, burn_in={burn_in}"
    )
    print(
        f"### total_events={Y.sum()}, max={Y.max()}, zeros={(Y == 0).mean():.2%}"
    )
    print(f"{'#' * 92}")

    results = []
    for spec in specs:
        cfg = cdbn.TensorRegressionConfig()
        cfg.use_intercept = True
        cfg.use_degrees = True
        cfg.use_blocks = spec["use_blocks"]
        cfg.use_mltr = spec["use_mltr"]
        cfg.use_block_mltr = False
        cfg.use_array_normal = False
        cfg.t_start = t_start
        cfg.gamma = 0.35

        # Hiperparámetros 5-modo con regularización en B1, B2 y B3
        cfg.sigma_B1 = sigma_B1
        cfg.sigma_B2 = sigma_B2
        cfg.sigma_B3 = sigma_B3
        cfg.n_lags = n_lags
        cfg.n_cov = n_cov
        cfg.sigma_b4 = 0.5
        cfg.sigma_B5 = 0.5

        if spec["partition_mode"] is not None:
            cfg.partition_mode = spec["partition_mode"]
        cfg.c_L = spec["c_L"]
        cfg.c_T = spec["c_T"]

        cfg.move_cfg.m_aux = 3
        cfg.move_cfg.n_rgsm_scans = 5
        cfg.move_cfg.n_cont_substeps = 3
        cfg.move_cfg.do_split_merge = spec["use_blocks"]
        cfg.move_cfg.fix_partitions = not spec["use_blocks"]

        if spec["use_mltr"]:
            sampler = cdbn.TensorRegressionSampler(
                Y, config=cfg, seed=spec["seed"], custom_X=custom_X
            )
        else:
            sampler = cdbn.TensorRegressionSampler(Y, config=cfg, seed=spec["seed"])

        if spec["use_blocks"]:
            rng = np.random.default_rng(spec["seed"] + 500)
            P = sampler.num_partitions
            init_parts = [rng.integers(0, 3, size=N, dtype=np.int32).tolist() for _ in range(P)]
            sampler.set_initial_partitions(init_parts)

        t0 = time.perf_counter()
        trace = sampler.run(n_samples=n_samples, burn_in=burn_in, thin=thin, test_mask=mask)
        elapsed = time.perf_counter() - t0

        ari = compute_mean_ari(trace, spec, truth_list, truth_type, t_start=cfg.t_start)
        ev = trace.eval

        if not spec["use_blocks"]:
            k_mean = np.array([1.0])
        elif spec["partition_mode"] == cdbn.PartitionIndexingMode.PerTime:
            k_mean = np.round(trace.K[:, cfg.t_start:].mean(axis=0), 2)
        else:
            k_mean = np.round(trace.K.mean(axis=0), 2)

        extra = ""
        if spec["use_mltr"] and trace.b4.size > 0 and trace.B5.size > 0:
            b4_mean = np.round(trace.b4.mean(axis=0), 3)
            B5_mean = np.round(trace.B5.mean(axis=0), 3)
            extra = f" | b4={b4_mean} | B5={B5_mean}"

        print(
            f"[{spec['short']}] {elapsed:5.1f}s | WAIC={ev.waic:7.2f} (p={ev.p_waic:5.1f}) | "
            f"test_lpd={ev.test_lpd:7.2f} | RMSE={ev.test_rmse:.3f} | "
            f"r={trace.r.mean():.2f} (ESS={trace.r_ess:4.1f}) | ARI={ari:.3f} | K={k_mean}{extra}"
        )
        results.append({"spec": spec, "trace": trace, "ari": ari, "elapsed": elapsed})

    return results


def plot_comparison(res_time, res_layer):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Comparación Capítulo 5 (M5.1–M5.5): Escenario PerTime vs PerLayer", fontsize=13)
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974"]

    for row, (label, results, psm_m54_idx, psm_m55_idx) in enumerate([
        ("Escenario A: PerTime real", res_time, 0, -1),
        ("Escenario B: PerLayer real", res_layer, 1, -1),
    ]):
        labels = [r["spec"]["short"] for r in results]
        waics = [r["trace"].eval.waic for r in results]
        rmses = [r["trace"].eval.test_rmse for r in results]

        ax = axes[row, 0]
        ax.bar(labels, waics, color=colors)
        ax.set_title(f"{label}\nWAIC (menor es mejor)", fontsize=10)
        pad = max(20.0, (max(waics) - min(waics)) * 0.15)
        ax.set_ylim(min(waics) - pad, max(waics) + pad)
        for i, w in enumerate(waics):
            ax.text(i, w + pad * 0.1, f"{w:.0f}", ha="center", va="bottom", fontsize=8)

        ax = axes[row, 1]
        ax.bar(labels, rmses, color=colors)
        ax.set_title(f"{label}\nRMSE hold-out", fontsize=10)
        ax.set_ylim(0, max(rmses) * 1.25)
        for i, rm in enumerate(rmses):
            ax.text(i, rm + 0.05, f"{rm:.2f}", ha="center", va="bottom", fontsize=8)

        tr_54 = results[3]["trace"]
        im1 = axes[row, 2].imshow(tr_54.psm[psm_m54_idx], vmin=0.0, vmax=1.0, cmap="viridis")
        axes[row, 2].set_title(f"PSM M5.4 (l={psm_m54_idx})\nARI={results[3]['ari']:.3f}", fontsize=10)
        fig.colorbar(im1, ax=axes[row, 2], fraction=0.046, pad=0.04)

        tr_55 = results[4]["trace"]
        im2 = axes[row, 3].imshow(tr_55.psm[psm_m55_idx], vmin=0.0, vmax=1.0, cmap="viridis")
        axes[row, 3].set_title(f"PSM M5.5 (t=T-1)\nARI={results[4]['ari']:.3f}", fontsize=10)
        fig.colorbar(im2, ax=axes[row, 3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()


def main():
    Y_time, z_time, _, _ = simulate_time_varying_tensor(rho_ar=(0.18, 0.08))
    res_time = run_scenario(
        "ESCENARIO A: Comunidades variables en el tiempo (PerTime verdadero)",
        Y_time,
        z_time,
        truth_type="time",
        n_lags=2,
        n_cov=1,
        sigma_B1=0.015,
        sigma_B2=0.015,
        sigma_B3=0.15,
        n_samples=300,
        burn_in=400,
        base_seed=100,
    )

    Y_layer, z_layer, _, _ = simulate_layer_varying_tensor(rho_ar=(0.18, 0.08))
    res_layer = run_scenario(
        "ESCENARIO B: Comunidades variables en las capas (PerLayer verdadero)",
        Y_layer,
        z_layer,
        truth_type="layer",
        n_lags=2,
        n_cov=1,
        sigma_B1=0.015,
        sigma_B2=0.015,
        sigma_B3=0.15,
        n_samples=300,
        burn_in=400,
        base_seed=200,
    )

    plot_comparison(res_time, res_layer)


if __name__ == "__main__":
    main()