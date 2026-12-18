import json
import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import countdynamicblocknetworks._core as cdbn  # Adjust if your module name differs


HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "ICEWS_top50_proj_IJLT.npz"
META_PATH = HERE / "ICEWS_top50_projections_metadata.json"
OUT_DIR = HERE / "results_m5"


def _extract_2d_matrix(obj) -> np.ndarray:
    """Unwrap 0-D numpy object arrays and convert sparse matrices to dense 2D int64 arrays."""
    if isinstance(obj, np.ndarray) and obj.ndim == 0 and obj.dtype == object:
        obj = obj.item()

    if hasattr(obj, "toarray"):
        obj = obj.toarray()
    elif hasattr(obj, "todense"):
        obj = np.asarray(obj.todense())

    mat = np.asarray(obj, dtype=np.int64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(
            f"Expected square 2D matrix after unwrapping, got shape {mat.shape} (type={type(obj)})"
        )
    return mat


def load_icews_tensor(npz_path: Path, meta_path: Path):
    """Load and assemble the 4D tensor (N, N, L, T) from ICEWS .npz and optional metadata."""
    if not npz_path.exists():
        raise FileNotFoundError(f"File not found: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    keys = list(data.keys())
    print(f"Found {len(keys)} keys in {npz_path.name} (first 5: {keys[:5]})", flush=True)

    # Case 1: Single 4D array inside the archive
    tensor_key = None
    for k in keys:
        arr = data[k]
        if isinstance(arr, np.ndarray) and arr.ndim == 4:
            tensor_key = k
            break

    if tensor_key is not None:
        Y = np.asarray(data[tensor_key], dtype=np.int64)
        source_desc = f"'{tensor_key}'"
    else:
        # Case 2: Individual 2D slices keyed as A_{l}_{t} (dense or pickled sparse matrices)
        slice_keys = []
        for k in keys:
            parts = k.split("_")
            if len(parts) == 3 and parts[0] == "A" and parts[1].isdigit() and parts[2].isdigit():
                slice_keys.append((int(parts[1]), int(parts[2]), k))

        if not slice_keys:
            raise ValueError(
                f"No 4D array or A_l_t 2D slices found in {npz_path.name}. Sample keys: {keys[:10]}"
            )

        L = max(l for l, _, _ in slice_keys) + 1
        T = max(t for _, t, _ in slice_keys) + 1
        first_mat = _extract_2d_matrix(data[slice_keys[0][2]])
        N = first_mat.shape[0]

        Y = np.zeros((N, N, L, T), dtype=np.int64)
        for l, t, k in slice_keys:
            Y[:, :, l, t] = _extract_2d_matrix(data[k])
        source_desc = f"{len(slice_keys)} slices (A_l_t)"

    N, N2, L, T = Y.shape
    if N != N2:
        raise ValueError(f"Expected a square tensor along the first two axes, got {Y.shape}")

    # Ensure zero diagonal and non-negative counts
    if (Y < 0).any():
        raise ValueError("Tensor contains negative values.")
    for i in range(N):
        Y[i, i, :, :] = 0

    meta = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    print(
        f"Tensor loaded from {source_desc}: shape={Y.shape} | total_events={Y.sum():,} | "
        f"max={Y.max()} | zeros={(Y == 0).mean():.2%}",
        flush=True,
    )
    return Y, meta


def make_last_step_holdout_mask(N: int, L: int, T: int):
    """Mask the last time step t = T-1 (off-diagonal) for predictive evaluation."""
    mask = np.zeros((N, N, L, T), dtype=np.uint8)
    for i in range(N):
        for j in range(N):
            if i != j:
                mask[i, j, :, T - 1] = 1
    return mask


def get_model_specs(base_seed: int = 2026):
    """Exact configuration of the 5 Chapter 5 models (Table tab:all_models_summary)."""
    return [
        {
            "short": "M5.1",
            "name": "M5.1. NB-DC-MLTR (AR baseline)",
            "use_blocks": False,
            "partition_mode": None,
            "use_mltr": True,
            "c_L": 0.0,
            "c_T": 0.0,
            "seed": base_seed + 1,
        },
        {
            "short": "M5.2",
            "name": "M5.2. Multilayer 4D CPP DC-SBM",
            "use_blocks": True,
            "partition_mode": cdbn.PartitionIndexingMode.PerLayer,
            "use_mltr": False,
            "c_L": 1.0,
            "c_T": 0.0,
            "seed": base_seed + 2,
        },
        {
            "short": "M5.3",
            "name": "M5.3. Dynamic 4D Markov-CPP DC-SBM",
            "use_blocks": True,
            "partition_mode": cdbn.PartitionIndexingMode.PerTime,
            "use_mltr": False,
            "c_L": 0.0,
            "c_T": 1.0,
            "seed": base_seed + 3,
        },
        {
            "short": "M5.4",
            "name": "M5.4. Multilayer NB-DC-SBM-MLTR",
            "use_blocks": True,
            "partition_mode": cdbn.PartitionIndexingMode.PerLayer,
            "use_mltr": True,
            "c_L": 1.0,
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
            "c_T": 1.0,
            "seed": base_seed + 5,
        },
    ]


def run_model(
    spec,
    Y,
    test_mask,
    n_samples=300,
    burn_in=500,
    thin=2,
    init_K=4,
    gamma=0.5,
    m_aux=3,
    n_rgsm_scans=5,
    n_cont_substeps=2,
    save_outputs=True,
):
    N = Y.shape[0]

    cfg = cdbn.TensorRegressionConfig()
    cfg.use_intercept = True
    cfg.use_degrees = True
    cfg.use_blocks = spec["use_blocks"]
    cfg.use_mltr = spec["use_mltr"]
    cfg.use_block_mltr = False
    cfg.use_array_normal = False
    cfg.t_start = 1
    cfg.gamma = gamma

    if spec["partition_mode"] is not None:
        cfg.partition_mode = spec["partition_mode"]
    cfg.c_L = spec["c_L"]
    cfg.c_T = spec["c_T"]

    cfg.move_cfg.m_aux = m_aux
    cfg.move_cfg.n_rgsm_scans = n_rgsm_scans
    cfg.move_cfg.n_cont_substeps = n_cont_substeps
    cfg.move_cfg.do_split_merge = spec["use_blocks"]
    cfg.move_cfg.fix_partitions = not spec["use_blocks"]

    print(f"\n--> Starting {spec['name']} ...", flush=True)
    sampler = cdbn.TensorRegressionSampler(Y, config=cfg, seed=spec["seed"])

    if spec["use_blocks"]:
        rng = np.random.default_rng(spec["seed"] + 1000)
        P = sampler.num_partitions
        init_parts = [
            rng.integers(0, init_K, size=N, dtype=np.int32).tolist()
            for _ in range(P)
        ]
        sampler.set_initial_partitions(init_parts)

    t0 = time.perf_counter()
    trace = sampler.run(n_samples=n_samples, burn_in=burn_in, thin=thin, test_mask=test_mask)
    elapsed = time.perf_counter() - t0

    ev = trace.eval
    k_mean = trace.K.mean(axis=0) if spec["use_blocks"] else np.array([1.0])

    print(f"=== {spec['name']} ({elapsed:.1f} s) ===", flush=True)
    print(f"psi_L={sampler.psi_L:.4f}, psi_T={sampler.psi_T:.4f} | num_partitions={sampler.num_partitions}", flush=True)
    print(f"r:   mean={trace.r.mean():.3f}, sd={trace.r.std():.3f}, ESS={trace.r_ess:.1f}", flush=True)
    print(f"mu0: mean={trace.mu0.mean():.3f}, sd={trace.mu0.std():.3f}, ESS={trace.mu0_ess:.1f}", flush=True)
    print(f"K mean: min={k_mean.min():.2f}, median={np.median(k_mean):.2f}, max={k_mean.max():.2f}", flush=True)
    print(f"RGSM acc: {trace.rgsm_acceptance_rate:.3f}", flush=True)
    print(f"WAIC:     {ev.waic:.2f} (lppd={ev.lppd:.2f}, p_waic={ev.p_waic:.2f}, n_obs={ev.n_obs})", flush=True)
    print(f"Hold-out: test_lpd={ev.test_lpd:.2f}, RMSE={ev.test_rmse:.3f}, MAE={ev.test_mae:.3f}, n_test={ev.n_test}", flush=True)

    summary = {
        "short": spec["short"],
        "name": spec["name"],
        "elapsed_s": float(elapsed),
        "waic": float(ev.waic),
        "lppd": float(ev.lppd),
        "p_waic": float(ev.p_waic),
        "n_obs": int(ev.n_obs),
        "test_lpd": float(ev.test_lpd),
        "test_rmse": float(ev.test_rmse),
        "test_mae": float(ev.test_mae),
        "n_test": int(ev.n_test),
        "r_mean": float(trace.r.mean()),
        "r_sd": float(trace.r.std()),
        "r_ess": float(trace.r_ess),
        "mu0_mean": float(trace.mu0.mean()),
        "mu0_sd": float(trace.mu0.std()),
        "mu0_ess": float(trace.mu0_ess),
        "rgsm_acc": float(trace.rgsm_acceptance_rate),
        "k_mean_min": float(k_mean.min()),
        "k_mean_median": float(np.median(k_mean)),
        "k_mean_max": float(k_mean.max()),
        "psi_L": float(sampler.psi_L),
        "psi_T": float(sampler.psi_T),
    }

    if save_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "trace": {
                "r": trace.r,
                "mu0": trace.mu0,
                "log_likelihood": trace.log_likelihood,
                "K": trace.K,
                "partitions": trace.partitions,
                "psm": trace.psm,
            },
        }
        out_pkl = OUT_DIR / f"{spec['short'].lower()}_result.pkl"
        with open(out_pkl, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved result to {out_pkl}", flush=True)

    return {"spec": spec, "trace": trace, "summary": summary}


def plot_results(results):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    fig.suptitle("ICEWS Top-50 (IJLT): Chapter 5 Comparison (M5.1 – M5.5)", fontsize=13)
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974"]

    labels = [r["spec"]["short"] for r in results]
    waics = [r["summary"]["waic"] for r in results]
    rmses = [r["summary"]["test_rmse"] for r in results]

    # 1. Log-likelihood
    ax = axes[0, 0]
    for r in results:
        ax.plot(r["trace"].log_likelihood, label=r["spec"]["short"], alpha=0.8)
    ax.set_title("Log-likelihood")
    ax.set_xlabel("Post burn-in sample")
    ax.legend(fontsize=8)

    # 2. Dispersion parameter r
    ax = axes[0, 1]
    for r in results:
        ax.plot(r["trace"].r, label=r["spec"]["short"], alpha=0.8)
    ax.set_title("Dispersion parameter r")
    ax.set_xlabel("Post burn-in sample")
    ax.legend(fontsize=8)

    # 3. WAIC
    ax = axes[0, 2]
    ax.bar(labels, waics, color=colors[: len(results)])
    ax.set_title("WAIC (lower is better)")
    pad = max(100.0, (max(waics) - min(waics)) * 0.15)
    ax.set_ylim(min(waics) - pad, max(waics) + pad)
    for i, w in enumerate(waics):
        ax.text(i, w + pad * 0.08, f"{w:,.0f}", ha="center", va="bottom", fontsize=7.5)

    # 4. Hold-out RMSE
    ax = axes[0, 3]
    ax.bar(labels, rmses, color=colors[: len(results)])
    ax.set_title("Hold-out RMSE (t = T-1)")
    ax.set_ylim(0, max(rmses) * 1.25)
    for i, rm in enumerate(rmses):
        ax.text(i, rm + max(rmses) * 0.02, f"{rm:.2f}", ha="center", va="bottom", fontsize=8)

    # 5-8. PSM for M5.2–M5.5
    psm_results = [r for r in results if r["spec"]["use_blocks"]]
    for idx, res in enumerate(psm_results[:4]):
        ax = axes[1, idx]
        spec = res["spec"]
        tr = res["trace"]
        p_idx = -1 if spec["partition_mode"] == cdbn.PartitionIndexingMode.PerTime else 0
        slice_lbl = "t=T-1" if spec["partition_mode"] == cdbn.PartitionIndexingMode.PerTime else "l=0"
        im = ax.imshow(tr.psm[p_idx], vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_title(f"PSM {spec['short']} ({slice_lbl})")
        ax.set_xlabel("Node")
        ax.set_ylabel("Node")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()


def main():
    Y, _ = load_icews_tensor(DATA_PATH, META_PATH)
    N, _, L, T = Y.shape
    test_mask = make_last_step_holdout_mask(N, L, T)

    # Balanced MCMC settings for N=50 (for a quick timing test, try n_samples=50, burn_in=50, thin=1)
    n_samples = 300
    burn_in = 500
    thin = 2

    specs = get_model_specs(base_seed=2026)
    results = [
        run_model(
            spec,
            Y,
            test_mask,
            n_samples=n_samples,
            burn_in=burn_in,
            thin=thin,
            init_K=4,
            gamma=0.5,
            m_aux=3,
            n_rgsm_scans=5,
            n_cont_substeps=2,
            save_outputs=True,
        )
        for spec in specs
    ]

    # Save combined summary table as pickle
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries_pkl = OUT_DIR / "all_models_summary.pkl"
    with open(all_summaries_pkl, "wb") as f:
        pickle.dump([res["summary"] for res in results], f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nSaved combined summaries to {all_summaries_pkl}", flush=True)

    # Print final summary table
    print("\n" + "=" * 102)
    print(
        f"{'Model':<8} {'WAIC':>11} {'p_waic':>8} {'test_lpd':>10} "
        f"{'RMSE':>7} {'MAE':>7} {'r_mean':>7} {'mu0':>7} {'ESS(r)':>7} {'K_med':>6} {'t(s)':>7}"
    )
    print("-" * 102)
    for res in results:
        s = res["summary"]
        print(
            f"{s['short']:<8} {s['waic']:11.2f} {s['p_waic']:8.2f} {s['test_lpd']:10.2f} "
            f"{s['test_rmse']:7.3f} {s['test_mae']:7.3f} {s['r_mean']:7.3f} {s['mu0_mean']:7.3f} "
            f"{s['r_ess']:7.1f} {s['k_mean_median']:6.2f} {s['elapsed_s']:7.1f}"
        )
    print("=" * 102)

    plot_results(results)


if __name__ == "__main__":
    main()