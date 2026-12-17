import os
import sys
import pickle
import time
from pathlib import Path
import numpy as np

# Compatible tanto con ejecución como script (.py) como en notebook (.ipynb)
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd().resolve()

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from countdynamicblocknetworks import _core
from run_icews_ch4_3d_experiments import (
    load_icews_3d_projections,
    compute_empirical_mu_A,
    compute_ess_1d,
    compute_geweke_z,
)

OUT_PKL = BASE_DIR / "icews_ch4_3d_results.pkl"

print(f"[1/3] Loading saved results checkpoint from: {OUT_PKL}", flush=True)
with open(OUT_PKL, "rb") as f:
    results = pickle.load(f)

print(f"[2/3] Loading ICEWS 3D projections from: {BASE_DIR}", flush=True)
icews = load_icews_3d_projections(BASE_DIR)
Y_IJL = icews["Y_IJL"]
Y_IJT = icews["Y_IJT"]
Y_IJL_4d = np.ascontiguousarray(Y_IJL[:, :, :, None])
Y_IJT_4d = np.ascontiguousarray(Y_IJT[:, :, None, :])
print(
    f"      Loaded Y^{{I,J,L}} shape={Y_IJL.shape} | Y^{{I,J,T}} shape={Y_IJT.shape}",
    flush=True,
)


def run_conditional_check(
    group_name: str,
    m_key: str,
    Y_3d: np.ndarray,
    Y_4d: np.ndarray,
    mode,
    c_L: float,
    c_T: float,
    n_samples: int = 1000,
    burn_in: int = 2000,
    thin: int = 10,
):
    print(f"\n  -> Starting conditional check for [{group_name}] {m_key} ...", flush=True)
    res = results[group_name][m_key]
    z_vi = np.asarray(res["z_vi_m"], dtype=np.int32)
    r_init = float(res["r_mean"])
    mu_A = compute_empirical_mu_A(Y_3d, initial_r=r_init)

    print(
        f"     Initializing GridDCSBMSampler (r_init={r_init:.4f}, c_L={c_L}, c_T={c_T}, "
        f"burn_in={burn_in}, n_samples={n_samples}, thin={thin})...",
        flush=True,
    )

    # m_aux=1 and n_rgsm_scans=1 satisfy constructor validation (>= 1);
    # fix_partitions=True skips both Neal-8 and RGSM moves completely.
    move_cfg = _core.PartitionMoveConfig()
    move_cfg.m_aux = 1
    move_cfg.n_rgsm_scans = 1
    move_cfg.do_split_merge = False
    move_cfg.fix_partitions = True

    sampler = _core.GridDCSBMSampler(
        Y_4d,
        mode=mode,
        gamma=res.get("gamma", 0.15),
        c_L=c_L,
        c_T=c_T,
        per_layer_degrees=False,
        sigma_a=1.0,
        mu_A=mu_A,
        sigma_A=res.get("sigma_A", 2.5),
        a_r=2.0,
        b_r=2.0,
        initial_r=r_init,
        move_cfg=move_cfg,
        seed=2026,
    )

    M = Y_3d.shape[2]
    print(f"     Fixing Min-VI partition across M={M} slice(s) (mode={mode})...", flush=True)
    if mode == _core.PartitionIndexingMode.Shared:
        sampler.set_partition_assignments(0, z_vi[0].tolist())
    else:
        for m in range(M):
            sampler.set_partition_assignments(m, z_vi[m].tolist())

    print("     Running MCMC sampler (burn-in + thinned posterior draws)...", flush=True)
    t0 = time.perf_counter()
    trace = sampler.run(n_samples=n_samples, burn_in=burn_in, thin=thin)
    dt = time.perf_counter() - t0

    print("     Computing convergence diagnostics (ESS, Geweke, split-half, corr)...", flush=True)
    r_tr = np.asarray(trace.r, dtype=np.float64)
    ll_tr = np.asarray(trace.log_likelihood, dtype=np.float64)
    ess_r = compute_ess_1d(r_tr)
    ess_ll = compute_ess_1d(ll_tr)
    gew_r = compute_geweke_z(r_tr)

    half = len(r_tr) // 2
    r_h1 = float(np.mean(r_tr[:half]))
    r_h2 = float(np.mean(r_tr[half:]))

    if hasattr(trace, "mu0"):
        mu0_tr = np.asarray(trace.mu0, dtype=np.float64)
        ess_mu0 = compute_ess_1d(mu0_tr)
        gew_mu0 = compute_geweke_z(mu0_tr)
        corr_r_mu0 = float(np.corrcoef(r_tr, mu0_tr)[0, 1])
    else:
        ess_mu0 = np.nan
        gew_mu0 = np.nan
        corr_r_mu0 = np.nan

    print(
        f"     [DONE {dt:5.1f}s] {m_key:12s} | "
        f"r={np.mean(r_tr):.4f} (SD={np.std(r_tr):.4f}, 1ra={r_h1:.4f}, 2da={r_h2:.4f}) | "
        f"ESS(r)={ess_r:5.1f} | ESS(LL)={ess_ll:5.1f} | ESS(mu0)={ess_mu0:5.1f} | "
        f"Geweke(r)={gew_r:+.2f} | Geweke(mu0)={gew_mu0:+.2f} | corr(r,mu0)={corr_r_mu0:+.3f}",
        flush=True,
    )


print("\n[3/3] === CONDITIONAL CHECK GIVEN MIN-VI PARTITION (Y^{I,J,L}) ===", flush=True)
for m_key in ["M4.1", "M4.2", "M4.3_c1.0", "M4.3_c2.0"]:
    if m_key in results["multilayer_IJL"]:
        r = results["multilayer_IJL"][m_key]
        mode = (
            _core.PartitionIndexingMode.Shared
            if m_key == "M4.1"
            else _core.PartitionIndexingMode.PerLayer
        )
        run_conditional_check(
            "multilayer_IJL",
            m_key,
            Y_IJL,
            Y_IJL_4d,
            mode,
            r["c_L"],
            0.0,
            n_samples=1000,
            burn_in=2000,
            thin=10,
        )
    else:
        print(f"  [SKIP] {m_key} not found in results['multilayer_IJL']", flush=True)

print("\n=== CONDITIONAL CHECK GIVEN MIN-VI PARTITION (Y^{I,J,T}) ===", flush=True)
for m_key in ["M4.5", "M4.6_c1.0", "M4.6_c2.0"]:
    if m_key in results["dynamic_IJT"]:
        r = results["dynamic_IJT"][m_key]
        run_conditional_check(
            "dynamic_IJT",
            m_key,
            Y_IJT,
            Y_IJT_4d,
            _core.PartitionIndexingMode.PerTime,
            0.0,
            r["c_T"],
            n_samples=500,
            burn_in=1500,
            thin=4,
        )
    else:
        print(f"  [SKIP] {m_key} not found in results['dynamic_IJT']", flush=True)

print("\n[SUCCESS] All conditional ESS checks completed.", flush=True)