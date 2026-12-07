#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/math/numerics.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/block_effect.hpp"
#include "cdbn/predictors/degree_effect.hpp"
#include "cdbn/predictors/intercept_effect.hpp"

namespace cdbn::inference {

using Neal8PenaltyFn = std::function<double(int, int)>;
using SplitMergePenaltyDiffFn =
    std::function<double(const partitions::GnedinPartition&, const partitions::GnedinPartition&)>;

/**
 * @brief Configuration for local (Neal Algorithm 8) and global (RGSM) partition updates.
 */
struct PartitionMoveConfig {
    int m_aux = 3;
    int n_rgsm_scans = 5;
    bool do_split_merge = true;
};

/**
 * @brief Single-node Gibbs reallocation sweep via Neal's Algorithm 8 (Section 3.2.1, Step 5).
 * Reallocates each node i in {0, ..., N-1} across active clusters and m_aux auxiliary
 * clusters under the Gnedin process predictive weights (Eq. 3.16), updating state.H incrementally.
 */
template <typename RNG>
inline void neal8_sweep(const data::NetworkTensor& Y,
                        partitions::GnedinPartition& pi,
                        predictors::BlockEffect& blocks,
                        AugmentationState& state,
                        int m_aux,
                        RNG& rng,
                        const Neal8PenaltyFn& extra_log_prior = nullptr) {
    if (m_aux < 1) {
        throw std::invalid_argument("neal8_sweep requires m_aux >= 1");
    }
    const int N = pi.N();
    if (pi.K() != blocks.K() || state.N() != N) {
        throw std::invalid_argument("Dimension mismatch in neal8_sweep");
    }

    std::normal_distribution<double> prior_A(blocks.mu_A(), blocks.sigma_A());
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    for (int i = 0; i < N; ++i) {
        const int g_old = pi.assignment(i);
        const bool was_singleton = (pi.cluster_size(g_old) == 1);
        const int K_before = pi.K();

        // 1. Subtract node i's current block contributions from state.H
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int g_j = pi.assignment(j);
            const double a_ij = blocks(g_old, g_j);
            const double a_ji = blocks(g_j, g_old);
            for (int l = 0; l < state.L(); ++l) {
                for (int t = state.t_start(); t < state.T(); ++t) {
                    state.H(i, j, l, t) -= a_ij;
                    state.H(j, i, l, t) -= a_ji;
                }
            }
        }

        // Save old singleton parameters before remove_node swaps cluster indices
        std::vector<double> saved_row(K_before, blocks.mu_A());
        std::vector<double> saved_col(K_before, blocks.mu_A());
        double saved_self = blocks(g_old, g_old);
        if (was_singleton) {
            for (int g = 0; g < K_before; ++g) {
                saved_row[g] = blocks(g_old, g);
                saved_col[g] = blocks(g, g_old);
            }
        }

        // 2. Remove node i from partition and synchronize BlockEffect if cluster emptied
        const partitions::RemoveResult rem = pi.remove_node(i);
        if (rem.cluster_removed) {
            blocks.on_cluster_removed(rem);
        }
        const int K_rem = blocks.K();

        // 3. Prepare m_aux auxiliary cluster parameters
        std::vector<std::vector<double>> aux_out(m_aux, std::vector<double>(K_rem, blocks.mu_A()));
        std::vector<std::vector<double>> aux_in(m_aux, std::vector<double>(K_rem, blocks.mu_A()));
        std::vector<double> aux_self(m_aux, blocks.mu_A());

        int start_fresh = 0;
        if (was_singleton) {
            for (int r_new = 0; r_new < K_rem; ++r_new) {
                const int r_old = (r_new == rem.old_cluster) ? rem.swapped_from : r_new;
                aux_out[0][r_new] = saved_row[r_old];
                aux_in[0][r_new] = saved_col[r_old];
            }
            aux_self[0] = saved_self;
            start_fresh = 1;
        }
        for (int c = start_fresh; c < m_aux; ++c) {
            for (int g = 0; g < K_rem; ++g) {
                aux_out[c][g] = prior_A(rng);
                aux_in[c][g] = prior_A(rng);
            }
            aux_self[c] = prior_A(rng);
        }

        // 4. Evaluate unnormalized log-probabilities across K_rem existing + m_aux auxiliary clusters
        const int n_candidates = K_rem + m_aux;
        std::vector<double> log_weights(n_candidates, -std::numeric_limits<double>::infinity());

        const double exist_factor = static_cast<double>(N - 1 - K_rem) + pi.gamma();
        const double new_total_weight =
            static_cast<double>(K_rem) * (static_cast<double>(K_rem) - pi.gamma());
        const double log_aux_prior = std::log(std::max(1e-300, new_total_weight / m_aux));

        for (int cand = 0; cand < n_candidates; ++cand) {
            double lp = 0.0;
            if (cand < K_rem) {
                const double w_prior = static_cast<double>(pi.cluster_size(cand) + 1) * exist_factor;
                lp = std::log(std::max(1e-300, w_prior));
            } else {
                lp = log_aux_prior;
            }

            if (extra_log_prior) {
                lp += extra_log_prior(i, cand);
            }

            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int g_j = pi.assignment(j);
                const double a_ij = (cand < K_rem) ? blocks(cand, g_j) : aux_out[cand - K_rem][g_j];
                const double a_ji = (cand < K_rem) ? blocks(g_j, cand) : aux_in[cand - K_rem][g_j];

                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const double h_ij = state.H(i, j, l, t) + a_ij;
                        const double w_ij = state.omega(i, j, l, t);
                        const double z_ij = state.z(i, j, l, t, Y);

                        const double h_ji = state.H(j, i, l, t) + a_ji;
                        const double w_ji = state.omega(j, i, l, t);
                        const double z_ji = state.z(j, i, l, t, Y);

                        lp += (z_ij * h_ij - 0.5 * w_ij * h_ij * h_ij)
                              + (z_ji * h_ji - 0.5 * w_ji * h_ji * h_ji);
                    }
                }
            }
            log_weights[cand] = lp;
        }

        // 5. Sample candidate cluster via log-sum-exp normalization
        const double max_lw = *std::max_element(log_weights.begin(), log_weights.end());
        double sum_exp = 0.0;
        for (double lw : log_weights) {
            sum_exp += std::exp(lw - max_lw);
        }
        const double target = unif(rng) * sum_exp;
        double cum = 0.0;
        int chosen = n_candidates - 1;
        for (int cand = 0; cand < n_candidates; ++cand) {
            cum += std::exp(log_weights[cand] - max_lw);
            if (target <= cum) {
                chosen = cand;
                break;
            }
        }

        // 6. Commit assignment and restore state.H
        int final_cluster = chosen;
        if (chosen < K_rem) {
            pi.assign_node(i, chosen);
        } else {
            const int m_idx = chosen - K_rem;
            pi.assign_node(i, K_rem);
            blocks.on_cluster_added(aux_out[m_idx], aux_in[m_idx], aux_self[m_idx]);
            final_cluster = K_rem;
        }

        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int g_j = pi.assignment(j);
            const double a_ij = blocks(final_cluster, g_j);
            const double a_ji = blocks(g_j, final_cluster);
            for (int l = 0; l < state.L(); ++l) {
                for (int t = state.t_start(); t < state.T(); ++t) {
                    state.H(i, j, l, t) += a_ij;
                    state.H(j, i, l, t) += a_ji;
                }
            }
        }
    }
}

namespace detail {

/**
 * @brief Helper holding temporary split parameters (subclusters a and b) during RGSM.
 */
struct SplitBlockParams {
    double a_aa = 0.0;
    double a_ab = 0.0;
    double a_ba = 0.0;
    double a_bb = 0.0;
    std::vector<double> a_ac;  // size K_other
    std::vector<double> a_bc;  // size K_other
    std::vector<double> a_ca;  // size K_other
    std::vector<double> a_cb;  // size K_other
};

struct MergedBlockParams {
    double a_gg = 0.0;
    std::vector<double> a_gc;  // size K_other
    std::vector<double> a_cg;  // size K_other
};

inline double gaussian_log_pdf(double x, double mean, double var) noexcept {
    const double diff = x - mean;
    return -0.5 * (math::LOG_TWO_PI + std::log(var) + (diff * diff) / var);
}

}  // namespace detail

/**
 * @brief Global split-merge move via Jain & Neal (2004) Restricted Gibbs Split-Merge (RGSM)
 * (Section 3.2.1, Step 5).
 * @return true if the Metropolis-Hastings proposal was accepted.
 */
template <typename RNG>
inline bool rgsm_split_merge_move(const data::NetworkTensor& Y,
                                  partitions::GnedinPartition& pi,
                                  predictors::BlockEffect& blocks,
                                  AugmentationState& state,
                                  int n_rgsm_scans,
                                  RNG& rng,
                                  const SplitMergePenaltyDiffFn& extra_log_prior_diff = nullptr) {
    const int N = pi.N();
    if (N < 2 || pi.K() != blocks.K() || state.N() != N) {
        return false;
    }

    // Draw two distinct anchor nodes i1 != i2 uniformly at random
    std::uniform_int_distribution<int> node_dist(0, N - 1);
    const int i1 = node_dist(rng);
    int i2 = node_dist(rng);
    while (i2 == i1) {
        i2 = node_dist(rng);
    }

    const int g1_orig = pi.assignment(i1);
    const int g2_orig = pi.assignment(i2);
    const bool is_split = (g1_orig == g2_orig);

    // Build mapping from remaining clusters (excluding g1_orig, g2_orig) to 0 .. K_other - 1
    const int K_orig = pi.K();
    std::vector<int> other_orig_ids;
    std::vector<int> orig_to_other(K_orig, -1);
    for (int g = 0; g < K_orig; ++g) {
        if (g != g1_orig && g != g2_orig) {
            orig_to_other[g] = static_cast<int>(other_orig_ids.size());
            other_orig_ids.push_back(g);
        }
    }
    const int K_other = static_cast<int>(other_orig_ids.size());

    // Collect set S of non-anchor nodes in the active cluster(s)
    std::vector<int> S_nodes;
    for (int m = 0; m < N; ++m) {
        if (m == i1 || m == i2) {
            continue;
        }
        const int gm = pi.assignment(m);
        if (gm == g1_orig || gm == g2_orig) {
            S_nodes.push_back(m);
        }
    }

    // Extract residual predictor h^{(-A)} for all dyads touching {i1, i2} U S_nodes
    std::vector<bool> in_active_set(N, false);
    in_active_set[i1] = true;
    in_active_set[i2] = true;
    for (int m : S_nodes) {
        in_active_set[m] = true;
    }

    const int LT = state.L() * state.T();
    std::vector<double> h_base(static_cast<std::size_t>(N) * N * LT, 0.0);
    for (int u = 0; u < N; ++u) {
        for (int v = 0; v < N; ++v) {
            if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                continue;
            }
            const double a_uv = blocks(pi.assignment(u), pi.assignment(v));
            for (int l = 0; l < state.L(); ++l) {
                for (int t = state.t_start(); t < state.T(); ++t) {
                    const std::size_t flat =
                        ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                    h_base[flat] = state.H(u, v, l, t) - a_uv;
                }
            }
        }
    }

    const double mu_A = blocks.mu_A();
    const double inv_var_A = blocks.inv_sigma_A_sq();
    std::normal_distribution<double> std_norm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // Helper: sample or evaluate conditional Gaussian for a single block entry given (sum_w, sum_r)
    auto sample_and_logpdf_block = [&](double sum_w, double sum_r, double& val, bool do_sample) -> double {
        const double post_var = 1.0 / (inv_var_A + sum_w);
        const double post_mean = post_var * (mu_A * inv_var_A + sum_r);
        if (do_sample) {
            val = post_mean + std::sqrt(post_var) * std_norm(rng);
        }
        return detail::gaussian_log_pdf(val, post_mean, post_var);
    };

    // Helper: update or evaluate all 4*K_other + 4 split block parameters given launch labels (0=a, 1=b)
    auto gibbs_split_blocks = [&](const std::vector<int>& sub_label,
                                  detail::SplitBlockParams& sp,
                                  bool do_sample) -> double {
        double s_w[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        double s_r[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        std::vector<double> w_ac(K_other, 0.0), r_ac(K_other, 0.0);
        std::vector<double> w_bc(K_other, 0.0), r_bc(K_other, 0.0);
        std::vector<double> w_ca(K_other, 0.0), r_ca(K_other, 0.0);
        std::vector<double> w_cb(K_other, 0.0), r_cb(K_other, 0.0);

        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const double w = state.omega(u, v, l, t);
                        const double z = state.z(u, v, l, t, Y);
                        const std::size_t flat =
                            ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                        const double rem = z - w * h_base[flat];

                        if (in_active_set[u] && in_active_set[v]) {
                            const int lu = sub_label[u];
                            const int lv = sub_label[v];
                            s_w[lu][lv] += w;
                            s_r[lu][lv] += rem;
                        } else if (in_active_set[u]) {
                            const int c = orig_to_other[pi.assignment(v)];
                            if (sub_label[u] == 0) {
                                w_ac[c] += w;
                                r_ac[c] += rem;
                            } else {
                                w_bc[c] += w;
                                r_bc[c] += rem;
                            }
                        } else {
                            const int c = orig_to_other[pi.assignment(u)];
                            if (sub_label[v] == 0) {
                                w_ca[c] += w;
                                r_ca[c] += rem;
                            } else {
                                w_cb[c] += w;
                                r_cb[c] += rem;
                            }
                        }
                    }
                }
            }
        }

        double log_q = 0.0;
        log_q += sample_and_logpdf_block(s_w[0][0], s_r[0][0], sp.a_aa, do_sample);
        log_q += sample_and_logpdf_block(s_w[0][1], s_r[0][1], sp.a_ab, do_sample);
        log_q += sample_and_logpdf_block(s_w[1][0], s_r[1][0], sp.a_ba, do_sample);
        log_q += sample_and_logpdf_block(s_w[1][1], s_r[1][1], sp.a_bb, do_sample);

        for (int c = 0; c < K_other; ++c) {
            log_q += sample_and_logpdf_block(w_ac[c], r_ac[c], sp.a_ac[c], do_sample);
            log_q += sample_and_logpdf_block(w_bc[c], r_bc[c], sp.a_bc[c], do_sample);
            log_q += sample_and_logpdf_block(w_ca[c], r_ca[c], sp.a_ca[c], do_sample);
            log_q += sample_and_logpdf_block(w_cb[c], r_cb[c], sp.a_cb[c], do_sample);
        }
        return log_q;
    };

    // Helper: update or evaluate merged block parameters (a_gg, a_gc, a_cg)
    auto gibbs_merged_blocks = [&](detail::MergedBlockParams& mp, bool do_sample) -> double {
        double s_w_gg = 0.0;
        double s_r_gg = 0.0;
        std::vector<double> w_gc(K_other, 0.0), r_gc(K_other, 0.0);
        std::vector<double> w_cg(K_other, 0.0), r_cg(K_other, 0.0);

        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const double w = state.omega(u, v, l, t);
                        const double z = state.z(u, v, l, t, Y);
                        const std::size_t flat =
                            ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                        const double rem = z - w * h_base[flat];

                        if (in_active_set[u] && in_active_set[v]) {
                            s_w_gg += w;
                            s_r_gg += rem;
                        } else if (in_active_set[u]) {
                            const int c = orig_to_other[pi.assignment(v)];
                            w_gc[c] += w;
                            r_gc[c] += rem;
                        } else {
                            const int c = orig_to_other[pi.assignment(u)];
                            w_cg[c] += w;
                            r_cg[c] += rem;
                        }
                    }
                }
            }
        }

        double log_q = 0.0;
        log_q += sample_and_logpdf_block(s_w_gg, s_r_gg, mp.a_gg, do_sample);
        for (int c = 0; c < K_other; ++c) {
            log_q += sample_and_logpdf_block(w_gc[c], r_gc[c], mp.a_gc[c], do_sample);
            log_q += sample_and_logpdf_block(w_cg[c], r_cg[c], mp.a_cg[c], do_sample);
        }
        return log_q;
    };

    // Helper: one restricted Gibbs allocation sweep over S_nodes
    auto gibbs_split_allocations = [&](std::vector<int>& sub_label,
                                       const detail::SplitBlockParams& sp,
                                       const std::vector<int>& target_labels,
                                       bool do_sample) -> double {
        double log_q = 0.0;
        for (int m : S_nodes) {
            double lp[2] = {0.0, 0.0};
            for (int cand = 0; cand < 2; ++cand) {
                double ll = 0.0;
                for (int v = 0; v < N; ++v) {
                    if (m == v) {
                        continue;
                    }
                    double a_mv = 0.0;
                    double a_vm = 0.0;
                    if (in_active_set[v]) {
                        const int lv = sub_label[v];
                        if (cand == 0) {
                            a_mv = (lv == 0) ? sp.a_aa : sp.a_ab;
                            a_vm = (lv == 0) ? sp.a_aa : sp.a_ba;
                        } else {
                            a_mv = (lv == 0) ? sp.a_ba : sp.a_bb;
                            a_vm = (lv == 0) ? sp.a_ab : sp.a_bb;
                        }
                    } else {
                        const int c = orig_to_other[pi.assignment(v)];
                        a_mv = (cand == 0) ? sp.a_ac[c] : sp.a_bc[c];
                        a_vm = (cand == 0) ? sp.a_ca[c] : sp.a_cb[c];
                    }

                    for (int l = 0; l < state.L(); ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            const std::size_t flat_mv =
                                ((static_cast<std::size_t>(m) * N + v) * state.L() + l) * state.T() + t;
                            const std::size_t flat_vm =
                                ((static_cast<std::size_t>(v) * N + m) * state.L() + l) * state.T() + t;
                            const double h_mv = h_base[flat_mv] + a_mv;
                            const double h_vm = h_base[flat_vm] + a_vm;

                            const double w_mv = state.omega(m, v, l, t);
                            const double z_mv = state.z(m, v, l, t, Y);
                            const double w_vm = state.omega(v, m, l, t);
                            const double z_vm = state.z(v, m, l, t, Y);

                            ll += (z_mv * h_mv - 0.5 * w_mv * h_mv * h_mv)
                                  + (z_vm * h_vm - 0.5 * w_vm * h_vm * h_vm);
                        }
                    }
                }
                lp[cand] = ll;
            }

            const double max_lp = std::max(lp[0], lp[1]);
            const double p0 = std::exp(lp[0] - max_lp);
            const double p1 = std::exp(lp[1] - max_lp);
            const double prob0 = p0 / (p0 + p1);

            int chosen = 0;
            if (do_sample) {
                chosen = (unif(rng) < prob0) ? 0 : 1;
            } else {
                chosen = target_labels[m];
            }
            sub_label[m] = chosen;
            log_q += (chosen == 0) ? std::log(std::max(1e-300, prob0))
                                   : std::log(std::max(1e-300, 1.0 - prob0));
        }
        return log_q;
    };

    // Helper: augmented quadratic log-likelihood on dyads touching active set
    auto active_aug_loglik_split = [&](const std::vector<int>& sub_label,
                                       const detail::SplitBlockParams& sp) -> double {
        double ll = 0.0;
        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                double a_uv = 0.0;
                if (in_active_set[u] && in_active_set[v]) {
                    const int lu = sub_label[u];
                    const int lv = sub_label[v];
                    if (lu == 0) {
                        a_uv = (lv == 0) ? sp.a_aa : sp.a_ab;
                    } else {
                        a_uv = (lv == 0) ? sp.a_ba : sp.a_bb;
                    }
                } else if (in_active_set[u]) {
                    const int c = orig_to_other[pi.assignment(v)];
                    a_uv = (sub_label[u] == 0) ? sp.a_ac[c] : sp.a_bc[c];
                } else {
                    const int c = orig_to_other[pi.assignment(u)];
                    a_uv = (sub_label[v] == 0) ? sp.a_ca[c] : sp.a_cb[c];
                }

                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const std::size_t flat =
                            ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                        const double h = h_base[flat] + a_uv;
                        const double w = state.omega(u, v, l, t);
                        const double z = state.z(u, v, l, t, Y);
                        ll += z * h - 0.5 * w * h * h;
                    }
                }
            }
        }
        return ll;
    };

    auto active_aug_loglik_merged = [&](const detail::MergedBlockParams& mp) -> double {
        double ll = 0.0;
        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                double a_uv = 0.0;
                if (in_active_set[u] && in_active_set[v]) {
                    a_uv = mp.a_gg;
                } else if (in_active_set[u]) {
                    a_uv = mp.a_gc[orig_to_other[pi.assignment(v)]];
                } else {
                    a_uv = mp.a_cg[orig_to_other[pi.assignment(u)]];
                }

                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const std::size_t flat =
                            ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                        const double h = h_base[flat] + a_uv;
                        const double w = state.omega(u, v, l, t);
                        const double z = state.z(u, v, l, t, Y);
                        ll += z * h - 0.5 * w * h * h;
                    }
                }
            }
        }
        return ll;
    };

    // Preserve the current split allocation for merge moves; randomize only split moves.
    std::vector<int> orig_split_label(N, -1);
    if (!is_split) {
        orig_split_label[i1] = 0;
        orig_split_label[i2] = 1;
        for (int m : S_nodes) {
            orig_split_label[m] = (pi.assignment(m) == g1_orig) ? 0 : 1;
        }
    }

    std::vector<int> launch_label(N, -1);
    launch_label[i1] = 0;
    launch_label[i2] = 1;
    for (int m : S_nodes) {
        launch_label[m] = is_split
            ? ((unif(rng) < 0.5) ? 0 : 1)
            : orig_split_label[m];
    }

    detail::SplitBlockParams sp;
    sp.a_ac.assign(K_other, mu_A);
    sp.a_bc.assign(K_other, mu_A);
    sp.a_ca.assign(K_other, mu_A);
    sp.a_cb.assign(K_other, mu_A);

    detail::MergedBlockParams mp;
    mp.a_gc.assign(K_other, mu_A);
    mp.a_cg.assign(K_other, mu_A);

    // Run R_RGSM intermediate restricted Gibbs scans from the launch state
    for (int scan = 0; scan < n_rgsm_scans; ++scan) {
        gibbs_split_blocks(launch_label, sp, true);
        gibbs_split_allocations(launch_label, sp, launch_label, true);
    }

    if (is_split) {
        // Current state is merged (g1_orig == g2_orig); propose split into (a, b)
        mp.a_gg = blocks(g1_orig, g1_orig);
        for (int c = 0; c < K_other; ++c) {
            const int g_c = other_orig_ids[c];
            mp.a_gc[c] = blocks(g1_orig, g_c);
            mp.a_cg[c] = blocks(g_c, g1_orig);
        }

        // Final restricted Gibbs scan produces proposed split state and log q(split | merged)
        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(launch_label, sp, true);
        log_q_split += gibbs_split_allocations(launch_label, sp, launch_label, true);

        // Reverse transition log q(merged | split) evaluates current mp under merged Gibbs conditional
        const double log_q_merge = gibbs_merged_blocks(mp, false);

        // Build proposed partition
        int n_a = 0;
        int n_b = 0;
        for (int u = 0; u < N; ++u) {
            if (in_active_set[u]) {
                if (launch_label[u] == 0) {
                    ++n_a;
                } else {
                    ++n_b;
                }
            }
        }
        std::vector<int> prop_sizes;
        prop_sizes.reserve(K_other + 2);
        for (int c = 0; c < K_other; ++c) {
            prop_sizes.push_back(pi.cluster_size(other_orig_ids[c]));
        }
        prop_sizes.push_back(n_a);
        prop_sizes.push_back(n_b);

        const double log_eppf_diff =
            partitions::GnedinPartition::log_eppf_from_sizes(N, prop_sizes, pi.gamma()) - pi.log_eppf();

        double log_prior_A_split = blocks.entry_log_prior(sp.a_aa) + blocks.entry_log_prior(sp.a_ab)
                                   + blocks.entry_log_prior(sp.a_ba) + blocks.entry_log_prior(sp.a_bb);
        double log_prior_A_merged = blocks.entry_log_prior(mp.a_gg);
        for (int c = 0; c < K_other; ++c) {
            log_prior_A_split += blocks.entry_log_prior(sp.a_ac[c]) + blocks.entry_log_prior(sp.a_bc[c])
                                 + blocks.entry_log_prior(sp.a_ca[c]) + blocks.entry_log_prior(sp.a_cb[c]);
            log_prior_A_merged += blocks.entry_log_prior(mp.a_gc[c]) + blocks.entry_log_prior(mp.a_cg[c]);
        }

        const double log_lik_diff = active_aug_loglik_split(launch_label, sp) - active_aug_loglik_merged(mp);

        double log_alpha = log_lik_diff + log_eppf_diff + (log_prior_A_split - log_prior_A_merged)
                           + (log_q_merge - log_q_split);

        if (extra_log_prior_diff) {
            std::vector<int> prop_z(N);
            for (int u = 0; u < N; ++u) {
                if (!in_active_set[u]) {
                    prop_z[u] = orig_to_other[pi.assignment(u)];
                } else {
                    prop_z[u] = (launch_label[u] == 0) ? K_other : (K_other + 1);
                }
            }
            partitions::GnedinPartition pi_prop(N, pi.gamma(), prop_z);
            log_alpha += extra_log_prior_diff(pi_prop, pi);
        }

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        // Accepted: commit split partition, block matrix, and predictor H
        const int new_K = K_other + 2;
        std::vector<int> new_z(N);
        for (int u = 0; u < N; ++u) {
            if (!in_active_set[u]) {
                new_z[u] = orig_to_other[pi.assignment(u)];
            } else {
                new_z[u] = (launch_label[u] == 0) ? K_other : (K_other + 1);
            }
        }

        std::vector<double> new_A(static_cast<std::size_t>(new_K) * new_K, mu_A);
        for (int r = 0; r < K_other; ++r) {
            for (int c = 0; c < K_other; ++c) {
                new_A[static_cast<std::size_t>(r) * new_K + c] =
                    blocks(other_orig_ids[r], other_orig_ids[c]);
            }
            new_A[static_cast<std::size_t>(r) * new_K + K_other] = sp.a_ca[r];
            new_A[static_cast<std::size_t>(r) * new_K + (K_other + 1)] = sp.a_cb[r];
        }
        for (int c = 0; c < K_other; ++c) {
            new_A[static_cast<std::size_t>(K_other) * new_K + c] = sp.a_ac[c];
            new_A[static_cast<std::size_t>(K_other + 1) * new_K + c] = sp.a_bc[c];
        }
        new_A[static_cast<std::size_t>(K_other) * new_K + K_other] = sp.a_aa;
        new_A[static_cast<std::size_t>(K_other) * new_K + (K_other + 1)] = sp.a_ab;
        new_A[static_cast<std::size_t>(K_other + 1) * new_K + K_other] = sp.a_ba;
        new_A[static_cast<std::size_t>(K_other + 1) * new_K + (K_other + 1)] = sp.a_bb;

        pi.set_assignments(new_z);
        blocks.set_matrix(new_K, std::move(new_A));

        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                const double a_uv = blocks(pi.assignment(u), pi.assignment(v));
                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const std::size_t flat =
                            ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                        state.H(u, v, l, t) = h_base[flat] + a_uv;
                    }
                }
            }
        }
        return true;
    } else {
        // Current state is split (g1_orig != g2_orig); propose merge into single cluster g
        sp.a_aa = blocks(g1_orig, g1_orig);
        sp.a_ab = blocks(g1_orig, g2_orig);
        sp.a_ba = blocks(g2_orig, g1_orig);
        sp.a_bb = blocks(g2_orig, g2_orig);
        for (int c = 0; c < K_other; ++c) {
            const int g_c = other_orig_ids[c];
            sp.a_ac[c] = blocks(g1_orig, g_c);
            sp.a_bc[c] = blocks(g2_orig, g_c);
            sp.a_ca[c] = blocks(g_c, g1_orig);
            sp.a_cb[c] = blocks(g_c, g2_orig);
        }

        // Forward transition log q(merged | split) draws merged block parameters
        const double log_q_merge = gibbs_merged_blocks(mp, true);

        // Reverse transition log q(split | merged) evaluates current split state from launch state
        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(launch_label, sp, false);
        log_q_split += gibbs_split_allocations(launch_label, sp, orig_split_label, false);

        // Build proposed merged partition
        std::vector<int> prop_sizes;
        prop_sizes.reserve(K_other + 1);
        for (int c = 0; c < K_other; ++c) {
            prop_sizes.push_back(pi.cluster_size(other_orig_ids[c]));
        }
        prop_sizes.push_back(static_cast<int>(S_nodes.size()) + 2);

        const double log_eppf_diff =
            partitions::GnedinPartition::log_eppf_from_sizes(N, prop_sizes, pi.gamma()) - pi.log_eppf();

        double log_prior_A_split = blocks.entry_log_prior(sp.a_aa) + blocks.entry_log_prior(sp.a_ab)
                                   + blocks.entry_log_prior(sp.a_ba) + blocks.entry_log_prior(sp.a_bb);
        double log_prior_A_merged = blocks.entry_log_prior(mp.a_gg);
        for (int c = 0; c < K_other; ++c) {
            log_prior_A_split += blocks.entry_log_prior(sp.a_ac[c]) + blocks.entry_log_prior(sp.a_bc[c])
                                 + blocks.entry_log_prior(sp.a_ca[c]) + blocks.entry_log_prior(sp.a_cb[c]);
            log_prior_A_merged += blocks.entry_log_prior(mp.a_gc[c]) + blocks.entry_log_prior(mp.a_cg[c]);
        }

        const double log_lik_diff =
            active_aug_loglik_merged(mp) - active_aug_loglik_split(orig_split_label, sp);

        double log_alpha = log_lik_diff + log_eppf_diff + (log_prior_A_merged - log_prior_A_split)
                           + (log_q_split - log_q_merge);

        if (extra_log_prior_diff) {
            std::vector<int> prop_z(N);
            for (int u = 0; u < N; ++u) {
                prop_z[u] = in_active_set[u] ? K_other : orig_to_other[pi.assignment(u)];
            }
            partitions::GnedinPartition pi_prop(N, pi.gamma(), prop_z);
            log_alpha += extra_log_prior_diff(pi_prop, pi);
        }

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        // Accepted: commit merged partition, block matrix, and predictor H
        const int new_K = K_other + 1;
        std::vector<int> new_z(N);
        for (int u = 0; u < N; ++u) {
            new_z[u] = in_active_set[u] ? K_other : orig_to_other[pi.assignment(u)];
        }

        std::vector<double> new_A(static_cast<std::size_t>(new_K) * new_K, mu_A);
        for (int r = 0; r < K_other; ++r) {
            for (int c = 0; c < K_other; ++c) {
                new_A[static_cast<std::size_t>(r) * new_K + c] =
                    blocks(other_orig_ids[r], other_orig_ids[c]);
            }
            new_A[static_cast<std::size_t>(r) * new_K + K_other] = mp.a_cg[r];
        }
        for (int c = 0; c < K_other; ++c) {
            new_A[static_cast<std::size_t>(K_other) * new_K + c] = mp.a_gc[c];
        }
        new_A[static_cast<std::size_t>(K_other) * new_K + K_other] = mp.a_gg;

        pi.set_assignments(new_z);
        blocks.set_matrix(new_K, std::move(new_A));

        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                const double a_uv = blocks(pi.assignment(u), pi.assignment(v));
                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const std::size_t flat =
                            ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                        state.H(u, v, l, t) = h_base[flat] + a_uv;
                    }
                }
            }
        }
        return true;
    }
}

/**
 * @brief Posterior draws container for the Static Log-Linear NB DC-SBM (Chapter 3, Algorithm 1).
 */
struct StaticDCSBMTrace {
    std::vector<std::vector<int>> partitions;
    std::vector<int> K_trace;
    std::vector<double> mu0_trace;
    std::vector<std::vector<double>> a_out_trace;
    std::vector<std::vector<double>> a_in_trace;
    std::vector<std::vector<double>> A_trace;
    std::vector<double> r_trace;
    std::vector<double> log_lik_trace;
    std::size_t rgsm_accepted = 0;
    std::size_t rgsm_attempted = 0;
};

/**
 * @brief Partially Collapsed Hybrid Pólya–Gamma + CRT Data-Augmented MCMC Sampler
 * for the Static NB DC-SBM (Chapter 3, Algorithm 1, Eqs. 3.7–3.17)
 * with initial continuous warm-up in K = 1.
 */
class StaticDCSBMSampler {
public:
    explicit StaticDCSBMSampler(const data::NetworkTensor& Y_input,
                                double gamma = 0.5,
                                double sigma_a = 1.0,
                                double m0 = 0.0,
                                double sigma_mu0 = 5.0,
                                double sigma_A = 2.0,
                                double a_r = 1.0,
                                double b_r = 1.0,
                                double initial_r = 1.0,
                                PartitionMoveConfig move_cfg = {},
                                std::uint64_t seed = 42)
        : Y_((Y_input.L() == 1 && Y_input.T() == 1) ? Y_input : Y_input.project_IJ()),
          pi_(Y_.N(), gamma),
          intercept_(1, 1, /*t_start=*/0, m0, sigma_mu0, /*sigma_alpha=*/1.0, /*sigma_delta=*/1.0),
          degrees_(Y_.N(), 1, sigma_a, /*per_layer=*/false),
          blocks_(1, /*mu_A=*/0.0, sigma_A),
          state_(Y_.N(), 1, 1, a_r, b_r, initial_r, /*t_start=*/0),
          move_cfg_(move_cfg),
          rng_(seed) {
        if (move_cfg_.m_aux < 1 || move_cfg_.n_rgsm_scans < 1) {
            throw std::invalid_argument("PartitionMoveConfig requires m_aux >= 1 and n_rgsm_scans >= 1");
        }
        rebuild_predictor();
    }

    int N() const noexcept { return Y_.N(); }
    int K() const noexcept { return pi_.K(); }
    double mu0() const noexcept { return intercept_.mu0(); }
    double r() const noexcept { return state_.r(); }

    const partitions::GnedinPartition& partition() const noexcept { return pi_; }
    const predictors::InterceptEffect& intercept() const noexcept { return intercept_; }
    const predictors::DegreeEffect& degrees() const noexcept { return degrees_; }
    const predictors::BlockEffect& blocks() const noexcept { return blocks_; }
    const AugmentationState& state() const noexcept { return state_; }

    void rebuild_predictor() {
        state_.reset_predictor(0.0);
        intercept_.add_to_predictor(state_);
        degrees_.add_to_predictor(state_);
        blocks_.add_to_predictor(pi_, state_);
    }

    void set_initial_partition(const std::vector<int>& assignments) {
        pi_.set_assignments(assignments);
        blocks_ = predictors::BlockEffect(pi_.K(), /*mu_A=*/0.0, blocks_.sigma_A());
        rebuild_predictor();
    }

    /**
     * @brief Updates continuous parameters (Omega, mu_0, A, a_out, a_in, L, r) holding the
     * current partition fixed (used during initial K = 1 warm-up).
     */
    void step_continuous_only() {
        step_pg_and_linear_params();
        state_.sample_crt_and_dispersion(Y_, rng_);
    }

    /**
     * @brief Executes one full Gibbs iteration matching Chapter 3, Algorithm 1:
     * (1) PG weights, (2) mu_0, (3) A, (4) constrained a_out & a_in,
     * (5) Neal 8 + RGSM partition updates, (6) marginalize Omega and sample L & r.
     * @return true if the global RGSM proposal was accepted.
     */
    bool step() {
        step_pg_and_linear_params();
        neal8_sweep(Y_, pi_, blocks_, state_, move_cfg_.m_aux, rng_);
        bool accepted = false;
        if (move_cfg_.do_split_merge) {
            accepted = rgsm_split_merge_move(Y_, pi_, blocks_, state_, move_cfg_.n_rgsm_scans, rng_);
        }
        state_.sample_crt_and_dispersion(Y_, rng_);
        return accepted;
    }

    /**
     * @brief Runs the full MCMC chain with an initial continuous warm-up in K = 1
     * so global intercept and degree propensities stabilize before partition moves begin.
     */
    StaticDCSBMTrace run(int n_samples, int burn_in = 1000, int thin = 1) {
        if (n_samples < 1 || burn_in < 0 || thin < 1) {
            throw std::invalid_argument("run() requires n_samples >= 1, burn_in >= 0, and thin >= 1");
        }

        // Phase 1: Continuous warm-up (up to 50 iterations) before moving the partition
        const int n_continuous_warmup = std::min(50, burn_in / 4);
        for (int w = 0; w < n_continuous_warmup; ++w) {
            step_continuous_only();
        }

        StaticDCSBMTrace trace;

        // Phase 2: Remaining burn-in with full partition updates
        const int remaining_burn_in = burn_in - n_continuous_warmup;
        for (int b = 0; b < remaining_burn_in; ++b) {
            if (step()) {
                ++trace.rgsm_accepted;
            }
            if (move_cfg_.do_split_merge) {
                ++trace.rgsm_attempted;
            }
        }

        // Phase 3: Posterior sampling
        trace.partitions.reserve(n_samples);
        trace.K_trace.reserve(n_samples);
        trace.mu0_trace.reserve(n_samples);
        trace.a_out_trace.reserve(n_samples);
        trace.a_in_trace.reserve(n_samples);
        trace.A_trace.reserve(n_samples);
        trace.r_trace.reserve(n_samples);
        trace.log_lik_trace.reserve(n_samples);

        const int total_post_steps = n_samples * thin;
        for (int s = 0; s < total_post_steps; ++s) {
            if (step()) {
                ++trace.rgsm_accepted;
            }
            if (move_cfg_.do_split_merge) {
                ++trace.rgsm_attempted;
            }

            if ((s + 1) % thin == 0) {
                trace.partitions.push_back(pi_.assignments());
                trace.K_trace.push_back(pi_.K());
                trace.mu0_trace.push_back(intercept_.mu0());
                trace.a_out_trace.push_back(degrees_.raw_out());
                trace.a_in_trace.push_back(degrees_.raw_in());
                trace.A_trace.push_back(blocks_.raw_matrix());
                trace.r_trace.push_back(state_.r());
                trace.log_lik_trace.push_back(state_.log_likelihood(Y_));
            }
        }

        return trace;
    }

private:
    void step_pg_and_linear_params() {
        state_.sample_polya_gamma(Y_, rng_);
        intercept_.update(Y_, state_, rng_);
        blocks_.update(Y_, pi_, state_, rng_);
        degrees_.update(Y_, state_, rng_);
    }

    data::NetworkTensor Y_;
    partitions::GnedinPartition pi_;
    predictors::InterceptEffect intercept_;
    predictors::DegreeEffect degrees_;
    predictors::BlockEffect blocks_;
    AugmentationState state_;
    PartitionMoveConfig move_cfg_;
    std::mt19937_64 rng_;
};

}  // namespace cdbn::inference