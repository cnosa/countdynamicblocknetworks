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

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/math/numerics.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/block_effect.hpp"
#include "cdbn/predictors/degree_effect.hpp"
#include "cdbn/predictors/intercept_effect.hpp"
#include "cdbn/predictors/joint_structural_updater.hpp"
    

namespace cdbn::inference {

using Neal8PenaltyFn = std::function<double(int, int)>;
using SplitMergePenaltyDiffFn =
    std::function<double(const partitions::GnedinPartition&, const partitions::GnedinPartition&)>;

struct PartitionMoveConfig {
    int m_aux = 3;
    int n_rgsm_scans = 5;
    int n_cont_substeps = 5;
    bool do_split_merge = true;
    bool fix_partitions = false;
};

/**
 * @brief Exact reversible single-node Gibbs reallocation sweep (Neal Algorithm 8)
 * with zero-sum-preserving auxiliary block states so existing dyads' predictors
 * remain completely invariant when a node opens or vacates a cluster.
 */
template <typename RNG>
inline void neal8_sweep(const data::NetworkTensor& Y,
                        partitions::GnedinPartition& pi,
                        predictors::BlockEffect& blocks,
                        AugmentationState& state,
                        int m_aux,
                        RNG& rng,
                        const Neal8PenaltyFn& extra_log_prior = nullptr,
                        predictors::InterceptEffect* /*intercept*/ = nullptr) {
    const int N = pi.N();
    if (pi.K() != blocks.K() || state.N() != N) {
        throw std::invalid_argument("Dimension mismatch in neal8_sweep");
    }
    const int M = std::max(1, m_aux);

    const double sigma_A = blocks.sigma_A();
    std::normal_distribution<double> prior_A_dist(0.0, sigma_A);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    for (int i = 0; i < N; ++i) {
        const int g_old = pi.assignment(i);

        // 1. Subtract node i's incident block contributions from state.H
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

        const int K_before = blocks.K();
        std::vector<double> old_out_saved;
        std::vector<double> old_in_saved;
        const double old_self_saved = blocks(g_old, g_old);
        old_out_saved.reserve(K_before - 1);
        old_in_saved.reserve(K_before - 1);
        for (int g = 0; g < K_before; ++g) {
            if (g != g_old) {
                old_out_saved.push_back(blocks(g_old, g));
                old_in_saved.push_back(blocks(g, g_old));
            }
        }

        // 2. Remove node i from partition
        const partitions::RemoveResult rem = pi.remove_node(i);
        if (rem.cluster_removed) {
            for (int u = 0; u < N; ++u) {
                if (u == i) {
                    continue;
                }
                const int gu = pi.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (v == i || u == v) {
                        continue;
                    }
                    const double a_uv = blocks(gu, pi.assignment(v));
                    for (int l = 0; l < state.L(); ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            state.H(u, v, l, t) -= a_uv;
                        }
                    }
                }
            }

            blocks.on_cluster_removed(rem);

            for (int u = 0; u < N; ++u) {
                if (u == i) {
                    continue;
                }
                const int gu = pi.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (v == i || u == v) {
                        continue;
                    }
                    const double a_uv = blocks(gu, pi.assignment(v));
                    for (int l = 0; l < state.L(); ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            state.H(u, v, l, t) += a_uv;
                        }
                    }
                }
            }
        }

        const int K_rem = blocks.K();

        // 3. Draw M auxiliary block parameter vectors (Neal Alg. 8: reuse vacated state at slot 0)
        std::vector<std::vector<double>> aux_out(M, std::vector<double>(K_rem, 0.0));
        std::vector<std::vector<double>> aux_in(M, std::vector<double>(K_rem, 0.0));
        std::vector<double> aux_self(M, 0.0);

        int start_m = 0;
        if (rem.cluster_removed) {
            aux_out[0] = std::move(old_out_saved);
            aux_in[0] = std::move(old_in_saved);
            aux_self[0] = old_self_saved;
            start_m = 1;
        }
        for (int m = start_m; m < M; ++m) {
            for (int g = 0; g < K_rem; ++g) {
                aux_out[m][g] = prior_A_dist(rng);
                aux_in[m][g] = prior_A_dist(rng);
            }
            aux_self[m] = prior_A_dist(rng);
        }

        // 4. Evaluate exact Polya-Gamma log-weights for K_rem existing + M auxiliary candidates
        const int n_candidates = K_rem + M;
        std::vector<double> log_weights(n_candidates, -std::numeric_limits<double>::infinity());

        const double exist_factor = static_cast<double>(N - 1 - K_rem) + pi.gamma();
        const double new_prior_weight =
            static_cast<double>(K_rem) * (static_cast<double>(K_rem) - pi.gamma()) /
            static_cast<double>(M);

        for (int cand = 0; cand < n_candidates; ++cand) {
            double w_prior = 0.0;
            if (cand < K_rem) {
                w_prior = static_cast<double>(pi.cluster_size(cand) + 1) * exist_factor;
            } else {
                w_prior = new_prior_weight;
            }
            if (w_prior <= 0.0) {
                continue;
            }

            double ll = 0.0;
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

                        ll += (z_ij * h_ij - 0.5 * w_ij * h_ij * h_ij)
                              + (z_ji * h_ji - 0.5 * w_ji * h_ji * h_ji);
                    }
                }
            }

            double lp = std::log(w_prior) + ll;
            if (extra_log_prior) {
                const int target_cluster = (cand < K_rem) ? cand : K_rem;
                lp += extra_log_prior(i, target_cluster);
            }
            log_weights[cand] = lp;
        }

        const double max_lw = *std::max_element(log_weights.begin(), log_weights.end());
        double sum_exp = 0.0;
        for (double lw : log_weights) {
            sum_exp += std::exp(lw - max_lw);
        }
        const double target = unif(rng) * sum_exp;
        double cum = 0.0;
        int chosen = 0;
        for (int cand = 0; cand < n_candidates; ++cand) {
            cum += std::exp(log_weights[cand] - max_lw);
            if (target <= cum) {
                chosen = cand;
                break;
            }
        }

        // 5. Commit assignment and update state.H
        if (chosen < K_rem) {
            pi.assign_node(i, chosen);
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int g_j = pi.assignment(j);
                const double a_ij = blocks(chosen, g_j);
                const double a_ji = blocks(g_j, chosen);
                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        state.H(i, j, l, t) += a_ij;
                        state.H(j, i, l, t) += a_ji;
                    }
                }
            }
        } else {
            const int m_idx = chosen - K_rem;
            for (int u = 0; u < N; ++u) {
                if (u == i) {
                    continue;
                }
                const int gu = pi.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (v == i || u == v) {
                        continue;
                    }
                    const double a_uv = blocks(gu, pi.assignment(v));
                    for (int l = 0; l < state.L(); ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            state.H(u, v, l, t) -= a_uv;
                        }
                    }
                }
            }

            pi.assign_node(i, K_rem);
            blocks.on_cluster_added(aux_out[m_idx], aux_in[m_idx], aux_self[m_idx]);
            blocks.add_to_predictor(pi, state);
        }
    }
}

namespace detail {

struct SplitBlockParams {
    double a_aa = 0.0;
    double a_ab = 0.0;
    double a_ba = 0.0;
    double a_bb = 0.0;
    std::vector<double> a_ac;
    std::vector<double> a_bc;
    std::vector<double> a_ca;
    std::vector<double> a_cb;
};

struct MergedBlockParams {
    double a_gg = 0.0;
    std::vector<double> a_gc;
    std::vector<double> a_cg;
};

inline double gaussian_log_pdf(double x, double mean, double var) noexcept {
    const double diff = x - mean;
    return -0.5 * (math::LOG_TWO_PI + std::log(var) + (diff * diff) / var);
}

/**
 * @brief Exact sampling and hyperplane log-density evaluation for independent
 * Gaussian variables x_i ~ N(mu_i, v_i) conditioned on sum_i x_i = target_sum.
 * If d == 1, x_0 = target_sum deterministically with log-density 0.0.
 */
template <typename RNG>
inline double sample_and_eval_sum_constrained_gaussian(const std::vector<double>& means,
                                                       const std::vector<double>& vars,
                                                       double target_sum,
                                                       std::vector<double>& x,
                                                       bool do_sample,
                                                       RNG& rng) {
    const std::size_t d = means.size();
    if (d == 0) {
        return 0.0;
    }
    if (d == 1) {
        if (do_sample) {
            x[0] = target_sum;
        }
        return 0.0;
    }

    double sum_mu = 0.0;
    double sum_var = 0.0;
    for (std::size_t idx = 0; idx < d; ++idx) {
        sum_mu += means[idx];
        sum_var += vars[idx];
    }

    if (do_sample) {
        std::normal_distribution<double> std_norm(0.0, 1.0);
        double z_sum = 0.0;
        for (std::size_t idx = 0; idx < d; ++idx) {
            x[idx] = means[idx] + std::sqrt(vars[idx]) * std_norm(rng);
            z_sum += x[idx];
        }
        const double correction = (z_sum - target_sum) / sum_var;
        for (std::size_t idx = 0; idx < d; ++idx) {
            x[idx] -= vars[idx] * correction;
        }
    }

    double log_joint = 0.0;
    for (std::size_t idx = 0; idx < d; ++idx) {
        log_joint += gaussian_log_pdf(x[idx], means[idx], vars[idx]);
    }
    const double log_marginal_sum = gaussian_log_pdf(target_sum, sum_mu, sum_var);
    return log_joint - log_marginal_sum;
}

}  // namespace detail

/**
 * @brief Exact Zero-Sum-Preserving Restricted Gibbs Split-Merge (RGSM) move.
 * Both split and merge block vectors are drawn from their exact Gaussian
 * posterior conditioned on the linear hyperplane sum_i x_i = target_active_sum,
 * incorporating full diagonal likelihood information in both directions.
 */
template <typename RNG>
inline bool rgsm_split_merge_move(const data::NetworkTensor& Y,
                                  partitions::GnedinPartition& pi,
                                  predictors::BlockEffect& blocks,
                                  AugmentationState& state,
                                  int n_rgsm_scans,
                                  RNG& rng,
                                  const SplitMergePenaltyDiffFn& extra_log_prior_diff = nullptr,
                                  predictors::InterceptEffect* /*intercept*/ = nullptr) {
    const int N = pi.N();
    if (N < 2 || pi.K() != blocks.K() || state.N() != N) {
        return false;
    }

    std::uniform_int_distribution<int> node_dist(0, N - 1);
    const int i1 = node_dist(rng);
    int i2 = node_dist(rng);
    while (i2 == i1) {
        i2 = node_dist(rng);
    }

    const int g1_orig = pi.assignment(i1);
    const int g2_orig = pi.assignment(i2);
    const bool is_split = (g1_orig == g2_orig);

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
            if (u == v) {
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

    double other_sum = 0.0;
    for (int r = 0; r < K_other; ++r) {
        for (int c = 0; c < K_other; ++c) {
            other_sum += blocks(other_orig_ids[r], other_orig_ids[c]);
        }
    }
    const double target_active_sum = -other_sum;

    const double sigma_A = blocks.sigma_A();
    const double var_A = sigma_A * sigma_A;
    const double inv_var_A = blocks.inv_sigma_A_sq();
    const double log_2pi_var_A = math::LOG_TWO_PI + 2.0 * std::log(sigma_A);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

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

        const std::size_t dim = static_cast<std::size_t>(4 + 4 * K_other);
        std::vector<double> means(dim);
        std::vector<double> vars(dim);
        std::vector<double> x(dim);

        auto set_comp = [&](std::size_t idx, double w_val, double r_val, double cur_val) {
            const double pv = 1.0 / (inv_var_A + w_val);
            vars[idx] = pv;
            means[idx] = pv * r_val;
            x[idx] = cur_val;
        };

        set_comp(0, s_w[0][0], s_r[0][0], sp.a_aa);
        set_comp(1, s_w[0][1], s_r[0][1], sp.a_ab);
        set_comp(2, s_w[1][0], s_r[1][0], sp.a_ba);
        set_comp(3, s_w[1][1], s_r[1][1], sp.a_bb);
        for (int c = 0; c < K_other; ++c) {
            const std::size_t base = static_cast<std::size_t>(4 + 4 * c);
            set_comp(base + 0, w_ac[c], r_ac[c], sp.a_ac[c]);
            set_comp(base + 1, w_bc[c], r_bc[c], sp.a_bc[c]);
            set_comp(base + 2, w_ca[c], r_ca[c], sp.a_ca[c]);
            set_comp(base + 3, w_cb[c], r_cb[c], sp.a_cb[c]);
        }

        const double log_q = detail::sample_and_eval_sum_constrained_gaussian(
            means, vars, target_active_sum, x, do_sample, rng);

        if (do_sample) {
            sp.a_aa = x[0];
            sp.a_ab = x[1];
            sp.a_ba = x[2];
            sp.a_bb = x[3];
            for (int c = 0; c < K_other; ++c) {
                const std::size_t base = static_cast<std::size_t>(4 + 4 * c);
                sp.a_ac[c] = x[base + 0];
                sp.a_bc[c] = x[base + 1];
                sp.a_ca[c] = x[base + 2];
                sp.a_cb[c] = x[base + 3];
            }
        }
        return log_q;
    };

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

        const std::size_t dim = static_cast<std::size_t>(1 + 2 * K_other);
        std::vector<double> means(dim);
        std::vector<double> vars(dim);
        std::vector<double> x(dim);

        auto set_comp = [&](std::size_t idx, double w_val, double r_val, double cur_val) {
            const double pv = 1.0 / (inv_var_A + w_val);
            vars[idx] = pv;
            means[idx] = pv * r_val;
            x[idx] = cur_val;
        };

        set_comp(0, s_w_gg, s_r_gg, mp.a_gg);
        for (int c = 0; c < K_other; ++c) {
            const std::size_t base = static_cast<std::size_t>(1 + 2 * c);
            set_comp(base + 0, w_gc[c], r_gc[c], mp.a_gc[c]);
            set_comp(base + 1, w_cg[c], r_cg[c], mp.a_cg[c]);
        }

        const double log_q = detail::sample_and_eval_sum_constrained_gaussian(
            means, vars, target_active_sum, x, do_sample, rng);

        if (do_sample) {
            mp.a_gg = x[0];
            for (int c = 0; c < K_other; ++c) {
                const std::size_t base = static_cast<std::size_t>(1 + 2 * c);
                mp.a_gc[c] = x[base + 0];
                mp.a_cg[c] = x[base + 1];
            }
        }
        return log_q;
    };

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

    auto build_split_matrix = [&](const detail::SplitBlockParams& sp) -> std::vector<double> {
        const int new_K = K_other + 2;
        std::vector<double> mat(static_cast<std::size_t>(new_K) * new_K, 0.0);
        for (int r = 0; r < K_other; ++r) {
            for (int c = 0; c < K_other; ++c) {
                mat[static_cast<std::size_t>(r) * new_K + c] =
                    blocks(other_orig_ids[r], other_orig_ids[c]);
            }
            mat[static_cast<std::size_t>(r) * new_K + K_other] = sp.a_ca[r];
            mat[static_cast<std::size_t>(r) * new_K + (K_other + 1)] = sp.a_cb[r];
        }
        for (int c = 0; c < K_other; ++c) {
            mat[static_cast<std::size_t>(K_other) * new_K + c] = sp.a_ac[c];
            mat[static_cast<std::size_t>(K_other + 1) * new_K + c] = sp.a_bc[c];
        }
        mat[static_cast<std::size_t>(K_other) * new_K + K_other] = sp.a_aa;
        mat[static_cast<std::size_t>(K_other) * new_K + (K_other + 1)] = sp.a_ab;
        mat[static_cast<std::size_t>(K_other + 1) * new_K + K_other] = sp.a_ba;
        mat[static_cast<std::size_t>(K_other + 1) * new_K + (K_other + 1)] = sp.a_bb;
        return mat;
    };

    auto build_merged_matrix = [&](const detail::MergedBlockParams& mp) -> std::vector<double> {
        const int new_K = K_other + 1;
        std::vector<double> mat(static_cast<std::size_t>(new_K) * new_K, 0.0);
        if (new_K <= 1) {
            return mat;
        }
        for (int r = 0; r < K_other; ++r) {
            for (int c = 0; c < K_other; ++c) {
                mat[static_cast<std::size_t>(r) * new_K + c] =
                    blocks(other_orig_ids[r], other_orig_ids[c]);
            }
            mat[static_cast<std::size_t>(r) * new_K + K_other] = mp.a_cg[r];
        }
        for (int c = 0; c < K_other; ++c) {
            mat[static_cast<std::size_t>(K_other) * new_K + c] = mp.a_gc[c];
        }
        mat[static_cast<std::size_t>(K_other) * new_K + K_other] = mp.a_gg;
        return mat;
    };

    auto singular_matrix_log_prior = [&](int K_mat, const std::vector<double>& mat) -> double {
        if (K_mat <= 1) {
            return 0.0;
        }
        const int dof = K_mat * K_mat - 1;
        double quad = 0.0;
        for (double v : mat) {
            quad += v * v;
        }
        return -0.5 * static_cast<double>(dof) * log_2pi_var_A - 0.5 * quad * inv_var_A;
    };

    auto full_aug_loglik = [&](int K_mat,
                               const std::vector<double>& mat,
                               const std::vector<int>& z_assign) -> double {
        double ll = 0.0;
        for (int u = 0; u < N; ++u) {
            const int gu = z_assign[u];
            for (int v = 0; v < N; ++v) {
                if (u == v) {
                    continue;
                }
                const double a_uv = mat[static_cast<std::size_t>(gu) * K_mat + z_assign[v]];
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

    std::vector<int> orig_split_label(N, -1);
    if (!is_split) {
        orig_split_label[i1] = 0;
        orig_split_label[i2] = 1;
        for (int m : S_nodes) {
            orig_split_label[m] = (pi.assignment(m) == g1_orig) ? 0 : 1;
        }
    }

    // Sequentially-Allocated Launch State
    std::vector<int> launch_label(N, -1);
    launch_label[i1] = 0;
    launch_label[i2] = 1;

    if (!S_nodes.empty()) {
        std::vector<int> perm_S = S_nodes;
        std::shuffle(perm_S.begin(), perm_S.end(), rng);

        std::vector<int> placed = {i1, i2};
        placed.reserve(S_nodes.size() + 2);

        double seq_w[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        double seq_r[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
        std::vector<double> seq_w_out[2] = {
            std::vector<double>(K_other, 0.0), std::vector<double>(K_other, 0.0)};
        std::vector<double> seq_r_out[2] = {
            std::vector<double>(K_other, 0.0), std::vector<double>(K_other, 0.0)};
        std::vector<double> seq_w_in[2] = {
            std::vector<double>(K_other, 0.0), std::vector<double>(K_other, 0.0)};
        std::vector<double> seq_r_in[2] = {
            std::vector<double>(K_other, 0.0), std::vector<double>(K_other, 0.0)};

        auto add_dyad_stats = [&](int u, int v, double& w_acc, double& r_acc) {
            for (int l = 0; l < state.L(); ++l) {
                for (int t = state.t_start(); t < state.T(); ++t) {
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    const std::size_t flat =
                        ((static_cast<std::size_t>(u) * N + v) * state.L() + l) * state.T() + t;
                    w_acc += w;
                    r_acc += z - w * h_base[flat];
                }
            }
        };

        add_dyad_stats(i1, i2, seq_w[0][1], seq_r[0][1]);
        add_dyad_stats(i2, i1, seq_w[1][0], seq_r[1][0]);
        for (int v = 0; v < N; ++v) {
            if (in_active_set[v]) {
                continue;
            }
            const int c = orig_to_other[pi.assignment(v)];
            add_dyad_stats(i1, v, seq_w_out[0][c], seq_r_out[0][c]);
            add_dyad_stats(v, i1, seq_w_in[0][c], seq_r_in[0][c]);
            add_dyad_stats(i2, v, seq_w_out[1][c], seq_r_out[1][c]);
            add_dyad_stats(v, i2, seq_w_in[1][c], seq_r_in[1][c]);
        }

        auto marginal_gauss_loglik = [&](double w_sum, double r_sum) -> double {
            return -0.5 * std::log(1.0 + var_A * w_sum)
                   + 0.5 * (r_sum * r_sum) / (inv_var_A + w_sum);
        };

        int count_sub[2] = {1, 1};
        for (int m : perm_S) {
            double dw_to[2] = {0.0, 0.0};
            double dr_to[2] = {0.0, 0.0};
            double dw_from[2] = {0.0, 0.0};
            double dr_from[2] = {0.0, 0.0};
            for (int p : placed) {
                const int lp = launch_label[p];
                add_dyad_stats(m, p, dw_to[lp], dr_to[lp]);
                add_dyad_stats(p, m, dw_from[lp], dr_from[lp]);
            }

            std::vector<double> dw_c_out(K_other, 0.0), dr_c_out(K_other, 0.0);
            std::vector<double> dw_c_in(K_other, 0.0), dr_c_in(K_other, 0.0);
            for (int v = 0; v < N; ++v) {
                if (in_active_set[v]) {
                    continue;
                }
                const int c = orig_to_other[pi.assignment(v)];
                add_dyad_stats(m, v, dw_c_out[c], dr_c_out[c]);
                add_dyad_stats(v, m, dw_c_in[c], dr_c_in[c]);
            }

            double lp_cand[2] = {0.0, 0.0};
            for (int cand = 0; cand < 2; ++cand) {
                double val = std::log(static_cast<double>(count_sub[cand]));
                for (int b_to = 0; b_to < 2; ++b_to) {
                    const double w_tot = seq_w[cand][b_to] + dw_to[b_to];
                    const double r_tot = seq_r[cand][b_to] + dr_to[b_to];
                    val += marginal_gauss_loglik(w_tot, r_tot)
                           - marginal_gauss_loglik(seq_w[cand][b_to], seq_r[cand][b_to]);
                }
                for (int b_from = 0; b_from < 2; ++b_from) {
                    const double w_tot = seq_w[b_from][cand] + dw_from[b_from];
                    const double r_tot = seq_r[b_from][cand] + dr_from[b_from];
                    val += marginal_gauss_loglik(w_tot, r_tot)
                           - marginal_gauss_loglik(seq_w[b_from][cand], seq_r[b_from][cand]);
                }
                for (int c = 0; c < K_other; ++c) {
                    val += marginal_gauss_loglik(seq_w_out[cand][c] + dw_c_out[c],
                                                 seq_r_out[cand][c] + dr_c_out[c])
                           - marginal_gauss_loglik(seq_w_out[cand][c], seq_r_out[cand][c]);
                    val += marginal_gauss_loglik(seq_w_in[cand][c] + dw_c_in[c],
                                                 seq_r_in[cand][c] + dr_c_in[c])
                           - marginal_gauss_loglik(seq_w_in[cand][c], seq_r_in[cand][c]);
                }
                lp_cand[cand] = val;
            }

            const double max_lp = std::max(lp_cand[0], lp_cand[1]);
            const double p0 = std::exp(lp_cand[0] - max_lp);
            const double p1 = std::exp(lp_cand[1] - max_lp);
            const int chosen = (unif(rng) < (p0 / (p0 + p1))) ? 0 : 1;

            launch_label[m] = chosen;
            ++count_sub[chosen];
            for (int b = 0; b < 2; ++b) {
                seq_w[chosen][b] += dw_to[b];
                seq_r[chosen][b] += dr_to[b];
                seq_w[b][chosen] += dw_from[b];
                seq_r[b][chosen] += dr_from[b];
            }
            for (int c = 0; c < K_other; ++c) {
                seq_w_out[chosen][c] += dw_c_out[c];
                seq_r_out[chosen][c] += dr_c_out[c];
                seq_w_in[chosen][c] += dw_c_in[c];
                seq_r_in[chosen][c] += dr_c_in[c];
            }
            placed.push_back(m);
        }
    }

    detail::SplitBlockParams sp;
    sp.a_ac.assign(K_other, 0.0);
    sp.a_bc.assign(K_other, 0.0);
    sp.a_ca.assign(K_other, 0.0);
    sp.a_cb.assign(K_other, 0.0);

    detail::MergedBlockParams mp;
    mp.a_gc.assign(K_other, 0.0);
    mp.a_cg.assign(K_other, 0.0);

    for (int scan = 0; scan < n_rgsm_scans; ++scan) {
        gibbs_split_blocks(launch_label, sp, true);
        gibbs_split_allocations(launch_label, sp, launch_label, true);
    }

    if (is_split) {
        mp.a_gg = blocks(g1_orig, g1_orig);
        for (int c = 0; c < K_other; ++c) {
            const int g_c = other_orig_ids[c];
            mp.a_gc[c] = blocks(g1_orig, g_c);
            mp.a_cg[c] = blocks(g_c, g1_orig);
        }

        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(launch_label, sp, true);
        log_q_split += gibbs_split_allocations(launch_label, sp, launch_label, true);

        const double log_q_merge = gibbs_merged_blocks(mp, false);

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

        const int new_K = K_other + 2;
        std::vector<int> new_z(N);
        for (int u = 0; u < N; ++u) {
            if (!in_active_set[u]) {
                new_z[u] = orig_to_other[pi.assignment(u)];
            } else {
                new_z[u] = (launch_label[u] == 0) ? K_other : (K_other + 1);
            }
        }

        std::vector<double> new_A = build_split_matrix(sp);

        const double log_prior_A_diff =
            singular_matrix_log_prior(new_K, new_A) - blocks.log_prior();
        const double log_lik_diff =
            full_aug_loglik(new_K, new_A, new_z) -
            full_aug_loglik(K_orig, blocks.raw_matrix(), pi.assignments());

        double log_alpha = log_lik_diff + log_eppf_diff + log_prior_A_diff
                           + (log_q_merge - log_q_split);

        if (extra_log_prior_diff) {
            partitions::GnedinPartition pi_prop(N, pi.gamma(), new_z);
            log_alpha += extra_log_prior_diff(pi_prop, pi);
        }

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        pi.set_assignments(new_z);
        blocks.set_matrix(new_K, std::move(new_A));

        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v) {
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

        const double log_q_merge = gibbs_merged_blocks(mp, true);

        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(launch_label, sp, false);
        log_q_split += gibbs_split_allocations(launch_label, sp, orig_split_label, false);

        std::vector<int> prop_sizes;
        prop_sizes.reserve(K_other + 1);
        for (int c = 0; c < K_other; ++c) {
            prop_sizes.push_back(pi.cluster_size(other_orig_ids[c]));
        }
        prop_sizes.push_back(static_cast<int>(S_nodes.size()) + 2);

        const double log_eppf_diff =
            partitions::GnedinPartition::log_eppf_from_sizes(N, prop_sizes, pi.gamma()) - pi.log_eppf();

        const int new_K = K_other + 1;
        std::vector<int> new_z(N);
        for (int u = 0; u < N; ++u) {
            new_z[u] = in_active_set[u] ? K_other : orig_to_other[pi.assignment(u)];
        }

        std::vector<double> new_A = build_merged_matrix(mp);

        const double log_prior_A_diff =
            singular_matrix_log_prior(new_K, new_A) - blocks.log_prior();
        const double log_lik_diff =
            full_aug_loglik(new_K, new_A, new_z) -
            full_aug_loglik(K_orig, blocks.raw_matrix(), pi.assignments());

        double log_alpha = log_lik_diff + log_eppf_diff + log_prior_A_diff
                           + (log_q_split - log_q_merge);

        if (extra_log_prior_diff) {
            partitions::GnedinPartition pi_prop(N, pi.gamma(), new_z);
            log_alpha += extra_log_prior_diff(pi_prop, pi);
        }

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        pi.set_assignments(new_z);
        blocks.set_matrix(new_K, std::move(new_A));

        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v) {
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
    double inverse_temperature() const noexcept { return state_.beta(); }

    const partitions::GnedinPartition& partition() const noexcept { return pi_; }
    const predictors::InterceptEffect& intercept() const noexcept { return intercept_; }
    const predictors::DegreeEffect& degrees() const noexcept { return degrees_; }
    const predictors::BlockEffect& blocks() const noexcept { return blocks_; }
    const AugmentationState& state() const noexcept { return state_; }

    void set_inverse_temperature(double beta) {
        state_.set_beta(beta);
    }

    double exact_nb_log_likelihood() const {
        return state_.log_likelihood(Y_);
    }

    void swap_state_with(StaticDCSBMSampler& other) {
        std::swap(pi_, other.pi_);
        std::swap(intercept_, other.intercept_);
        std::swap(degrees_, other.degrees_);
        std::swap(blocks_, other.blocks_);
        std::swap(state_.raw_omega(), other.state_.raw_omega());
        std::swap(state_.raw_crt(), other.state_.raw_crt());
        const double r_this = state_.r();
        state_.set_r(other.state_.r());
        other.state_.set_r(r_this);
        rebuild_predictor();
        other.rebuild_predictor();
    }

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

    void step_continuous_only() {
        const int n_sub = std::max(1, move_cfg_.n_cont_substeps);
        for (int s = 0; s < n_sub; ++s) {
            step_pg_and_linear_params();
            rebuild_predictor();
            state_.sample_crt_and_dispersion(Y_, rng_);
            state_.sample_r_marginal_mh(Y_, rng_, 0.25);
        }
    }

    bool step() {
        step_pg_and_linear_params();
        bool accepted = false;
        if (!move_cfg_.fix_partitions) {
            neal8_sweep(Y_, pi_, blocks_, state_, move_cfg_.m_aux, rng_, nullptr, &intercept_);
            if (move_cfg_.do_split_merge) {
                accepted = rgsm_split_merge_move(
                    Y_, pi_, blocks_, state_, move_cfg_.n_rgsm_scans, rng_, nullptr, &intercept_);
            }
        }
        const int n_sub = std::max(1, move_cfg_.n_cont_substeps);
        for (int s = 0; s < n_sub; ++s) {
            if (s > 0) {
                step_pg_and_linear_params();
            }
            rebuild_predictor();
            state_.sample_crt_and_dispersion(Y_, rng_);
            state_.sample_r_marginal_mh(Y_, rng_, 0.25);
        }
        return accepted;
    }

    StaticDCSBMTrace run(int n_samples, int burn_in = 1000, int thin = 1) {
        if (n_samples < 1 || burn_in < 0 || thin < 1) {
            throw std::invalid_argument("run() requires n_samples >= 1, burn_in >= 0, and thin >= 1");
        }

        const int n_continuous_warmup = std::min(50, burn_in / 4);
        for (int w = 0; w < n_continuous_warmup; ++w) {
            step_continuous_only();
        }

        StaticDCSBMTrace trace;

        const int remaining_burn_in = burn_in - n_continuous_warmup;
        for (int b = 0; b < remaining_burn_in; ++b) {
            if (step()) {
                ++trace.rgsm_accepted;
            }
            if (!move_cfg_.fix_partitions && move_cfg_.do_split_merge) {
                ++trace.rgsm_attempted;
            }
        }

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
            if (!move_cfg_.fix_partitions && move_cfg_.do_split_merge) {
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
        predictors::update_joint_structural_block(
            Y_, state_, rng_, &intercept_, &degrees_, &pi_, &blocks_, nullptr);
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

struct ParallelTemperingTrace {
    StaticDCSBMTrace cold_trace;
    std::vector<double> betas;
    std::vector<std::size_t> swap_accepted;
    std::vector<std::size_t> swap_attempted;
};

class StaticParallelTemperingSampler {
public:
    StaticParallelTemperingSampler(const data::NetworkTensor& Y_input,
                                   int n_chains = 12,
                                   double beta_min = 0.02,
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
          rng_(seed) {
        if (n_chains < 2) {
            throw std::invalid_argument("StaticParallelTemperingSampler requires n_chains >= 2");
        }
        if (beta_min <= 0.0 || beta_min >= 1.0 || !std::isfinite(beta_min)) {
            throw std::invalid_argument("beta_min must be in (0, 1)");
        }

        betas_.resize(n_chains);
        chains_.reserve(n_chains);
        for (int c = 0; c < n_chains; ++c) {
            const double frac = static_cast<double>(c) / static_cast<double>(n_chains - 1);
            betas_[c] = std::pow(beta_min, frac);
            chains_.emplace_back(
                Y_, gamma, sigma_a, m0, sigma_mu0, sigma_A, a_r, b_r, initial_r,
                move_cfg, seed + static_cast<std::uint64_t>(c) * 10007ULL);
            chains_.back().set_inverse_temperature(betas_[c]);
        }
    }

    int n_chains() const noexcept { return static_cast<int>(chains_.size()); }
    const std::vector<double>& betas() const noexcept { return betas_; }

    void set_initial_partition(const std::vector<int>& assignments) {
        for (auto& chain : chains_) {
            chain.set_initial_partition(assignments);
        }
    }

    void set_chain_initial_partition(int chain_idx, const std::vector<int>& assignments) {
        if (chain_idx < 0 || chain_idx >= static_cast<int>(chains_.size())) {
            throw std::out_of_range("chain_idx out of range");
        }
        chains_[chain_idx].set_initial_partition(assignments);
    }

    ParallelTemperingTrace run(int n_samples, int burn_in = 1000, int thin = 1, int swap_every = 2) {
        if (n_samples < 1 || burn_in < 0 || thin < 1 || swap_every < 1) {
            throw std::invalid_argument("Invalid run parameters in StaticParallelTemperingSampler");
        }

        const int C = static_cast<int>(chains_.size());
        ParallelTemperingTrace out;
        out.betas = betas_;
        out.swap_accepted.assign(C - 1, 0);
        out.swap_attempted.assign(C - 1, 0);

        const int n_continuous_warmup = std::min(50, burn_in / 4);
        for (int w = 0; w < n_continuous_warmup; ++w) {
            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1)
            #endif
            for (int c = 0; c < C; ++c) {
                chains_[c].step_continuous_only();
            }
        }

        out.cold_trace.partitions.reserve(n_samples);
        out.cold_trace.K_trace.reserve(n_samples);
        out.cold_trace.mu0_trace.reserve(n_samples);
        out.cold_trace.a_out_trace.reserve(n_samples);
        out.cold_trace.a_in_trace.reserve(n_samples);
        out.cold_trace.A_trace.reserve(n_samples);
        out.cold_trace.r_trace.reserve(n_samples);
        out.cold_trace.log_lik_trace.reserve(n_samples);

        std::uniform_real_distribution<double> unif(0.0, 1.0);

        const int remaining_steps = (burn_in - n_continuous_warmup) + n_samples * thin;
        const int post_start = burn_in - n_continuous_warmup;
        int parity = 0;

        for (int iter = 0; iter < remaining_steps; ++iter) {
            std::vector<char> step_acc(C, 0);
            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1)
            #endif
            for (int c = 0; c < C; ++c) {
                step_acc[c] = chains_[c].step() ? 1 : 0;
            }
            if (step_acc[0]) {
                ++out.cold_trace.rgsm_accepted;
            }
            ++out.cold_trace.rgsm_attempted;

            if ((iter + 1) % swap_every == 0) {
                std::vector<double> lls(C, 0.0);
                #ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 1)
                #endif
                for (int c = 0; c < C; ++c) {
                    lls[c] = chains_[c].exact_nb_log_likelihood();
                }

                for (int c = parity; c + 1 < C; c += 2) {
                    const double log_alpha = (betas_[c] - betas_[c + 1]) * (lls[c + 1] - lls[c]);
                    ++out.swap_attempted[c];
                    if (std::log(unif(rng_)) < log_alpha) {
                        chains_[c].swap_state_with(chains_[c + 1]);
                        ++out.swap_accepted[c];
                    }
                }
                parity = 1 - parity;
            }

            if (iter >= post_start && ((iter - post_start + 1) % thin == 0)) {
                out.cold_trace.partitions.push_back(chains_[0].partition().assignments());
                out.cold_trace.K_trace.push_back(chains_[0].K());
                out.cold_trace.mu0_trace.push_back(chains_[0].mu0());
                out.cold_trace.a_out_trace.push_back(chains_[0].degrees().raw_out());
                out.cold_trace.a_in_trace.push_back(chains_[0].degrees().raw_in());
                out.cold_trace.A_trace.push_back(chains_[0].blocks().raw_matrix());
                out.cold_trace.r_trace.push_back(chains_[0].r());
                out.cold_trace.log_lik_trace.push_back(chains_[0].exact_nb_log_likelihood());
            }
        }
        return out;
    }

private:
    data::NetworkTensor Y_;
    std::vector<double> betas_;
    std::vector<StaticDCSBMSampler> chains_;
    std::mt19937_64 rng_;
};

}  // namespace cdbn::inference