#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
#include "cdbn/inference/partition_moves.hpp"
#include "cdbn/math/numerics.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/degree_effect.hpp"
#include "cdbn/predictors/grid_block_effect.hpp"
#include "cdbn/predictors/joint_structural_updater.hpp"

namespace cdbn::inference {

namespace detail {

inline double singular_zero_sum_log_prior(int K_mat,
                                          const std::vector<double>& mat,
                                          double log_2pi_var_A,
                                          double inv_var_A) noexcept {
    if (K_mat <= 1) {
        return 0.0;
    }
    const int dof = K_mat * K_mat - 1;
    double quad = 0.0;
    const double* ptr = mat.data();
    const std::size_t n = mat.size();
    for (std::size_t idx = 0; idx < n; ++idx) {
        quad += ptr[idx] * ptr[idx];
    }
    return -0.5 * static_cast<double>(dof) * log_2pi_var_A - 0.5 * quad * inv_var_A;
}

inline void center_flat_matrix(std::vector<double>& mat) noexcept {
    const std::size_t n = mat.size();
    if (n <= 1) {
        if (n == 1) {
            mat[0] = 0.0;
        }
        return;
    }
    double sum = 0.0;
    double* ptr = mat.data();
    for (std::size_t idx = 0; idx < n; ++idx) {
        sum += ptr[idx];
    }
    const double mean = sum / static_cast<double>(n);
    for (std::size_t idx = 0; idx < n; ++idx) {
        ptr[idx] -= mean;
    }
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/**
 * @brief Reusable per-thread workspace eliminating heap allocations inside
 * the inner MCMC loops over N nodes and T/L slices.
 */
struct PartitionUpdateWorkspace {
    std::vector<partitions::ReducedContingencyTable> cont_tables;
    std::vector<double> old_out;
    std::vector<double> old_in;
    std::vector<double> old_self;
    std::vector<double> aux_out;
    std::vector<double> aux_in;
    std::vector<double> aux_self;
    std::vector<double> sum_w_blk;
    std::vector<double> sum_res_blk;
    std::vector<double> sum_w_out_i;
    std::vector<double> sum_res_out_i;
    std::vector<double> sum_w_in_i;
    std::vector<double> sum_res_in_i;
    std::vector<double> log_weights;
    std::vector<double> h_base;
    std::vector<int> other_orig_ids;
    std::vector<int> orig_to_other;
    std::vector<int> S_nodes;
    std::vector<uint8_t> in_active_set;
    std::vector<int> orig_sub_label;
    std::vector<int> launch_label;
    std::vector<int> new_z;
    std::vector<int> prop_sizes;
    std::vector<detail::SplitBlockParams> sp_vec;
    std::vector<detail::SplitBlockParams> orig_sp_vec;
    std::vector<detail::MergedBlockParams> mp_vec;
    std::vector<std::vector<double>> curr_mats;
    std::vector<std::vector<double>> new_mats;
    std::vector<double> w_tmp_1;
    std::vector<double> r_tmp_1;
    std::vector<double> w_tmp_2;
    std::vector<double> r_tmp_2;
    std::vector<double> w_tmp_3;
    std::vector<double> r_tmp_3;
    std::vector<double> w_tmp_4;
    std::vector<double> r_tmp_4;
};

inline PartitionUpdateWorkspace& thread_workspace() {
    thread_local PartitionUpdateWorkspace ws;
    return ws;
}

}  // namespace detail

/**
 * @brief General hybrid partition updater for any grid partition p_idx in {0, ..., P-1}
 * sharing one or more (l, t) slices, supporting both Neal's Algorithm 8 and Jain-Neal RGSM
 * tilted by arbitrary CPP Variation of Information penalties (Sections 4.1-4.3 & 5.3),
 * strictly preserving the zero-sum constraint sum_{g,k} A^{(l,t)}_{g,k} = 0.
 *
 * Optimized O(N * n_slices + K^2 * n_slices) sufficient-statistic evaluation for both
 * existing and auxiliary clusters, with zero inner-loop heap allocations.
 */
template <typename RNG>
inline bool update_grid_partition(
    const data::NetworkTensor& Y,
    predictors::GridBlockEffect& grid_blocks,
    int p_idx,
    const std::vector<std::pair<int, int>>& governed_slices,
    AugmentationState& state,
    const PartitionMoveConfig& move_cfg,
    RNG& rng,
    const std::vector<const partitions::GnedinPartition*>& cpp_neighbors,
    const std::vector<double>& cpp_strengths) {
    if (governed_slices.empty()) {
        return false;
    }

    auto& pi = grid_blocks.partition(p_idx);
    const int N = pi.N();
    const int n_slices = static_cast<int>(governed_slices.size());
    const int m_aux = move_cfg.m_aux;
    const double sigma_A = grid_blocks.sigma_A();
    const double inv_var_A = 1.0 / (sigma_A * sigma_A);
    const double log_2pi_var_A = math::LOG_TWO_PI + 2.0 * std::log(sigma_A);

    for (int s = 0; s < n_slices; ++s) {
        if (grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second).K() != pi.K()) {
            throw std::logic_error("Dimension mismatch between partition and slice_block");
        }
    }

    auto& ws = detail::thread_workspace();
    std::normal_distribution<double> prior_A(0.0, sigma_A);
    std::normal_distribution<double> std_norm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // -------------------------------------------------------------------------
    // Part A: Neal's Algorithm 8 sweep across nodes i = 0, ..., N-1
    //         O(N * n_slices) sufficient stats -> O(K * n_slices) existing cluster eval
    // -------------------------------------------------------------------------
    for (int i = 0; i < N; ++i) {
        const int g_old = pi.assignment(i);
        const bool was_singleton = (pi.cluster_size(g_old) == 1);
        const int K_before = pi.K();

        ws.cont_tables.clear();
        ws.cont_tables.reserve(cpp_neighbors.size());
        for (const auto* nbr : cpp_neighbors) {
            ws.cont_tables.emplace_back(pi, *nbr, i);
        }

        // Subtract ONLY node i's row and column from state.H across governed slices
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int g_j = pi.assignment(j);
            for (int s = 0; s < n_slices; ++s) {
                const int l = governed_slices[s].first;
                const int t = governed_slices[s].second;
                const auto& A_s = grid_blocks.slice_block(l, t);
                state.H(i, j, l, t) -= A_s(g_old, g_j);
                state.H(j, i, l, t) -= A_s(g_j, g_old);
            }
        }

        // Cache block rows/columns for node i across all governed slices if singleton
        if (was_singleton) {
            const std::size_t sk_before = static_cast<std::size_t>(n_slices) * K_before;
            ws.old_out.assign(sk_before, 0.0);
            ws.old_in.assign(sk_before, 0.0);
            ws.old_self.assign(n_slices, 0.0);

            for (int s = 0; s < n_slices; ++s) {
                const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
                const std::size_t s_off = static_cast<std::size_t>(s) * K_before;
                for (int g = 0; g < K_before; ++g) {
                    ws.old_out[s_off + g] = A_s(g_old, g);
                    ws.old_in[s_off + g] = A_s(g, g_old);
                }
                ws.old_self[s] = A_s(g_old, g_old);
            }

            // Removing a singleton alters K and re-centers A_s; subtract remaining pairs first
            for (int u = 0; u < N; ++u) {
                if (u == i) {
                    continue;
                }
                const int gu = pi.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (v == i || u == v) {
                        continue;
                    }
                    const int gv = pi.assignment(v);
                    for (int s = 0; s < n_slices; ++s) {
                        const int l = governed_slices[s].first;
                        const int t = governed_slices[s].second;
                        state.H(u, v, l, t) -= grid_blocks.slice_block(l, t)(gu, gv);
                    }
                }
            }
        }

        const partitions::RemoveResult rem = pi.remove_node(i);
        for (int s = 0; s < n_slices; ++s) {
            grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second)
                .on_cluster_removed(rem);
        }

        if (was_singleton) {
            for (int u = 0; u < N; ++u) {
                if (u == i) {
                    continue;
                }
                const int gu = pi.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (v == i || u == v) {
                        continue;
                    }
                    const int gv = pi.assignment(v);
                    for (int s = 0; s < n_slices; ++s) {
                        const int l = governed_slices[s].first;
                        const int t = governed_slices[s].second;
                        state.H(u, v, l, t) += grid_blocks.slice_block(l, t)(gu, gv);
                    }
                }
            }
        }

        const int K_rem = pi.K();
        const int n_candidates = K_rem + m_aux;

        // Flat auxiliary empty clusters: [m * n_slices * K_rem + s * K_rem + g]
        const std::size_t aux_stride_m = static_cast<std::size_t>(n_slices) * K_rem;
        ws.aux_out.assign(static_cast<std::size_t>(m_aux) * aux_stride_m, 0.0);
        ws.aux_in.assign(static_cast<std::size_t>(m_aux) * aux_stride_m, 0.0);
        ws.aux_self.assign(static_cast<std::size_t>(m_aux) * n_slices, 0.0);

        for (int m = 0; m < m_aux; ++m) {
            const std::size_t m_off = static_cast<std::size_t>(m) * aux_stride_m;
            for (int s = 0; s < n_slices; ++s) {
                const std::size_t ms_off = m_off + static_cast<std::size_t>(s) * K_rem;
                if (m == 0 && was_singleton) {
                    const std::size_t s_old_off = static_cast<std::size_t>(s) * K_before;
                    for (int r_new = 0; r_new < K_rem; ++r_new) {
                        const int r_old = (rem.cluster_removed && r_new == rem.old_cluster)
                            ? rem.swapped_from
                            : r_new;
                        ws.aux_out[ms_off + r_new] = ws.old_out[s_old_off + r_old];
                        ws.aux_in[ms_off + r_new] = ws.old_in[s_old_off + r_old];
                    }
                    ws.aux_self[static_cast<std::size_t>(m) * n_slices + s] = ws.old_self[s];
                } else {
                    for (int g = 0; g < K_rem; ++g) {
                        ws.aux_out[ms_off + g] = prior_A(rng);
                        ws.aux_in[ms_off + g] = prior_A(rng);
                    }
                    ws.aux_self[static_cast<std::size_t>(m) * n_slices + s] = prior_A(rng);
                }
            }
        }

        // Always compute O(N * n_slices) sufficient statistics for node i's incident edges!
        // Since h_ij(cand) = h0_ij + A_s(cand, gj), the log-likelihood as a function of a = A_s(cand, g) is:
        //   sum_{j: gj=g} [ z_ij*(h0_ij + a) - 0.5*w_ij*(h0_ij + a)^2 ]
        // = const + a * sum_res_out_i[s, g] - 0.5 * a^2 * sum_w_out_i[s, g].
        // This reduces existing cluster evaluation from O(N * K * S) to O(K * S)!
        ws.sum_w_out_i.assign(aux_stride_m, 0.0);
        ws.sum_res_out_i.assign(aux_stride_m, 0.0);
        ws.sum_w_in_i.assign(aux_stride_m, 0.0);
        ws.sum_res_in_i.assign(aux_stride_m, 0.0);

        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int gj = pi.assignment(j);
            for (int s = 0; s < n_slices; ++s) {
                const int l = governed_slices[s].first;
                const int t = governed_slices[s].second;
                const std::size_t idx_sg = static_cast<std::size_t>(s) * K_rem + gj;

                const double w_ij = state.omega(i, j, l, t);
                const double z_ij = state.z(i, j, l, t, Y);
                const double h0_ij = state.H(i, j, l, t);
                ws.sum_w_out_i[idx_sg] += w_ij;
                ws.sum_res_out_i[idx_sg] += (z_ij - w_ij * h0_ij);

                const double w_ji = state.omega(j, i, l, t);
                const double z_ji = state.z(j, i, l, t, Y);
                const double h0_ji = state.H(j, i, l, t);
                ws.sum_w_in_i[idx_sg] += w_ji;
                ws.sum_res_in_i[idx_sg] += (z_ji - w_ji * h0_ji);
            }
        }

        // Precompute O(N^2 * n_slices) non-i totals only when m_aux > 0
        std::vector<double> total_w_non_i(n_slices, 0.0);
        std::vector<double> total_res_non_i(n_slices, 0.0);
        if (m_aux > 0) {
            for (int u = 0; u < N; ++u) {
                if (u == i) {
                    continue;
                }
                for (int v = 0; v < N; ++v) {
                    if (v == i || u == v) {
                        continue;
                    }
                    for (int s = 0; s < n_slices; ++s) {
                        const int l = governed_slices[s].first;
                        const int t = governed_slices[s].second;
                        const double w_uv = state.omega(u, v, l, t);
                        const double z_uv = state.z(u, v, l, t, Y);
                        const double h_uv = state.H(u, v, l, t);
                        total_w_non_i[s] += w_uv;
                        total_res_non_i[s] += (z_uv - w_uv * h_uv);
                    }
                }
            }
        }

        ws.log_weights = pi.neal8_log_prior_weights(m_aux);
        for (int cand = 0; cand < n_candidates; ++cand) {
            double log_lik = 0.0;
            if (cand < K_rem) {
                // O(K_rem * n_slices) exact evaluation using sufficient statistics!
                for (int s = 0; s < n_slices; ++s) {
                    const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
                    const std::size_t s_off = static_cast<std::size_t>(s) * K_rem;
                    for (int g = 0; g < K_rem; ++g) {
                        const std::size_t idx_sg = s_off + g;
                        const double a_out = A_s(cand, g);
                        const double a_in = A_s(g, cand);
                        log_lik += a_out * ws.sum_res_out_i[idx_sg]
                                   - 0.5 * a_out * a_out * ws.sum_w_out_i[idx_sg];
                        log_lik += a_in * ws.sum_res_in_i[idx_sg]
                                   - 0.5 * a_in * a_in * ws.sum_w_in_i[idx_sg];
                    }
                }
            } else {
                // O(K_rem * n_slices) exact evaluation using precomputed non-i totals
                const int m_idx = cand - K_rem;
                const int K_cand = K_rem + 1;
                const double inv_K2 = 1.0 / static_cast<double>(K_cand * K_cand);
                const std::size_t m_off = static_cast<std::size_t>(m_idx) * aux_stride_m;

                for (int s = 0; s < n_slices; ++s) {
                    const std::size_t ms_off = m_off + static_cast<std::size_t>(s) * K_rem;
                    const std::size_t s_off = static_cast<std::size_t>(s) * K_rem;
                    double sum_cand = ws.aux_self[static_cast<std::size_t>(m_idx) * n_slices + s];
                    for (int g = 0; g < K_rem; ++g) {
                        sum_cand += ws.aux_out[ms_off + g] + ws.aux_in[ms_off + g];
                    }
                    const double shift = sum_cand * inv_K2;

                    for (int g = 0; g < K_rem; ++g) {
                        const std::size_t idx_sg = s_off + g;
                        const double da_out = ws.aux_out[ms_off + g] - shift;
                        const double da_in = ws.aux_in[ms_off + g] - shift;

                        log_lik += da_out * ws.sum_res_out_i[idx_sg]
                                   - 0.5 * da_out * da_out * ws.sum_w_out_i[idx_sg];
                        log_lik += da_in * ws.sum_res_in_i[idx_sg]
                                   - 0.5 * da_in * da_in * ws.sum_w_in_i[idx_sg];
                    }

                    log_lik += -shift * total_res_non_i[s] - 0.5 * shift * shift * total_w_non_i[s];
                }
            }

            // Incremental CPP penalty -sum_m psi_m * delta_d_VI
            double cpp_tilt = 0.0;
            for (std::size_t c_idx = 0; c_idx < cpp_neighbors.size(); ++c_idx) {
                if (cpp_strengths[c_idx] > 0.0) {
                    const int s_ref = cpp_neighbors[c_idx]->assignment(i);
                    cpp_tilt -= cpp_strengths[c_idx]
                                * ws.cont_tables[c_idx].delta_vi_relative_to_new(cand, s_ref);
                }
            }

            ws.log_weights[cand] += log_lik + cpp_tilt;
        }

        const int chosen = math::categorical_sample_from_log_weights(ws.log_weights, rng);
        if (chosen < K_rem) {
            pi.assign_node(i, chosen);
            // Restore ONLY node i's row and column in state.H (O(N * n_slices))
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int g_j = pi.assignment(j);
                for (int s = 0; s < n_slices; ++s) {
                    const int l = governed_slices[s].first;
                    const int t = governed_slices[s].second;
                    const auto& A_s = grid_blocks.slice_block(l, t);
                    state.H(i, j, l, t) += A_s(chosen, g_j);
                    state.H(j, i, l, t) += A_s(g_j, chosen);
                }
            }
        } else {
            const int m_idx = chosen - K_rem;
            const std::size_t m_off = static_cast<std::size_t>(m_idx) * aux_stride_m;
            const int K_cand = K_rem + 1;
            const double inv_K2 = 1.0 / static_cast<double>(K_cand * K_cand);

            pi.assign_node(i, K_rem);
            for (int s = 0; s < n_slices; ++s) {
                const int l = governed_slices[s].first;
                const int t = governed_slices[s].second;
                const std::size_t ms_off = m_off + static_cast<std::size_t>(s) * K_rem;

                const double self_val = ws.aux_self[static_cast<std::size_t>(m_idx) * n_slices + s];
                double sum_cand = self_val;
                for (int g = 0; g < K_rem; ++g) {
                    sum_cand += ws.aux_out[ms_off + g] + ws.aux_in[ms_off + g];
                }
                const double shift = sum_cand * inv_K2;

                // All existing (u != i, v != i) pairs simply shift by -shift!
                if (shift != 0.0) {
                    for (int u = 0; u < N; ++u) {
                        if (u == i) {
                            continue;
                        }
                        for (int v = 0; v < N; ++v) {
                            if (v != i && u != v) {
                                state.H(u, v, l, t) -= shift;
                            }
                        }
                    }
                }

                std::vector<double> slice_out(ws.aux_out.begin() + ms_off,
                                              ws.aux_out.begin() + ms_off + K_rem);
                std::vector<double> slice_in(ws.aux_in.begin() + ms_off,
                                             ws.aux_in.begin() + ms_off + K_rem);
                auto& A_s = grid_blocks.slice_block(l, t);
                A_s.on_cluster_added(slice_out, slice_in, self_val);

                // Restore node i's row and column using the newly centered A_s
                for (int j = 0; j < N; ++j) {
                    if (i == j) {
                        continue;
                    }
                    const int g_j = pi.assignment(j);
                    state.H(i, j, l, t) += A_s(K_rem, g_j);
                    state.H(j, i, l, t) += A_s(g_j, K_rem);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Part B: Multi-slice Jain-Neal RGSM move tilted by CPP penalties
    // -------------------------------------------------------------------------
    if (!move_cfg.do_split_merge || N < 2) {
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
    ws.other_orig_ids.clear();
    ws.orig_to_other.assign(K_orig, -1);
    for (int g = 0; g < K_orig; ++g) {
        if (g != g1_orig && g != g2_orig) {
            ws.orig_to_other[g] = static_cast<int>(ws.other_orig_ids.size());
            ws.other_orig_ids.push_back(g);
        }
    }
    const int K_other = static_cast<int>(ws.other_orig_ids.size());

    ws.S_nodes.clear();
    ws.in_active_set.assign(N, 0);
    ws.in_active_set[i1] = 1;
    ws.in_active_set[i2] = 1;
    for (int m = 0; m < N; ++m) {
        if (m == i1 || m == i2) {
            continue;
        }
        const int gm = pi.assignment(m);
        if (gm == g1_orig || gm == g2_orig) {
            ws.S_nodes.push_back(m);
            ws.in_active_set[m] = 1;
        }
    }

    // Store residual predictor h^{(-A)} ONLY for pairs touching in_active_set!
    ws.h_base.resize(static_cast<std::size_t>(N) * N * n_slices);
    for (int u = 0; u < N; ++u) {
        const bool act_u = (ws.in_active_set[u] != 0);
        const int gu = pi.assignment(u);
        for (int v = 0; v < N; ++v) {
            if (u == v || (!act_u && ws.in_active_set[v] == 0)) {
                continue;
            }
            const int gv = pi.assignment(v);
            for (int s = 0; s < n_slices; ++s) {
                const int l = governed_slices[s].first;
                const int t = governed_slices[s].second;
                const auto& A_s = grid_blocks.slice_block(l, t);
                const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                ws.h_base[flat] = state.H(u, v, l, t) - A_s(gu, gv);
            }
        }
    }

    auto sample_and_logpdf_block = [&](double sum_w, double sum_r, double& val, bool do_sample) -> double {
        const double post_var = 1.0 / (inv_var_A + sum_w);
        const double post_mean = post_var * sum_r;
        if (do_sample) {
            val = post_mean + std::sqrt(post_var) * std_norm(rng);
        }
        return detail::gaussian_log_pdf(val, post_mean, post_var);
    };

    auto gibbs_split_blocks = [&](const std::vector<int>& sub_label,
                                  std::vector<detail::SplitBlockParams>& sp_vec,
                                  bool do_sample) -> double {
        double log_q = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            const int l = governed_slices[s].first;
            const int t = governed_slices[s].second;
            auto& sp = sp_vec[s];

            double s_w[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
            double s_r[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
            ws.w_tmp_1.assign(K_other, 0.0);
            ws.r_tmp_1.assign(K_other, 0.0);
            ws.w_tmp_2.assign(K_other, 0.0);
            ws.r_tmp_2.assign(K_other, 0.0);
            ws.w_tmp_3.assign(K_other, 0.0);
            ws.r_tmp_3.assign(K_other, 0.0);
            ws.w_tmp_4.assign(K_other, 0.0);
            ws.r_tmp_4.assign(K_other, 0.0);

            for (int u = 0; u < N; ++u) {
                const bool act_u = (ws.in_active_set[u] != 0);
                for (int v = 0; v < N; ++v) {
                    if (u == v || (!act_u && ws.in_active_set[v] == 0)) {
                        continue;
                    }
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                    const double rem = z - w * ws.h_base[flat];

                    if (act_u && ws.in_active_set[v] != 0) {
                        s_w[sub_label[u]][sub_label[v]] += w;
                        s_r[sub_label[u]][sub_label[v]] += rem;
                    } else if (act_u) {
                        const int c = ws.orig_to_other[pi.assignment(v)];
                        if (sub_label[u] == 0) {
                            ws.w_tmp_1[c] += w;
                            ws.r_tmp_1[c] += rem;
                        } else {
                            ws.w_tmp_2[c] += w;
                            ws.r_tmp_2[c] += rem;
                        }
                    } else {
                        const int c = ws.orig_to_other[pi.assignment(u)];
                        if (sub_label[v] == 0) {
                            ws.w_tmp_3[c] += w;
                            ws.r_tmp_3[c] += rem;
                        } else {
                            ws.w_tmp_4[c] += w;
                            ws.r_tmp_4[c] += rem;
                        }
                    }
                }
            }

            log_q += sample_and_logpdf_block(s_w[0][0], s_r[0][0], sp.a_aa, do_sample);
            log_q += sample_and_logpdf_block(s_w[0][1], s_r[0][1], sp.a_ab, do_sample);
            log_q += sample_and_logpdf_block(s_w[1][0], s_r[1][0], sp.a_ba, do_sample);
            log_q += sample_and_logpdf_block(s_w[1][1], s_r[1][1], sp.a_bb, do_sample);
            for (int c = 0; c < K_other; ++c) {
                log_q += sample_and_logpdf_block(ws.w_tmp_1[c], ws.r_tmp_1[c], sp.a_ac[c], do_sample);
                log_q += sample_and_logpdf_block(ws.w_tmp_2[c], ws.r_tmp_2[c], sp.a_bc[c], do_sample);
                log_q += sample_and_logpdf_block(ws.w_tmp_3[c], ws.r_tmp_3[c], sp.a_ca[c], do_sample);
                log_q += sample_and_logpdf_block(ws.w_tmp_4[c], ws.r_tmp_4[c], sp.a_cb[c], do_sample);
            }
        }
        return log_q;
    };

    auto gibbs_merged_blocks = [&](std::vector<detail::MergedBlockParams>& mp_vec,
                                   bool do_sample) -> double {
        double log_q = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            const int l = governed_slices[s].first;
            const int t = governed_slices[s].second;
            auto& mp = mp_vec[s];

            double s_w_gg = 0.0, s_r_gg = 0.0;
            ws.w_tmp_1.assign(K_other, 0.0);
            ws.r_tmp_1.assign(K_other, 0.0);
            ws.w_tmp_2.assign(K_other, 0.0);
            ws.r_tmp_2.assign(K_other, 0.0);

            for (int u = 0; u < N; ++u) {
                const bool act_u = (ws.in_active_set[u] != 0);
                for (int v = 0; v < N; ++v) {
                    if (u == v || (!act_u && ws.in_active_set[v] == 0)) {
                        continue;
                    }
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                    const double rem = z - w * ws.h_base[flat];

                    if (act_u && ws.in_active_set[v] != 0) {
                        s_w_gg += w;
                        s_r_gg += rem;
                    } else if (act_u) {
                        const int c = ws.orig_to_other[pi.assignment(v)];
                        ws.w_tmp_1[c] += w;
                        ws.r_tmp_1[c] += rem;
                    } else {
                        const int c = ws.orig_to_other[pi.assignment(u)];
                        ws.w_tmp_2[c] += w;
                        ws.r_tmp_2[c] += rem;
                    }
                }
            }

            log_q += sample_and_logpdf_block(s_w_gg, s_r_gg, mp.a_gg, do_sample);
            for (int c = 0; c < K_other; ++c) {
                log_q += sample_and_logpdf_block(ws.w_tmp_1[c], ws.r_tmp_1[c], mp.a_gc[c], do_sample);
                log_q += sample_and_logpdf_block(ws.w_tmp_2[c], ws.r_tmp_2[c], mp.a_cg[c], do_sample);
            }
        }
        return log_q;
    };

    auto gibbs_split_allocations = [&](std::vector<int>& sub_label,
                                       const std::vector<detail::SplitBlockParams>& sp_vec,
                                       const std::vector<int>& target_labels,
                                       bool do_sample) -> double {
        double log_q = 0.0;
        for (int m : ws.S_nodes) {
            double lp[2] = {0.0, 0.0};
            for (int cand = 0; cand < 2; ++cand) {
                double ll = 0.0;
                for (int v = 0; v < N; ++v) {
                    if (m == v) {
                        continue;
                    }
                    for (int s = 0; s < n_slices; ++s) {
                        const int l = governed_slices[s].first;
                        const int t = governed_slices[s].second;
                        const auto& sp = sp_vec[s];

                        double a_mv = 0.0;
                        double a_vm = 0.0;
                        if (ws.in_active_set[v] != 0) {
                            const int lv = sub_label[v];
                            if (cand == 0) {
                                a_mv = (lv == 0) ? sp.a_aa : sp.a_ab;
                                a_vm = (lv == 0) ? sp.a_aa : sp.a_ba;
                            } else {
                                a_mv = (lv == 0) ? sp.a_ba : sp.a_bb;
                                a_vm = (lv == 0) ? sp.a_ab : sp.a_bb;
                            }
                        } else {
                            const int c = ws.orig_to_other[pi.assignment(v)];
                            a_mv = (cand == 0) ? sp.a_ac[c] : sp.a_bc[c];
                            a_vm = (cand == 0) ? sp.a_ca[c] : sp.a_cb[c];
                        }

                        const std::size_t flat_mv = (static_cast<std::size_t>(m) * N + v) * n_slices + s;
                        const std::size_t flat_vm = (static_cast<std::size_t>(v) * N + m) * n_slices + s;
                        const double h_mv = ws.h_base[flat_mv] + a_mv;
                        const double h_vm = ws.h_base[flat_vm] + a_vm;

                        const double w_mv = state.omega(m, v, l, t);
                        const double z_mv = state.z(m, v, l, t, Y);
                        const double w_vm = state.omega(v, m, l, t);
                        const double z_vm = state.z(v, m, l, t, Y);

                        ll += (z_mv * h_mv - 0.5 * w_mv * h_mv * h_mv)
                              + (z_vm * h_vm - 0.5 * w_vm * h_vm * h_vm);
                    }
                }
                lp[cand] = ll;
            }

            const double max_lp = std::max(lp[0], lp[1]);
            const double p0 = std::exp(lp[0] - max_lp);
            const double p1 = std::exp(lp[1] - max_lp);
            const double prob0 = p0 / (p0 + p1);

            const int chosen = do_sample ? ((unif(rng) < prob0) ? 0 : 1) : target_labels[m];
            sub_label[m] = chosen;
            log_q += (chosen == 0) ? std::log(std::max(1e-300, prob0))
                                   : std::log(std::max(1e-300, 1.0 - prob0));
        }
        return log_q;
    };

    auto build_centered_split_matrix = [&](int s, const detail::SplitBlockParams& sp) {
        const int new_K = K_other + 2;
        const auto& A_old = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
        std::vector<double> mat(static_cast<std::size_t>(new_K) * new_K, 0.0);
        for (int r = 0; r < K_other; ++r) {
            for (int c = 0; c < K_other; ++c) {
                mat[static_cast<std::size_t>(r) * new_K + c] =
                    A_old(ws.other_orig_ids[r], ws.other_orig_ids[c]);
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
        detail::center_flat_matrix(mat);
        return mat;
    };

    auto build_centered_merged_matrix = [&](int s, const detail::MergedBlockParams& mp) {
        const int new_K = K_other + 1;
        std::vector<double> mat(static_cast<std::size_t>(new_K) * new_K, 0.0);
        if (new_K <= 1) {
            return mat;
        }
        const auto& A_old = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
        for (int r = 0; r < K_other; ++r) {
            for (int c = 0; c < K_other; ++c) {
                mat[static_cast<std::size_t>(r) * new_K + c] =
                    A_old(ws.other_orig_ids[r], ws.other_orig_ids[c]);
            }
            mat[static_cast<std::size_t>(r) * new_K + K_other] = mp.a_cg[r];
        }
        for (int c = 0; c < K_other; ++c) {
            mat[static_cast<std::size_t>(K_other) * new_K + c] = mp.a_gc[c];
        }
        mat[static_cast<std::size_t>(K_other) * new_K + K_other] = mp.a_gg;
        detail::center_flat_matrix(mat);
        return mat;
    };

    // Exact log-likelihood difference accounting for centering shift on inactive pairs
    auto rgsm_loglik_diff = [&](int K_prop,
                                const std::vector<std::vector<double>>& prop_mats,
                                const std::vector<int>& z_prop) -> double {
        double ll_diff = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            const int l = governed_slices[s].first;
            const int t = governed_slices[s].second;
            const auto& A_curr = grid_blocks.slice_block(l, t);
            const auto& mat_p = prop_mats[s];

            // Inactive-inactive pairs: A_new(gu', gv') = A_curr(gu, gv) + delta_shift
            const double delta_shift = (K_other > 0)
                ? (mat_p[0] - A_curr(ws.other_orig_ids[0], ws.other_orig_ids[0]))
                : 0.0;

            for (int u = 0; u < N; ++u) {
                const bool act_u = (ws.in_active_set[u] != 0);
                const int gu_c = pi.assignment(u);
                const int gu_p = z_prop[u];
                for (int v = 0; v < N; ++v) {
                    if (u == v) {
                        continue;
                    }
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    const double h_c = state.H(u, v, l, t);
                    double h_p;
                    if (!act_u && ws.in_active_set[v] == 0) {
                        h_p = h_c + delta_shift;
                    } else {
                        const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                        h_p = ws.h_base[flat] + mat_p[static_cast<std::size_t>(gu_p) * K_prop + z_prop[v]];
                    }
                    (void)gu_c;
                    ll_diff += (z * h_p - 0.5 * w * h_p * h_p) - (z * h_c - 0.5 * w * h_c * h_c);
                }
            }
        }
        return ll_diff;
    };

    auto cpp_penalty_diff = [&](const partitions::GnedinPartition& pi_prop) -> double {
        double diff = 0.0;
        for (std::size_t c_idx = 0; c_idx < cpp_neighbors.size(); ++c_idx) {
            if (cpp_strengths[c_idx] > 0.0) {
                const double d_prop = partitions::variation_of_information(pi_prop, *cpp_neighbors[c_idx]);
                const double d_curr = partitions::variation_of_information(pi, *cpp_neighbors[c_idx]);
                diff -= cpp_strengths[c_idx] * (d_prop - d_curr);
            }
        }
        return diff;
    };

    ws.orig_sub_label.assign(N, -1);
    if (!is_split) {
        ws.orig_sub_label[i1] = 0;
        ws.orig_sub_label[i2] = 1;
        for (int m : ws.S_nodes) {
            ws.orig_sub_label[m] = (pi.assignment(m) == g1_orig) ? 0 : 1;
        }
    }

    ws.launch_label.assign(N, -1);
    ws.launch_label[i1] = 0;
    ws.launch_label[i2] = 1;
    for (int m : ws.S_nodes) {
        ws.launch_label[m] = is_split
            ? ((unif(rng) < 0.5) ? 0 : 1)
            : ws.orig_sub_label[m];
    }

    ws.sp_vec.resize(n_slices);
    ws.mp_vec.resize(n_slices);
    for (int s = 0; s < n_slices; ++s) {
        ws.sp_vec[s].a_ac.assign(K_other, 0.0);
        ws.sp_vec[s].a_bc.assign(K_other, 0.0);
        ws.sp_vec[s].a_ca.assign(K_other, 0.0);
        ws.sp_vec[s].a_cb.assign(K_other, 0.0);
        ws.mp_vec[s].a_gc.assign(K_other, 0.0);
        ws.mp_vec[s].a_cg.assign(K_other, 0.0);
    }

    for (int scan = 0; scan < move_cfg.n_rgsm_scans; ++scan) {
        gibbs_split_blocks(ws.launch_label, ws.sp_vec, true);
        gibbs_split_allocations(ws.launch_label, ws.sp_vec, ws.launch_label, true);
    }

    if (is_split) {
        for (int s = 0; s < n_slices; ++s) {
            const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
            ws.mp_vec[s].a_gg = A_s(g1_orig, g1_orig);
            for (int c = 0; c < K_other; ++c) {
                const int g_c = ws.other_orig_ids[c];
                ws.mp_vec[s].a_gc[c] = A_s(g1_orig, g_c);
                ws.mp_vec[s].a_cg[c] = A_s(g_c, g1_orig);
            }
        }

        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(ws.launch_label, ws.sp_vec, true);
        log_q_split += gibbs_split_allocations(ws.launch_label, ws.sp_vec, ws.launch_label, true);
        const double log_q_merge = gibbs_merged_blocks(ws.mp_vec, false);

        int n_a = 0, n_b = 0;
        for (int u = 0; u < N; ++u) {
            if (ws.in_active_set[u] != 0) {
                if (ws.launch_label[u] == 0) {
                    ++n_a;
                } else {
                    ++n_b;
                }
            }
        }
        ws.prop_sizes.clear();
        ws.prop_sizes.reserve(K_other + 2);
        for (int c = 0; c < K_other; ++c) {
            ws.prop_sizes.push_back(pi.cluster_size(ws.other_orig_ids[c]));
        }
        ws.prop_sizes.push_back(n_a);
        ws.prop_sizes.push_back(n_b);

        const double log_eppf_diff =
            partitions::GnedinPartition::log_eppf_from_sizes(N, ws.prop_sizes, pi.gamma()) - pi.log_eppf();

        const int new_K = K_other + 2;
        ws.new_mats.resize(n_slices);
        double log_prior_diff = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            ws.new_mats[s] = build_centered_split_matrix(s, ws.sp_vec[s]);
            const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
            log_prior_diff +=
                detail::singular_zero_sum_log_prior(new_K, ws.new_mats[s], log_2pi_var_A, inv_var_A)
                - A_s.log_prior();
        }

        ws.new_z.resize(N);
        for (int u = 0; u < N; ++u) {
            if (ws.in_active_set[u] == 0) {
                ws.new_z[u] = ws.orig_to_other[pi.assignment(u)];
            } else {
                ws.new_z[u] = (ws.launch_label[u] == 0) ? K_other : (K_other + 1);
            }
        }
        partitions::GnedinPartition pi_prop(N, pi.gamma(), ws.new_z);

        const double log_lik_diff = rgsm_loglik_diff(new_K, ws.new_mats, ws.new_z);
        const double log_alpha = log_lik_diff + log_eppf_diff + log_prior_diff
                                 + cpp_penalty_diff(pi_prop) + (log_q_merge - log_q_split);

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        for (int s = 0; s < n_slices; ++s) {
            const int l = governed_slices[s].first;
            const int t = governed_slices[s].second;
            const auto& A_old = grid_blocks.slice_block(l, t);
            const double delta_shift = (K_other > 0)
                ? (ws.new_mats[s][0] - A_old(ws.other_orig_ids[0], ws.other_orig_ids[0]))
                : 0.0;
            grid_blocks.slice_block(l, t).set_matrix(new_K, std::move(ws.new_mats[s]));
            const auto& A_new = grid_blocks.slice_block(l, t);

            for (int u = 0; u < N; ++u) {
                const bool act_u = (ws.in_active_set[u] != 0);
                for (int v = 0; v < N; ++v) {
                    if (u == v) {
                        continue;
                    }
                    if (!act_u && ws.in_active_set[v] == 0) {
                        state.H(u, v, l, t) += delta_shift;
                    } else {
                        const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                        state.H(u, v, l, t) = ws.h_base[flat] + A_new(pi_prop.assignment(u), pi_prop.assignment(v));
                    }
                }
            }
        }
        pi = std::move(pi_prop);
        return true;
    } else {
        ws.orig_sp_vec.resize(n_slices);
        for (int s = 0; s < n_slices; ++s) {
            const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
            auto& osp = ws.orig_sp_vec[s];
            osp.a_aa = A_s(g1_orig, g1_orig);
            osp.a_ab = A_s(g1_orig, g2_orig);
            osp.a_ba = A_s(g2_orig, g1_orig);
            osp.a_bb = A_s(g2_orig, g2_orig);
            osp.a_ac.resize(K_other);
            osp.a_bc.resize(K_other);
            osp.a_ca.resize(K_other);
            osp.a_cb.resize(K_other);
            for (int c = 0; c < K_other; ++c) {
                const int g_c = ws.other_orig_ids[c];
                osp.a_ac[c] = A_s(g1_orig, g_c);
                osp.a_bc[c] = A_s(g2_orig, g_c);
                osp.a_ca[c] = A_s(g_c, g1_orig);
                osp.a_cb[c] = A_s(g_c, g2_orig);
            }
        }

        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(ws.launch_label, ws.orig_sp_vec, false);
        log_q_split += gibbs_split_allocations(ws.launch_label, ws.orig_sp_vec, ws.orig_sub_label, false);
        const double log_q_merge = gibbs_merged_blocks(ws.mp_vec, true);

        const int n_merged = pi.cluster_size(g1_orig) + pi.cluster_size(g2_orig);
        ws.prop_sizes.clear();
        ws.prop_sizes.reserve(K_other + 1);
        for (int c = 0; c < K_other; ++c) {
            ws.prop_sizes.push_back(pi.cluster_size(ws.other_orig_ids[c]));
        }
        ws.prop_sizes.push_back(n_merged);

        const double log_eppf_diff =
            partitions::GnedinPartition::log_eppf_from_sizes(N, ws.prop_sizes, pi.gamma()) - pi.log_eppf();

        const int new_K = K_other + 1;
        ws.new_mats.resize(n_slices);
        double log_prior_diff = 0.0;
        for (int s = 0; s < n_slices; ++s) {
            ws.new_mats[s] = build_centered_merged_matrix(s, ws.mp_vec[s]);
            const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
            log_prior_diff +=
                detail::singular_zero_sum_log_prior(new_K, ws.new_mats[s], log_2pi_var_A, inv_var_A)
                - A_s.log_prior();
        }

        ws.new_z.resize(N);
        for (int u = 0; u < N; ++u) {
            ws.new_z[u] = (ws.in_active_set[u] != 0) ? K_other : ws.orig_to_other[pi.assignment(u)];
        }
        partitions::GnedinPartition pi_prop(N, pi.gamma(), ws.new_z);

        const double log_lik_diff = rgsm_loglik_diff(new_K, ws.new_mats, ws.new_z);
        const double log_alpha = log_lik_diff + log_eppf_diff + log_prior_diff
                                 + cpp_penalty_diff(pi_prop) + (log_q_split - log_q_merge);

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        for (int s = 0; s < n_slices; ++s) {
            const int l = governed_slices[s].first;
            const int t = governed_slices[s].second;
            const auto& A_old = grid_blocks.slice_block(l, t);
            const double delta_shift = (K_other > 0)
                ? (ws.new_mats[s][0] - A_old(ws.other_orig_ids[0], ws.other_orig_ids[0]))
                : 0.0;
            grid_blocks.slice_block(l, t).set_matrix(new_K, std::move(ws.new_mats[s]));
            const auto& A_new = grid_blocks.slice_block(l, t);

            for (int u = 0; u < N; ++u) {
                const bool act_u = (ws.in_active_set[u] != 0);
                for (int v = 0; v < N; ++v) {
                    if (u == v) {
                        continue;
                    }
                    if (!act_u && ws.in_active_set[v] == 0) {
                        state.H(u, v, l, t) += delta_shift;
                    } else {
                        const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                        state.H(u, v, l, t) = ws.h_base[flat] + A_new(pi_prop.assignment(u), pi_prop.assignment(v));
                    }
                }
            }
        }
        pi = std::move(pi_prop);
        return true;
    }
}

/**
 * @brief Auxiliary exchange move (Murray et al., 2006; Paganin et al., 2021) for the
 * intractable normalizing constant Z(Pi_t, psi_T) in temporal CPP chains (Eqs. 2.15-2.16)
 * when t < T - 1, preserving sum_{g,k} A^{(l,t)}_{g,k} = 0 and synchronizing state.H.
 *
 * Uses O(N) incremental evaluation when K does not change.
 *
 * @return true if the Metropolis-Hastings exchange proposal was accepted.
 */
template <typename RNG>
inline bool exchange_move_temporal_normalizer(
    const data::NetworkTensor& Y,
    predictors::GridBlockEffect& grid_blocks,
    int t,
    const std::vector<int>& governed_layers,
    partitions::GnedinPartition& pi_curr,
    const partitions::GnedinPartition* pi_prev,
    const partitions::GnedinPartition* pi_next,
    double psi_T,
    AugmentationState& state,
    RNG& rng,
    const std::vector<const partitions::GnedinPartition*>& contemporaneous_neighbors = {},
    double psi_L = 0.0) {
    const int N = pi_curr.N();
    if (psi_T <= 0.0 || pi_next == nullptr || N < 2 || governed_layers.empty()) {
        return false;
    }

    for (int l : governed_layers) {
        if (grid_blocks.slice_block(l, t).K() != pi_curr.K()) {
            throw std::logic_error("Dimension mismatch between pi_curr and slice_block in exchange move");
        }
    }

    const double gamma = pi_curr.gamma();
    const double sigma_A = grid_blocks.sigma_A();
    const double inv_var_A = 1.0 / (sigma_A * sigma_A);
    const double log_2pi_var_A = math::LOG_TWO_PI + 2.0 * std::log(sigma_A);

    std::uniform_int_distribution<int> node_dist(0, N - 1);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::normal_distribution<double> std_norm(0.0, 1.0);

    // 1. Propose a symmetric single-node move from pi_curr -> pi_prop
    const int i = node_dist(rng);
    const int old_g = pi_curr.assignment(i);

    partitions::GnedinPartition pi_prop = pi_curr;
    const partitions::RemoveResult rem = pi_prop.remove_node(i);
    const int K_rem = pi_prop.K();

    std::uniform_int_distribution<int> cand_dist(0, K_rem);
    const int cand = cand_dist(rng);
    const bool opened_new = (cand == K_rem);

    if ((!rem.cluster_removed && cand == old_g) || (rem.cluster_removed && opened_new)) {
        return false;
    }

    pi_prop.assign_node(i, cand);
    const int K_prop = pi_prop.K();
    const bool k_unchanged = (!rem.cluster_removed && !opened_new);

    // 2. Construct centered candidate block matrices A^{(l,t)}_{prop} for each governed layer
    const std::size_t n_gov = governed_layers.size();
    std::vector<std::vector<double>> prop_mats(n_gov);
    double log_block_prior_diff = 0.0;

    for (std::size_t idx = 0; idx < n_gov; ++idx) {
        const int l = governed_layers[idx];
        if (k_unchanged) {
            log_block_prior_diff += 0.0;
        } else {
            predictors::BlockEffect A_copy = grid_blocks.slice_block(l, t);
            if (rem.cluster_removed) {
                A_copy.on_cluster_removed(rem, old_g);
            } else if (opened_new) {
                std::vector<double> aux_out(K_rem, 0.0);
                std::vector<double> aux_in(K_rem, 0.0);
                const double aux_self = sigma_A * std_norm(rng);
                for (int c = 0; c < K_rem; ++c) {
                    aux_out[c] = sigma_A * std_norm(rng);
                    aux_in[c] = sigma_A * std_norm(rng);
                }
                A_copy.on_cluster_added(aux_out, aux_in, aux_self);
            }
            prop_mats[idx] = A_copy.raw_matrix();
            log_block_prior_diff +=
                detail::singular_zero_sum_log_prior(K_prop, prop_mats[idx], log_2pi_var_A, inv_var_A)
                - grid_blocks.slice_block(l, t).log_prior();
        }
    }

    // 3. Augmented Polya-Gamma / CRT log-likelihood difference
    double log_lik_diff = 0.0;
    if (k_unchanged) {
        // O(N * n_gov): ONLY row i and column i change!
        for (std::size_t idx = 0; idx < n_gov; ++idx) {
            const int l = governed_layers[idx];
            const auto& A_curr = grid_blocks.slice_block(l, t);
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int gj = pi_curr.assignment(j);

                const double h_ij_curr = state.H(i, j, l, t);
                const double h_ij_prop = h_ij_curr - A_curr(old_g, gj) + A_curr(cand, gj);
                const double w_ij = state.omega(i, j, l, t);
                const double z_ij = state.z(i, j, l, t, Y);

                const double h_ji_curr = state.H(j, i, l, t);
                const double h_ji_prop = h_ji_curr - A_curr(gj, old_g) + A_curr(gj, cand);
                const double w_ji = state.omega(j, i, l, t);
                const double z_ji = state.z(j, i, l, t, Y);

                log_lik_diff += (z_ij * h_ij_prop - 0.5 * w_ij * h_ij_prop * h_ij_prop)
                                - (z_ij * h_ij_curr - 0.5 * w_ij * h_ij_curr * h_ij_curr)
                                + (z_ji * h_ji_prop - 0.5 * w_ji * h_ji_prop * h_ji_prop)
                                - (z_ji * h_ji_curr - 0.5 * w_ji * h_ji_curr * h_ji_curr);
            }
        }
    } else {
        for (std::size_t idx = 0; idx < n_gov; ++idx) {
            const int l = governed_layers[idx];
            const auto& A_curr = grid_blocks.slice_block(l, t);
            const auto& mat_prop = prop_mats[idx];

            for (int u = 0; u < N; ++u) {
                const int gu_curr = pi_curr.assignment(u);
                const int gu_prop = pi_prop.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (u == v) {
                        continue;
                    }
                    const int gv_curr = pi_curr.assignment(v);
                    const int gv_prop = pi_prop.assignment(v);

                    const double h_curr = state.H(u, v, l, t);
                    const double h_base = h_curr - A_curr(gu_curr, gv_curr);
                    const double h_prop =
                        h_base + mat_prop[static_cast<std::size_t>(gu_prop) * K_prop + gv_prop];

                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    log_lik_diff += (z * h_prop - 0.5 * w * h_prop * h_prop)
                                    - (z * h_curr - 0.5 * w * h_curr * h_curr);
                }
            }
        }
    }

    // 4. Exact Gnedin base-measure ratio p_0(pi_prop) / p_0(pi_curr) via Eq. (2.9)
    const double exist_factor = static_cast<double>(N - 1 - K_rem) + gamma;
    const double new_cluster_weight =
        static_cast<double>(K_rem) * (static_cast<double>(K_rem) - gamma);

    const double log_w_prop = opened_new
        ? std::log(std::max(1e-300, new_cluster_weight))
        : std::log(static_cast<double>(pi_prop.cluster_size(cand)) * exist_factor);

    const double log_w_curr = rem.cluster_removed
        ? std::log(std::max(1e-300, new_cluster_weight))
        : std::log(static_cast<double>(pi_curr.cluster_size(old_g)) * exist_factor);

    const double log_gnedin_diff = log_w_prop - log_w_curr;

    // 5. Temporal and contemporaneous VI penalty differences
    double log_cpp_diff = 0.0;
    if (pi_prev != nullptr) {
        log_cpp_diff -= psi_T * (partitions::variation_of_information(pi_prop, *pi_prev) -
                                 partitions::variation_of_information(pi_curr, *pi_prev));
    }
    log_cpp_diff -= psi_T * (partitions::variation_of_information(*pi_next, pi_prop) -
                             partitions::variation_of_information(*pi_next, pi_curr));

    if (psi_L > 0.0) {
        for (const auto* pi_nb : contemporaneous_neighbors) {
            if (pi_nb != nullptr) {
                log_cpp_diff -= psi_L * (partitions::variation_of_information(pi_prop, *pi_nb) -
                                         partitions::variation_of_information(pi_curr, *pi_nb));
            }
        }
    }

    // 6. Draw auxiliary partition pi_aux ~ Gnedin(gamma) to cancel Z(pi_curr, psi_T) / Z(pi_prop, psi_T)
    const partitions::GnedinPartition pi_aux =
        partitions::GnedinPartition::sample_prior(N, gamma, rng);
    const double log_exchange_ratio =
        -psi_T * (partitions::variation_of_information(pi_aux, pi_prop) -
                  partitions::variation_of_information(pi_aux, pi_curr));

    const double log_alpha =
        log_lik_diff + log_block_prior_diff + log_gnedin_diff + log_cpp_diff + log_exchange_ratio;
    if (std::log(std::max(1e-300, unif(rng))) >= log_alpha) {
        return false;
    }

    // 7. Accepted: update slice block matrices A^{(l,t)} and state.H
    if (k_unchanged) {
        for (std::size_t idx = 0; idx < n_gov; ++idx) {
            const int l = governed_layers[idx];
            const auto& A_lt = grid_blocks.slice_block(l, t);
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int gj = pi_curr.assignment(j);
                state.H(i, j, l, t) += A_lt(cand, gj) - A_lt(old_g, gj);
                state.H(j, i, l, t) += A_lt(gj, cand) - A_lt(gj, old_g);
            }
        }
    } else {
        for (std::size_t idx = 0; idx < n_gov; ++idx) {
            const int l = governed_layers[idx];
            auto& A_lt = grid_blocks.slice_block(l, t);

            for (int u = 0; u < N; ++u) {
                const int gu_old = pi_curr.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (u != v) {
                        state.H(u, v, l, t) -= A_lt(gu_old, pi_curr.assignment(v));
                    }
                }
            }

            A_lt.set_matrix(K_prop, std::move(prop_mats[idx]));

            for (int u = 0; u < N; ++u) {
                const int gu_new = pi_prop.assignment(u);
                for (int v = 0; v < N; ++v) {
                    if (u != v) {
                        state.H(u, v, l, t) += A_lt(gu_new, pi_prop.assignment(v));
                    }
                }
            }
        }
    }

    pi_curr = std::move(pi_prop);
    return true;
}

/**
 * @brief Posterior sample trace for Dynamic, Multilayer, and 4D Full-Tensor DC-SBMs
 * (Chapter 4 and Chapter 5 Section 5.3).
 */
struct GridDCSBMTrace {
    std::vector<std::vector<std::vector<int>>> partitions;  // n_samples x P x N
    std::vector<std::vector<int>> K_trace;                  // n_samples x P
    std::vector<std::vector<double>> a_out_trace;           // n_samples x (N * L_eff)
    std::vector<std::vector<double>> a_in_trace;            // n_samples x (N * L_eff)
    std::vector<double> r_trace;                            // n_samples
    std::vector<double> log_lik_trace;                      // n_samples
    int rgsm_accepted = 0;
    int rgsm_attempted = 0;
};

/**
 * @brief Unified posterior sampler for:
 *   - Chapter 4.1: Multilayer DC-SBM on Y^{{I,J,L}} (Shared, Independent, or Pairwise CPP)
 *   - Chapter 4.2: Dynamic DC-SBM on Y^{{I,J,T}} (Static, Independent, or Markovian CPP)
 *   - Chapter 5.3: Seven 4D full-tensor DC-SBM benchmarks on Y^{{I,J,L,T}}
 *
 * Uses Red-Black (even/odd checkerboard) OpenMP parallelism along the temporal axis T
 * so Markovian CPP chains scale across all hardware cores for large T (e.g., T = 300).
 */
class GridDCSBMSampler {
public:
    GridDCSBMSampler(data::NetworkTensor Y,
                     predictors::PartitionIndexingMode mode,
                     double gamma = 0.5,
                     double c_L = 0.0,
                     double c_T = 0.0,
                     bool per_layer_degrees = false,
                     double sigma_a = 1.0,
                     double mu_A = 0.0,
                     double sigma_A = 2.0,
                     double a_r = 1.0,
                     double b_r = 1.0,
                     double initial_r = 1.0,
                     PartitionMoveConfig move_cfg = PartitionMoveConfig{},
                     uint64_t seed = 42)
        : Y_(std::move(Y)),
          state_(Y_.N(), Y_.L(), Y_.T(), a_r, b_r, initial_r, 0),
          degrees_(Y_.N(), Y_.L(), sigma_a, per_layer_degrees),
          grid_blocks_(Y_.N(), Y_.L(), Y_.T(), mode, gamma, mu_A, sigma_A, 0),
          psi_L_(partitions::calibrate_psi_layer(Y_.N(), Y_.L(), c_L)),
          psi_T_(partitions::calibrate_psi_time(Y_.N(), c_T)),
          move_cfg_(move_cfg),
          rng_(seed),
          base_seed_(seed) {
        grid_blocks_.initialize_from_prior(gamma, rng_);
        sync_predictor();
    }

    double psi_L() const noexcept { return psi_L_; }
    double psi_T() const noexcept { return psi_T_; }
    int num_partitions() const noexcept { return grid_blocks_.num_partitions(); }

    void set_partition_assignments(int p_idx, const std::vector<int>& assignments) {
        grid_blocks_.set_partition_assignments(p_idx, assignments);
        sync_predictor();
    }

    void step() {
        const int N = Y_.N();
        const int L = Y_.L();
        const int T = Y_.T();
        const int t_start = grid_blocks_.t_start();
        const bool track_rgsm = (move_cfg_.do_split_merge && N >= 2);
        ++iter_counter_;

        // 1. Polya-Gamma auxiliary variables
        state_.sample_polya_gamma(Y_, rng_);

        // 2. Joint exact Gaussian Gibbs draw for (a^{out}, a^{in}, A^{(l,t)})
        //    projected onto all zero-sum identifiability hyperplanes
        predictors::update_joint_structural_block(
            Y_, state_, rng_, nullptr, &degrees_, nullptr, nullptr, &grid_blocks_);

        // 3. CRT latent counts and dispersion parameter r
        state_.sample_crt_and_dispersion(Y_, rng_);

        // 4. Grid partition updates with scale-invariant CPP penalties
        switch (grid_blocks_.mode()) {
            case predictors::PartitionIndexingMode::Shared: {
                std::vector<std::pair<int, int>> slices;
                slices.reserve(static_cast<std::size_t>(L) * (T - t_start));
                for (int l = 0; l < L; ++l) {
                    for (int t = t_start; t < T; ++t) {
                        slices.emplace_back(l, t);
                    }
                }
                if (track_rgsm) {
                    ++rgsm_attempted_;
                }
                if (update_grid_partition(
                        Y_, grid_blocks_, 0, slices, state_, move_cfg_, rng_, {}, {})) {
                    ++rgsm_accepted_;
                }
                break;
            }

            case predictors::PartitionIndexingMode::PerLayer: {
                if (psi_L_ <= 0.0 && L > 1) {
                    int acc_local = 0;
                    int att_local = 0;
                    const uint64_t iter_seed = detail::splitmix64(base_seed_ ^ (iter_counter_ * 0x9e3779b9ULL));

#pragma omp parallel for schedule(static) reduction(+ : acc_local, att_local)
                    for (int l = 0; l < L; ++l) {
                        std::mt19937_64 rng_l(detail::splitmix64(iter_seed + static_cast<uint64_t>(l)));
                        std::vector<std::pair<int, int>> slices;
                        slices.reserve(T - t_start);
                        for (int t = t_start; t < T; ++t) {
                            slices.emplace_back(l, t);
                        }
                        if (track_rgsm) {
                            ++att_local;
                        }
                        if (update_grid_partition(
                                Y_, grid_blocks_, l, slices, state_, move_cfg_, rng_l, {}, {})) {
                            ++acc_local;
                        }
                    }
                    rgsm_attempted_ += att_local;
                    rgsm_accepted_ += acc_local;
                } else {
                    std::vector<std::pair<int, int>> slices(T - t_start);
                    std::vector<const partitions::GnedinPartition*> nbrs;
                    std::vector<double> strengths;
                    for (int l = 0; l < L; ++l) {
                        for (int t = t_start; t < T; ++t) {
                            slices[t - t_start] = {l, t};
                        }
                        nbrs.clear();
                        strengths.clear();
                        if (psi_L_ > 0.0) {
                            for (int m = 0; m < L; ++m) {
                                if (m != l) {
                                    nbrs.push_back(&grid_blocks_.partition(m));
                                    strengths.push_back(psi_L_);
                                }
                            }
                        }
                        if (track_rgsm) {
                            ++rgsm_attempted_;
                        }
                        if (update_grid_partition(
                                Y_, grid_blocks_, l, slices, state_, move_cfg_, rng_, nbrs, strengths)) {
                            ++rgsm_accepted_;
                        }
                    }
                }
                break;
            }

            case predictors::PartitionIndexingMode::PerTime: {
                const uint64_t iter_seed = detail::splitmix64(base_seed_ ^ (iter_counter_ * 0x9e3779b9ULL));

                for (int parity = 0; parity < 2; ++parity) {
                    const int t_begin = t_start + parity;
                    if (t_begin >= T) {
                        continue;
                    }
                    const int n_tasks = (T - 1 - t_begin) / 2 + 1;
                    int acc_local = 0;
                    int att_local = 0;

#pragma omp parallel for schedule(static) reduction(+ : acc_local, att_local) if (n_tasks > 1)
                    for (int idx = 0; idx < n_tasks; ++idx) {
                        const int t = t_begin + 2 * idx;
                        std::mt19937_64 rng_t(
                            detail::splitmix64(iter_seed + static_cast<uint64_t>(t) * 1315423911ULL));

                        std::vector<int> all_layers(L);
                        std::iota(all_layers.begin(), all_layers.end(), 0);

                        std::vector<std::pair<int, int>> slices(L);
                        for (int l = 0; l < L; ++l) {
                            slices[l] = {l, t};
                        }

                        auto& pi_t = grid_blocks_.partition(t);
                        const auto* pi_prev = (t > t_start) ? &grid_blocks_.partition(t - 1) : nullptr;
                        const auto* pi_next = (t + 1 < T) ? &grid_blocks_.partition(t + 1) : nullptr;

                        std::vector<const partitions::GnedinPartition*> nbrs;
                        std::vector<double> strengths;
                        if (psi_T_ > 0.0) {
                            nbrs.reserve(2);
                            strengths.reserve(2);
                            if (pi_prev != nullptr) {
                                nbrs.push_back(pi_prev);
                                strengths.push_back(psi_T_);
                            }
                            if (pi_next != nullptr) {
                                nbrs.push_back(pi_next);
                                strengths.push_back(psi_T_);
                            }
                        }

                        if (track_rgsm) {
                            ++att_local;
                        }
                        if (update_grid_partition(
                                Y_, grid_blocks_, t, slices, state_, move_cfg_, rng_t, nbrs, strengths)) {
                            ++acc_local;
                        }

                        if (psi_T_ > 0.0 && pi_next != nullptr) {
                            exchange_move_temporal_normalizer(
                                Y_, grid_blocks_, t, all_layers,
                                pi_t, pi_prev, pi_next, psi_T_, state_, rng_t);
                        }
                    }

                    rgsm_attempted_ += att_local;
                    rgsm_accepted_ += acc_local;
                }
                break;
            }

            case predictors::PartitionIndexingMode::PerLayerTime: {
                const uint64_t iter_seed = detail::splitmix64(base_seed_ ^ (iter_counter_ * 0x9e3779b9ULL));

                for (int l = 0; l < L; ++l) {
                    for (int parity = 0; parity < 2; ++parity) {
                        const int t_begin = t_start + parity;
                        if (t_begin >= T) {
                            continue;
                        }
                        const int n_tasks = (T - 1 - t_begin) / 2 + 1;
                        int acc_local = 0;
                        int att_local = 0;

#pragma omp parallel for schedule(static) reduction(+ : acc_local, att_local) if (n_tasks > 1)
                        for (int idx = 0; idx < n_tasks; ++idx) {
                            const int t = t_begin + 2 * idx;
                            std::mt19937_64 rng_lt(detail::splitmix64(
                                iter_seed + static_cast<uint64_t>(l * T + t) * 1315423911ULL));

                            const std::vector<int> single_layer = {l};
                            const int p_idx = grid_blocks_.partition_index(l, t);
                            const std::vector<std::pair<int, int>> single_slice = {{l, t}};

                            auto& pi_lt = grid_blocks_.partition_at(l, t);
                            const auto* pi_prev =
                                (t > t_start) ? &grid_blocks_.partition_at(l, t - 1) : nullptr;
                            const auto* pi_next =
                                (t + 1 < T) ? &grid_blocks_.partition_at(l, t + 1) : nullptr;

                            std::vector<const partitions::GnedinPartition*> layer_neighbors;
                            if (psi_L_ > 0.0 && L > 1) {
                                layer_neighbors.reserve(L - 1);
                                for (int l_other = 0; l_other < L; ++l_other) {
                                    if (l_other != l) {
                                        layer_neighbors.push_back(&grid_blocks_.partition_at(l_other, t));
                                    }
                                }
                            }

                            std::vector<const partitions::GnedinPartition*> all_nbrs;
                            std::vector<double> all_strengths;
                            if (psi_T_ > 0.0) {
                                if (pi_prev != nullptr) {
                                    all_nbrs.push_back(pi_prev);
                                    all_strengths.push_back(psi_T_);
                                }
                                if (pi_next != nullptr) {
                                    all_nbrs.push_back(pi_next);
                                    all_strengths.push_back(psi_T_);
                                }
                            }
                            if (psi_L_ > 0.0) {
                                for (const auto* ln : layer_neighbors) {
                                    all_nbrs.push_back(ln);
                                    all_strengths.push_back(psi_L_);
                                }
                            }

                            if (track_rgsm) {
                                ++att_local;
                            }
                            if (update_grid_partition(
                                    Y_, grid_blocks_, p_idx, single_slice, state_, move_cfg_, rng_lt,
                                    all_nbrs, all_strengths)) {
                                ++acc_local;
                            }

                            if (psi_T_ > 0.0 && pi_next != nullptr) {
                                exchange_move_temporal_normalizer(
                                    Y_, grid_blocks_, t, single_layer,
                                    pi_lt, pi_prev, pi_next, psi_T_, state_, rng_lt,
                                    layer_neighbors, psi_L_);
                            }
                        }

                        rgsm_attempted_ += att_local;
                        rgsm_accepted_ += acc_local;
                    }
                }
                break;
            }
        }
    }

    GridDCSBMTrace run(int n_samples, int burn_in = 1000, int thin = 1) {
        if (n_samples < 1 || burn_in < 0 || thin < 1) {
            throw std::invalid_argument("Invalid MCMC run lengths");
        }
        for (int b = 0; b < burn_in; ++b) {
            step();
        }

        rgsm_accepted_ = 0;
        rgsm_attempted_ = 0;

        const int P = grid_blocks_.num_partitions();
        GridDCSBMTrace trace;
        trace.partitions.reserve(n_samples);
        trace.K_trace.reserve(n_samples);
        trace.a_out_trace.reserve(n_samples);
        trace.a_in_trace.reserve(n_samples);
        trace.r_trace.reserve(n_samples);
        trace.log_lik_trace.reserve(n_samples);

        for (int s = 0; s < n_samples; ++s) {
            for (int th = 0; th < thin; ++th) {
                step();
            }
            std::vector<std::vector<int>> parts_s(P);
            std::vector<int> k_s(P);
            for (int p = 0; p < P; ++p) {
                parts_s[p] = grid_blocks_.partition(p).assignments();
                k_s[p] = grid_blocks_.partition(p).K();
            }
            trace.partitions.push_back(std::move(parts_s));
            trace.K_trace.push_back(std::move(k_s));
            trace.a_out_trace.push_back(degrees_.raw_out());
            trace.a_in_trace.push_back(degrees_.raw_in());
            trace.r_trace.push_back(state_.r());
            trace.log_lik_trace.push_back(state_.log_likelihood(Y_));
        }

        trace.rgsm_accepted = rgsm_accepted_;
        trace.rgsm_attempted = rgsm_attempted_;
        return trace;
    }

    const predictors::GridBlockEffect& grid_blocks() const noexcept { return grid_blocks_; }
    const predictors::DegreeEffect& degrees() const noexcept { return degrees_; }
    const AugmentationState& state() const noexcept { return state_; }

private:
    void sync_predictor() {
        state_.reset_predictor(0.0);
        degrees_.add_to_predictor(state_);
        grid_blocks_.add_to_predictor(state_);
    }

    data::NetworkTensor Y_;
    AugmentationState state_;
    predictors::DegreeEffect degrees_;
    predictors::GridBlockEffect grid_blocks_;
    double psi_L_;
    double psi_T_;
    PartitionMoveConfig move_cfg_;
    std::mt19937_64 rng_;
    uint64_t base_seed_ = 42;
    uint64_t iter_counter_ = 0;
    int rgsm_accepted_ = 0;
    int rgsm_attempted_ = 0;
};

}  // namespace cdbn::inference