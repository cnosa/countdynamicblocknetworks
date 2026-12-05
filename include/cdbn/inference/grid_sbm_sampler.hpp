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

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/inference/partition_moves.hpp"
#include "cdbn/math/numerics.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/degree_effect.hpp"
#include "cdbn/predictors/grid_block_effect.hpp"

namespace cdbn::inference {

/**
 * @brief General hybrid partition updater for any grid partition p_idx in {0, ..., P-1}
 * sharing one or more (l, t) slices, supporting both Neal's Algorithm 8 and Jain-Neal RGSM
 * tilted by arbitrary CPP Variation of Information penalties (Sections 4.1-4.3 & 5.3).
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
    const double mu_A = grid_blocks.mu_A();
    const double sigma_A = grid_blocks.sigma_A();
    const double inv_var_A = 1.0 / (sigma_A * sigma_A);

    for (const auto& sl : governed_slices) {
        if (grid_blocks.slice_block(sl.first, sl.second).K() != pi.K()) {
            throw std::logic_error("Dimension mismatch between partition and slice_block");
        }
    }

    std::normal_distribution<double> prior_A(mu_A, sigma_A);
    std::normal_distribution<double> std_norm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // -------------------------------------------------------------------------
    // Part A: Neal's Algorithm 8 sweep across nodes i = 0, ..., N-1
    // -------------------------------------------------------------------------
    for (int i = 0; i < N; ++i) {
        const int g_old = pi.assignment(i);
        const bool was_singleton = (pi.cluster_size(g_old) == 1);
        const int K_before = pi.K();

        // Build reduced contingency tables against each CPP neighbor for O(1) delta d_VI
        std::vector<partitions::ReducedContingencyTable> cont_tables;
        cont_tables.reserve(cpp_neighbors.size());
        for (const auto* nbr : cpp_neighbors) {
            cont_tables.emplace_back(pi, *nbr, i);
        }

        // Cache block rows/columns for node i across all governed slices
        std::vector<std::vector<double>> old_out(n_slices, std::vector<double>(K_before));
        std::vector<std::vector<double>> old_in(n_slices, std::vector<double>(K_before));
        std::vector<double> old_self(n_slices);
        for (int s = 0; s < n_slices; ++s) {
            const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
            for (int g = 0; g < K_before; ++g) {
                old_out[s][g] = A_s(g_old, g);
                old_in[s][g] = A_s(g, g_old);
            }
            old_self[s] = A_s(g_old, g_old);
        }

        // Residual predictor h^{(-A)} on all dyads touching node i across governed slices
        std::vector<double> h_rem_out(static_cast<std::size_t>(N) * n_slices, 0.0);
        std::vector<double> h_rem_in(static_cast<std::size_t>(N) * n_slices, 0.0);
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int g_j = pi.assignment(j);
            for (int s = 0; s < n_slices; ++s) {
                const int l = governed_slices[s].first;
                const int t = governed_slices[s].second;
                const auto& A_s = grid_blocks.slice_block(l, t);
                const std::size_t slot = static_cast<std::size_t>(j) * n_slices + s;
                h_rem_out[slot] = state.H(i, j, l, t) - A_s(g_old, g_j);
                h_rem_in[slot] = state.H(j, i, l, t) - A_s(g_j, g_old);
            }
        }

        const partitions::RemoveResult rem = pi.remove_node(i);
        for (int s = 0; s < n_slices; ++s) {
            grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second)
                .on_cluster_removed(rem);
            if (rem.cluster_removed && rem.swapped_from != g_old) {
                old_out[s][g_old] = old_out[s][rem.swapped_from];
                old_in[s][g_old] = old_in[s][rem.swapped_from];
            }
        }

        const int K_rem = pi.K();
        const int n_candidates = K_rem + m_aux;

        // Auxiliary empty clusters for each governed slice
        // Indexed [m][s][g]
        std::vector<std::vector<std::vector<double>>> aux_out(
            m_aux, std::vector<std::vector<double>>(n_slices, std::vector<double>(K_rem)));
        std::vector<std::vector<std::vector<double>>> aux_in(
            m_aux, std::vector<std::vector<double>>(n_slices, std::vector<double>(K_rem)));
        std::vector<std::vector<double>> aux_self(m_aux, std::vector<double>(n_slices));

        for (int m = 0; m < m_aux; ++m) {
            for (int s = 0; s < n_slices; ++s) {
                if (m == 0 && was_singleton) {
                    for (int g = 0; g < K_rem; ++g) {
                        aux_out[0][s][g] = old_out[s][g];
                        aux_in[0][s][g] = old_in[s][g];
                    }
                    aux_self[0][s] = old_self[s];
                } else {
                    for (int g = 0; g < K_rem; ++g) {
                        aux_out[m][s][g] = prior_A(rng);
                        aux_in[m][s][g] = prior_A(rng);
                    }
                    aux_self[m][s] = prior_A(rng);
                }
            }
        }

        std::vector<double> log_weights = pi.neal8_log_prior_weights(m_aux);
        for (int cand = 0; cand < n_candidates; ++cand) {
            double log_lik = 0.0;
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int g_j = pi.assignment(j);
                for (int s = 0; s < n_slices; ++s) {
                    const int l = governed_slices[s].first;
                    const int t = governed_slices[s].second;
                    const auto& A_s = grid_blocks.slice_block(l, t);

                    const double a_cand_j =
                        (cand < K_rem) ? A_s(cand, g_j) : aux_out[cand - K_rem][s][g_j];
                    const double a_j_cand =
                        (cand < K_rem) ? A_s(g_j, cand) : aux_in[cand - K_rem][s][g_j];

                    const std::size_t slot = static_cast<std::size_t>(j) * n_slices + s;
                    const double h_ij = h_rem_out[slot] + a_cand_j;
                    const double h_ji = h_rem_in[slot] + a_j_cand;

                    const double w_ij = state.omega(i, j, l, t);
                    const double z_ij = state.z(i, j, l, t, Y);
                    const double w_ji = state.omega(j, i, l, t);
                    const double z_ji = state.z(j, i, l, t, Y);

                    log_lik += (z_ij * h_ij - 0.5 * w_ij * h_ij * h_ij)
                               + (z_ji * h_ji - 0.5 * w_ji * h_ji * h_ji);
                }
            }

            // Incremental CPP penalty -sum_m psi_m * delta_d_VI
            double cpp_tilt = 0.0;
            for (std::size_t c_idx = 0; c_idx < cpp_neighbors.size(); ++c_idx) {
                if (cpp_strengths[c_idx] > 0.0) {
                    const int s_ref = cpp_neighbors[c_idx]->assignment(i);
                    cpp_tilt -= cpp_strengths[c_idx]
                                * cont_tables[c_idx].delta_vi_relative_to_new(cand, s_ref);
                }
            }

            log_weights[cand] += log_lik + cpp_tilt;
        }

        const int chosen = math::categorical_sample_from_log_weights(log_weights, rng);
        int final_cluster = chosen;
        if (chosen < K_rem) {
            pi.assign_node(i, chosen);
        } else {
            const int m_idx = chosen - K_rem;
            pi.assign_node(i, K_rem);
            for (int s = 0; s < n_slices; ++s) {
                grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second)
                    .on_cluster_added(aux_out[m_idx][s], aux_in[m_idx][s], aux_self[m_idx][s]);
            }
            final_cluster = K_rem;
        }

        // Write updated predictor H across all governed slices
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int g_j = pi.assignment(j);
            for (int s = 0; s < n_slices; ++s) {
                const int l = governed_slices[s].first;
                const int t = governed_slices[s].second;
                const auto& A_s = grid_blocks.slice_block(l, t);
                const std::size_t slot = static_cast<std::size_t>(j) * n_slices + s;
                state.H(i, j, l, t) = h_rem_out[slot] + A_s(final_cluster, g_j);
                state.H(j, i, l, t) = h_rem_in[slot] + A_s(g_j, final_cluster);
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
    std::vector<bool> in_active_set(N, false);
    in_active_set[i1] = true;
    in_active_set[i2] = true;
    for (int m = 0; m < N; ++m) {
        if (m == i1 || m == i2) {
            continue;
        }
        const int gm = pi.assignment(m);
        if (gm == g1_orig || gm == g2_orig) {
            S_nodes.push_back(m);
            in_active_set[m] = true;
        }
    }

    std::vector<double> h_base(static_cast<std::size_t>(N) * N * n_slices, 0.0);
    for (int u = 0; u < N; ++u) {
        for (int v = 0; v < N; ++v) {
            if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                continue;
            }
            for (int s = 0; s < n_slices; ++s) {
                const int l = governed_slices[s].first;
                const int t = governed_slices[s].second;
                const auto& A_s = grid_blocks.slice_block(l, t);
                const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                h_base[flat] = state.H(u, v, l, t) - A_s(pi.assignment(u), pi.assignment(v));
            }
        }
    }

    auto sample_and_logpdf_block = [&](double sum_w, double sum_r, double& val, bool do_sample) -> double {
        const double post_var = 1.0 / (inv_var_A + sum_w);
        const double post_mean = post_var * (mu_A * inv_var_A + sum_r);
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
            std::vector<double> w_ac(K_other, 0.0), r_ac(K_other, 0.0);
            std::vector<double> w_bc(K_other, 0.0), r_bc(K_other, 0.0);
            std::vector<double> w_ca(K_other, 0.0), r_ca(K_other, 0.0);
            std::vector<double> w_cb(K_other, 0.0), r_cb(K_other, 0.0);

            for (int u = 0; u < N; ++u) {
                for (int v = 0; v < N; ++v) {
                    if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                        continue;
                    }
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                    const double rem = z - w * h_base[flat];

                    if (in_active_set[u] && in_active_set[v]) {
                        s_w[sub_label[u]][sub_label[v]] += w;
                        s_r[sub_label[u]][sub_label[v]] += rem;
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
            std::vector<double> w_gc(K_other, 0.0), r_gc(K_other, 0.0);
            std::vector<double> w_cg(K_other, 0.0), r_cg(K_other, 0.0);

            for (int u = 0; u < N; ++u) {
                for (int v = 0; v < N; ++v) {
                    if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                        continue;
                    }
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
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

            log_q += sample_and_logpdf_block(s_w_gg, s_r_gg, mp.a_gg, do_sample);
            for (int c = 0; c < K_other; ++c) {
                log_q += sample_and_logpdf_block(w_gc[c], r_gc[c], mp.a_gc[c], do_sample);
                log_q += sample_and_logpdf_block(w_cg[c], r_cg[c], mp.a_cg[c], do_sample);
            }
        }
        return log_q;
    };

    auto gibbs_split_allocations = [&](std::vector<int>& sub_label,
                                       const std::vector<detail::SplitBlockParams>& sp_vec,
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
                    for (int s = 0; s < n_slices; ++s) {
                        const int l = governed_slices[s].first;
                        const int t = governed_slices[s].second;
                        const auto& sp = sp_vec[s];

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

                        const std::size_t flat_mv = (static_cast<std::size_t>(m) * N + v) * n_slices + s;
                        const std::size_t flat_vm = (static_cast<std::size_t>(v) * N + m) * n_slices + s;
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

    auto active_aug_loglik_split = [&](const std::vector<int>& sub_label,
                                       const std::vector<detail::SplitBlockParams>& sp_vec) -> double {
        double ll = 0.0;
        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                for (int s = 0; s < n_slices; ++s) {
                    const int l = governed_slices[s].first;
                    const int t = governed_slices[s].second;
                    const auto& sp = sp_vec[s];

                    double a_uv = 0.0;
                    if (in_active_set[u] && in_active_set[v]) {
                        const int lu = sub_label[u];
                        const int lv = sub_label[v];
                        a_uv = (lu == 0) ? ((lv == 0) ? sp.a_aa : sp.a_ab)
                                         : ((lv == 0) ? sp.a_ba : sp.a_bb);
                    } else if (in_active_set[u]) {
                        const int c = orig_to_other[pi.assignment(v)];
                        a_uv = (sub_label[u] == 0) ? sp.a_ac[c] : sp.a_bc[c];
                    } else {
                        const int c = orig_to_other[pi.assignment(u)];
                        a_uv = (sub_label[v] == 0) ? sp.a_ca[c] : sp.a_cb[c];
                    }

                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                    const double h = h_base[flat] + a_uv;
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    ll += z * h - 0.5 * w * h * h;
                }
            }
        }
        return ll;
    };

    auto active_aug_loglik_merged = [&](const std::vector<detail::MergedBlockParams>& mp_vec) -> double {
        double ll = 0.0;
        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                for (int s = 0; s < n_slices; ++s) {
                    const int l = governed_slices[s].first;
                    const int t = governed_slices[s].second;
                    const auto& mp = mp_vec[s];

                    double a_uv = 0.0;
                    if (in_active_set[u] && in_active_set[v]) {
                        a_uv = mp.a_gg;
                    } else if (in_active_set[u]) {
                        a_uv = mp.a_gc[orig_to_other[pi.assignment(v)]];
                    } else {
                        a_uv = mp.a_cg[orig_to_other[pi.assignment(u)]];
                    }

                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                    const double h = h_base[flat] + a_uv;
                    const double w = state.omega(u, v, l, t);
                    const double z = state.z(u, v, l, t, Y);
                    ll += z * h - 0.5 * w * h * h;
                }
            }
        }
        return ll;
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

    std::vector<int> launch_label(N, -1);
    launch_label[i1] = 0;
    launch_label[i2] = 1;
    for (int m : S_nodes) {
        launch_label[m] = (unif(rng) < 0.5) ? 0 : 1;
    }

    std::vector<detail::SplitBlockParams> sp_vec(n_slices);
    std::vector<detail::MergedBlockParams> mp_vec(n_slices);
    for (int s = 0; s < n_slices; ++s) {
        sp_vec[s].a_ac.assign(K_other, mu_A);
        sp_vec[s].a_bc.assign(K_other, mu_A);
        sp_vec[s].a_ca.assign(K_other, mu_A);
        sp_vec[s].a_cb.assign(K_other, mu_A);
        mp_vec[s].a_gc.assign(K_other, mu_A);
        mp_vec[s].a_cg.assign(K_other, mu_A);
    }

    for (int scan = 0; scan < move_cfg.n_rgsm_scans; ++scan) {
        gibbs_split_blocks(launch_label, sp_vec, true);
        gibbs_split_allocations(launch_label, sp_vec, launch_label, true);
    }

    if (is_split) {
        for (int s = 0; s < n_slices; ++s) {
            const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
            mp_vec[s].a_gg = A_s(g1_orig, g1_orig);
            for (int c = 0; c < K_other; ++c) {
                const int g_c = other_orig_ids[c];
                mp_vec[s].a_gc[c] = A_s(g1_orig, g_c);
                mp_vec[s].a_cg[c] = A_s(g_c, g1_orig);
            }
        }

        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(launch_label, sp_vec, true);
        log_q_split += gibbs_split_allocations(launch_label, sp_vec, launch_label, true);
        const double log_q_merge = gibbs_merged_blocks(mp_vec, false);

        int n_a = 0, n_b = 0;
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

        double log_prior_diff = 0.0;
        const auto& ref_A = grid_blocks.slice_block(governed_slices[0].first, governed_slices[0].second);
        for (int s = 0; s < n_slices; ++s) {
            const auto& sp = sp_vec[s];
            const auto& mp = mp_vec[s];
            double lp_sp = ref_A.entry_log_prior(sp.a_aa) + ref_A.entry_log_prior(sp.a_ab)
                           + ref_A.entry_log_prior(sp.a_ba) + ref_A.entry_log_prior(sp.a_bb);
            double lp_mp = ref_A.entry_log_prior(mp.a_gg);
            for (int c = 0; c < K_other; ++c) {
                lp_sp += ref_A.entry_log_prior(sp.a_ac[c]) + ref_A.entry_log_prior(sp.a_bc[c])
                         + ref_A.entry_log_prior(sp.a_ca[c]) + ref_A.entry_log_prior(sp.a_cb[c]);
                lp_mp += ref_A.entry_log_prior(mp.a_gc[c]) + ref_A.entry_log_prior(mp.a_cg[c]);
            }
            log_prior_diff += (lp_sp - lp_mp);
        }

        std::vector<int> new_z(N);
        for (int u = 0; u < N; ++u) {
            if (!in_active_set[u]) {
                new_z[u] = orig_to_other[pi.assignment(u)];
            } else {
                new_z[u] = (launch_label[u] == 0) ? K_other : (K_other + 1);
            }
        }
        partitions::GnedinPartition pi_prop(N, pi.gamma(), new_z);

        const double log_lik_diff = active_aug_loglik_split(launch_label, sp_vec)
                                    - active_aug_loglik_merged(mp_vec);
        const double log_alpha = log_lik_diff + log_eppf_diff + log_prior_diff
                                 + cpp_penalty_diff(pi_prop) + (log_q_merge - log_q_split);

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        const int new_K = K_other + 2;
        for (int s = 0; s < n_slices; ++s) {
            const int l = governed_slices[s].first;
            const int t = governed_slices[s].second;
            const auto& A_old = grid_blocks.slice_block(l, t);
            const auto& sp = sp_vec[s];

            std::vector<double> new_A(static_cast<std::size_t>(new_K) * new_K, mu_A);
            for (int r = 0; r < K_other; ++r) {
                for (int c = 0; c < K_other; ++c) {
                    new_A[static_cast<std::size_t>(r) * new_K + c] =
                        A_old(other_orig_ids[r], other_orig_ids[c]);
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

            grid_blocks.slice_block(l, t).set_matrix(new_K, std::move(new_A));
        }

        pi = std::move(pi_prop);
        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                for (int s = 0; s < n_slices; ++s) {
                    const int l = governed_slices[s].first;
                    const int t = governed_slices[s].second;
                    const auto& A_s = grid_blocks.slice_block(l, t);
                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                    state.H(u, v, l, t) = h_base[flat] + A_s(pi.assignment(u), pi.assignment(v));
                }
            }
        }
        return true;
    } else {
        std::vector<int> orig_sub_label(N, -1);
        for (int u = 0; u < N; ++u) {
            if (pi.assignment(u) == g1_orig) {
                orig_sub_label[u] = 0;
            } else if (pi.assignment(u) == g2_orig) {
                orig_sub_label[u] = 1;
            }
        }

        std::vector<detail::SplitBlockParams> orig_sp_vec(n_slices);
        for (int s = 0; s < n_slices; ++s) {
            const auto& A_s = grid_blocks.slice_block(governed_slices[s].first, governed_slices[s].second);
            auto& osp = orig_sp_vec[s];
            osp.a_aa = A_s(g1_orig, g1_orig);
            osp.a_ab = A_s(g1_orig, g2_orig);
            osp.a_ba = A_s(g2_orig, g1_orig);
            osp.a_bb = A_s(g2_orig, g2_orig);
            osp.a_ac.resize(K_other);
            osp.a_bc.resize(K_other);
            osp.a_ca.resize(K_other);
            osp.a_cb.resize(K_other);
            for (int c = 0; c < K_other; ++c) {
                const int g_c = other_orig_ids[c];
                osp.a_ac[c] = A_s(g1_orig, g_c);
                osp.a_bc[c] = A_s(g2_orig, g_c);
                osp.a_ca[c] = A_s(g_c, g1_orig);
                osp.a_cb[c] = A_s(g_c, g2_orig);
            }
        }

        double log_q_split = 0.0;
        log_q_split += gibbs_split_blocks(launch_label, orig_sp_vec, false);
        log_q_split += gibbs_split_allocations(launch_label, orig_sp_vec, orig_sub_label, false);
        const double log_q_merge = gibbs_merged_blocks(mp_vec, true);

        const int n_merged = pi.cluster_size(g1_orig) + pi.cluster_size(g2_orig);
        std::vector<int> prop_sizes;
        prop_sizes.reserve(K_other + 1);
        for (int c = 0; c < K_other; ++c) {
            prop_sizes.push_back(pi.cluster_size(other_orig_ids[c]));
        }
        prop_sizes.push_back(n_merged);

        const double log_eppf_diff =
            partitions::GnedinPartition::log_eppf_from_sizes(N, prop_sizes, pi.gamma()) - pi.log_eppf();

        double log_prior_diff = 0.0;
        const auto& ref_A = grid_blocks.slice_block(governed_slices[0].first, governed_slices[0].second);
        for (int s = 0; s < n_slices; ++s) {
            const auto& osp = orig_sp_vec[s];
            const auto& mp = mp_vec[s];
            double lp_sp = ref_A.entry_log_prior(osp.a_aa) + ref_A.entry_log_prior(osp.a_ab)
                           + ref_A.entry_log_prior(osp.a_ba) + ref_A.entry_log_prior(osp.a_bb);
            double lp_mp = ref_A.entry_log_prior(mp.a_gg);
            for (int c = 0; c < K_other; ++c) {
                lp_sp += ref_A.entry_log_prior(osp.a_ac[c]) + ref_A.entry_log_prior(osp.a_bc[c])
                         + ref_A.entry_log_prior(osp.a_ca[c]) + ref_A.entry_log_prior(osp.a_cb[c]);
                lp_mp += ref_A.entry_log_prior(mp.a_gc[c]) + ref_A.entry_log_prior(mp.a_cg[c]);
            }
            log_prior_diff += (lp_mp - lp_sp);
        }

        std::vector<int> new_z(N);
        for (int u = 0; u < N; ++u) {
            new_z[u] = in_active_set[u] ? K_other : orig_to_other[pi.assignment(u)];
        }
        partitions::GnedinPartition pi_prop(N, pi.gamma(), new_z);

        const double log_lik_diff = active_aug_loglik_merged(mp_vec)
                                    - active_aug_loglik_split(orig_sub_label, orig_sp_vec);
        const double log_alpha = log_lik_diff + log_eppf_diff + log_prior_diff
                                 + cpp_penalty_diff(pi_prop) + (log_q_split - log_q_merge);

        if (std::log(unif(rng)) >= log_alpha) {
            return false;
        }

        const int new_K = K_other + 1;
        for (int s = 0; s < n_slices; ++s) {
            const int l = governed_slices[s].first;
            const int t = governed_slices[s].second;
            const auto& A_old = grid_blocks.slice_block(l, t);
            const auto& mp = mp_vec[s];

            std::vector<double> new_A(static_cast<std::size_t>(new_K) * new_K, mu_A);
            for (int r = 0; r < K_other; ++r) {
                for (int c = 0; c < K_other; ++c) {
                    new_A[static_cast<std::size_t>(r) * new_K + c] =
                        A_old(other_orig_ids[r], other_orig_ids[c]);
                }
                new_A[static_cast<std::size_t>(r) * new_K + K_other] = mp.a_cg[r];
            }
            for (int c = 0; c < K_other; ++c) {
                new_A[static_cast<std::size_t>(K_other) * new_K + c] = mp.a_gc[c];
            }
            new_A[static_cast<std::size_t>(K_other) * new_K + K_other] = mp.a_gg;

            grid_blocks.slice_block(l, t).set_matrix(new_K, std::move(new_A));
        }

        pi = std::move(pi_prop);
        for (int u = 0; u < N; ++u) {
            for (int v = 0; v < N; ++v) {
                if (u == v || (!in_active_set[u] && !in_active_set[v])) {
                    continue;
                }
                for (int s = 0; s < n_slices; ++s) {
                    const int l = governed_slices[s].first;
                    const int t = governed_slices[s].second;
                    const auto& A_s = grid_blocks.slice_block(l, t);
                    const std::size_t flat = (static_cast<std::size_t>(u) * N + v) * n_slices + s;
                    state.H(u, v, l, t) = h_base[flat] + A_s(pi.assignment(u), pi.assignment(v));
                }
            }
        }
        return true;
    }
}

/**
 * @brief Auxiliary exchange move (Murray et al., 2006; Paganin et al., 2021) for the
 * intractable normalizing constant Z(Pi_t, psi_T) in temporal CPP chains (Eqs. 2.15-2.16)
 * when t < T - 1. Conditions on the augmented slice likelihood, keeps slice block matrices
 * A^{(l,t)} dimension-synchronized, and updates state.H incrementally.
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
    const double mu_A = grid_blocks.mu_A();
    const double sigma_A = grid_blocks.sigma_A();

    std::uniform_int_distribution<int> node_dist(0, N - 1);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::normal_distribution<double> std_norm(0.0, 1.0);

    // 1. Propose a symmetric single-node move from pi_curr -> pi_prop
    const int i = node_dist(rng);
    const int old_g = pi_curr.assignment(i);

    partitions::GnedinPartition pi_prop = pi_curr;
    const partitions::RemoveResult rem = pi_prop.remove_node(i);
    const int K_rem = pi_prop.K();

    // Uniform choice among K_rem existing clusters (0..K_rem-1) and 1 new singleton (K_rem)
    std::uniform_int_distribution<int> cand_dist(0, K_rem);
    const int cand = cand_dist(rng);
    const bool opened_new = (cand == K_rem);

    // Skip no-op self-transitions (same cluster or re-opening an identical singleton)
    if ((!rem.cluster_removed && cand == old_g) || (rem.cluster_removed && opened_new)) {
        return false;
    }

    pi_prop.assign_node(i, cand);

    // 2. Draw auxiliary block parameters from Normal(mu_A, sigma_A^2) if opening a new cluster
    const std::size_t n_gov = governed_layers.size();
    std::vector<std::vector<double>> aux_out(n_gov);
    std::vector<std::vector<double>> aux_in(n_gov);
    std::vector<double> aux_self(n_gov, mu_A);

    if (opened_new) {
        for (std::size_t idx = 0; idx < n_gov; ++idx) {
            aux_out[idx].resize(K_rem);
            aux_in[idx].resize(K_rem);
            aux_self[idx] = mu_A + sigma_A * std_norm(rng);
            for (int c = 0; c < K_rem; ++c) {
                aux_out[idx][c] = mu_A + sigma_A * std_norm(rng);
                aux_in[idx][c] = mu_A + sigma_A * std_norm(rng);
            }
        }
    }

    // Maps reduced cluster index in pi_rem back to its original index in A_lt
    auto map_rem_to_orig = [&](int c_rem) noexcept -> int {
        if (rem.cluster_removed && rem.swapped_from != old_g && c_rem == old_g) {
            return rem.swapped_from;
        }
        return c_rem;
    };

    // 3. Augmented Polya-Gamma / CRT log-likelihood difference on dyads touching node i
    double log_lik_diff = 0.0;
    for (std::size_t idx = 0; idx < n_gov; ++idx) {
        const int l = governed_layers[idx];
        const auto& A_lt = grid_blocks.slice_block(l, t);

        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int gj_curr = pi_curr.assignment(j);
            const double a_ij_curr = A_lt(old_g, gj_curr);
            const double a_ji_curr = A_lt(gj_curr, old_g);

            const double h_ij_curr = state.H(i, j, l, t);
            const double h_ji_curr = state.H(j, i, l, t);
            const double h_ij_base = h_ij_curr - a_ij_curr;
            const double h_ji_base = h_ji_curr - a_ji_curr;

            const int gj_prop = pi_prop.assignment(j);
            double a_ij_prop = 0.0;
            double a_ji_prop = 0.0;
            if (opened_new) {
                a_ij_prop = aux_out[idx][gj_prop];
                a_ji_prop = aux_in[idx][gj_prop];
            } else {
                const int g_orig = map_rem_to_orig(cand);
                const int k_orig = map_rem_to_orig(gj_prop);
                a_ij_prop = A_lt(g_orig, k_orig);
                a_ji_prop = A_lt(k_orig, g_orig);
            }

            const double h_ij_prop = h_ij_base + a_ij_prop;
            const double h_ji_prop = h_ji_base + a_ji_prop;

            const double w_ij = state.omega(i, j, l, t);
            const double z_ij = state.z(i, j, l, t, Y);
            const double w_ji = state.omega(j, i, l, t);
            const double z_ji = state.z(j, i, l, t, Y);

            log_lik_diff +=
                ((z_ij * h_ij_prop - 0.5 * w_ij * h_ij_prop * h_ij_prop) -
                 (z_ij * h_ij_curr - 0.5 * w_ij * h_ij_curr * h_ij_curr)) +
                ((z_ji * h_ji_prop - 0.5 * w_ji * h_ji_prop * h_ji_prop) -
                 (z_ji * h_ji_curr - 0.5 * w_ji * h_ji_curr * h_ji_curr));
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

    const double log_alpha = log_lik_diff + log_gnedin_diff + log_cpp_diff + log_exchange_ratio;
    if (std::log(std::max(1e-300, unif(rng))) >= log_alpha) {
        return false;
    }

    // 7. Accepted: update slice block matrices A^{(l,t)} and state.H consistently
    for (std::size_t idx = 0; idx < n_gov; ++idx) {
        const int l = governed_layers[idx];
        auto& A_lt = grid_blocks.slice_block(l, t);

        // Subtract old block contributions for node i
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int gj_old = pi_curr.assignment(j);
            state.H(i, j, l, t) -= A_lt(old_g, gj_old);
            state.H(j, i, l, t) -= A_lt(gj_old, old_g);
        }

        // Resize A_lt cleanly while preserving existing block parameters
        if (rem.cluster_removed) {
            A_lt.on_cluster_removed(rem, old_g);
        } else if (opened_new) {
            const int new_K = K_rem + 1;
            std::vector<double> new_A(static_cast<std::size_t>(new_K) * new_K, mu_A);
            for (int r = 0; r < K_rem; ++r) {
                for (int c = 0; c < K_rem; ++c) {
                    new_A[static_cast<std::size_t>(r) * new_K + c] = A_lt(r, c);
                }
                new_A[static_cast<std::size_t>(K_rem) * new_K + r] = aux_out[idx][r];
                new_A[static_cast<std::size_t>(r) * new_K + K_rem] = aux_in[idx][r];
            }
            new_A[static_cast<std::size_t>(K_rem) * new_K + K_rem] = aux_self[idx];
            A_lt.set_matrix(new_K, std::move(new_A));
        }

        // Add new block contributions for node i
        const int new_g = pi_prop.assignment(i);
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            const int gj_new = pi_prop.assignment(j);
            state.H(i, j, l, t) += A_lt(new_g, gj_new);
            state.H(j, i, l, t) += A_lt(gj_new, new_g);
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
          rng_(seed) {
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

        // 1. Polya-Gamma auxiliary variables
        state_.sample_polya_gamma(Y_, rng_);

        // 2. Slice block log-intensities A^{(l,t)}
        grid_blocks_.update_all_blocks(Y_, state_, rng_);

        // 3. Constrained node degree propensities a^{out}, a^{in}
        degrees_.update(Y_, state_, rng_);

        // 4. CRT latent counts and dispersion parameter r
        state_.sample_crt_and_dispersion(Y_, rng_);

        // 5. Grid partition updates with scale-invariant CPP penalties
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
                for (int l = 0; l < L; ++l) {
                    std::vector<std::pair<int, int>> slices;
                    slices.reserve(T - t_start);
                    for (int t = t_start; t < T; ++t) {
                        slices.emplace_back(l, t);
                    }
                    std::vector<const partitions::GnedinPartition*> nbrs;
                    std::vector<double> strengths;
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
                break;
            }

            case predictors::PartitionIndexingMode::PerTime: {
                std::vector<int> all_layers(L);
                std::iota(all_layers.begin(), all_layers.end(), 0);

                for (int t = t_start; t < T; ++t) {
                    std::vector<std::pair<int, int>> slices;
                    slices.reserve(L);
                    for (int l = 0; l < L; ++l) {
                        slices.emplace_back(l, t);
                    }

                    auto& pi_t = grid_blocks_.partition(t);
                    const auto* pi_prev = (t > t_start) ? &grid_blocks_.partition(t - 1) : nullptr;
                    const auto* pi_next = (t + 1 < T) ? &grid_blocks_.partition(t + 1) : nullptr;

                    std::vector<const partitions::GnedinPartition*> nbrs;
                    std::vector<double> strengths;
                    if (psi_T_ > 0.0) {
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
                        ++rgsm_attempted_;
                    }
                    if (update_grid_partition(
                            Y_, grid_blocks_, t, slices, state_, move_cfg_, rng_, nbrs, strengths)) {
                        ++rgsm_accepted_;
                    }

                    if (psi_T_ > 0.0 && pi_next != nullptr) {
                        exchange_move_temporal_normalizer(
                            Y_, grid_blocks_, t, all_layers,
                            pi_t, pi_prev, pi_next, psi_T_, state_, rng_);
                    }
                }
                break;
            }

            case predictors::PartitionIndexingMode::PerLayerTime: {
                for (int l = 0; l < L; ++l) {
                    const std::vector<int> single_layer = {l};
                    for (int t = t_start; t < T; ++t) {
                        const int p_idx = grid_blocks_.partition_index(l, t);
                        const std::vector<std::pair<int, int>> single_slice = {{l, t}};

                        auto& pi_lt = grid_blocks_.partition_at(l, t);
                        const auto* pi_prev = (t > t_start) ? &grid_blocks_.partition_at(l, t - 1) : nullptr;
                        const auto* pi_next = (t + 1 < T) ? &grid_blocks_.partition_at(l, t + 1) : nullptr;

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
                            ++rgsm_attempted_;
                        }
                        if (update_grid_partition(
                                Y_, grid_blocks_, p_idx, single_slice, state_, move_cfg_, rng_,
                                all_nbrs, all_strengths)) {
                            ++rgsm_accepted_;
                        }

                        if (psi_T_ > 0.0 && pi_next != nullptr) {
                            exchange_move_temporal_normalizer(
                                Y_, grid_blocks_, t, single_layer,
                                pi_lt, pi_prev, pi_next, psi_T_, state_, rng_,
                                layer_neighbors, psi_L_);
                        }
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
    int rgsm_accepted_ = 0;
    int rgsm_attempted_ = 0;
};

}  // namespace cdbn::inference