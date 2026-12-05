#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/inference/partition_moves.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/array_normal_shock.hpp"
#include "cdbn/predictors/degree_effect.hpp"
#include "cdbn/predictors/grid_block_effect.hpp"
#include "cdbn/predictors/intercept_effect.hpp"
#include "cdbn/predictors/mltr_effect.hpp"

namespace cdbn::inference {

/**
 * @brief Configuration covering all Chapter 5 tensor regression and community architectures:
 *  - Sec. 5.1a (Pure NB-MLTR): use_mltr=true, all others false
 *  - Sec. 5.1b (NB-MLTR + intercept): use_intercept=true, use_mltr=true
 *  - Sec. 5.2.1 (Dynamic block intercept + node-level MLTR): use_blocks=true, use_mltr=true
 *  - Sec. 5.2.2 (Homogeneous intercept + Block-MLTR): use_intercept=true, use_block_mltr=true
 *  - Sec. 5.2.3 (Joint dynamic block intercept + Block-MLTR): use_blocks=true, use_block_mltr=true
 *  - Sec. 5.4 Eq. (5.2) (Unified NB-DC-SBM-MLTR + Array-Normal): use_degrees=true, use_blocks=true,
 *    use_mltr=true, use_array_normal=true
 */
struct TensorRegressionConfig {
    bool use_degrees = true;
    bool use_intercept = false;
    bool use_blocks = true;
    bool use_mltr = true;
    bool use_block_mltr = false;
    bool use_array_normal = true;

    int t_start = 1;
    double gamma = 0.5;
    double c_T = 1.0;

    // Degree & block priors
    double sigma_a = 1.0;
    double mu_A = 0.0;
    double sigma_A = 2.0;

    // Dispersion prior r ~ Gamma(a_r, b_r)
    double a_r = 1.0;
    double b_r = 1.0;
    double initial_r = 1.0;

    // Homogeneous intercept priors
    double m0 = 0.0;
    double sigma_mu0 = 5.0;
    double sigma_alpha = 1.0;
    double sigma_delta = 1.0;

    // MLTR priors
    double rho_B1 = -1.0;
    double sigma_B1 = 0.25;
    double rho_B2 = -1.0;
    double sigma_B2 = 0.25;
    double rho_B3 = 1.0;
    double sigma_B3 = 0.5;

    // Array-Normal Inverse-Wishart priors & PCG tolerances
    double nu1 = -1.0;
    double nu2 = -1.0;
    double nu3 = -1.0;
    double scale_U_init = 0.1;
    double pcg_tol = 1e-6;
    int pcg_max_iter = 200;

    PartitionMoveConfig move_cfg{};
};

/**
 * @brief Posterior sample container for Chapter 5 models.
 */
struct TensorRegressionTrace {
    int N = 0;
    int L = 0;
    int T = 0;
    int t_start = 1;

    std::vector<std::vector<std::vector<int>>> partitions;  // [sample][t][i]
    std::vector<std::vector<int>> K;                        // [sample][t]
    std::vector<std::vector<double>> a_out;                 // [sample][i]
    std::vector<std::vector<double>> a_in;                  // [sample][j]
    std::vector<double> mu0;                                // [sample]
    std::vector<std::vector<double>> alpha;                 // [sample][l]
    std::vector<std::vector<double>> delta;                 // [sample][t_off]
    std::vector<std::vector<std::vector<double>>> A;        // [sample][l*T + t][K_t * K_t]
    std::vector<std::vector<double>> B1;                    // [sample][N * N]
    std::vector<std::vector<double>> B2;                    // [sample][N * N]
    std::vector<std::vector<double>> B3;                    // [sample][L * L]
    std::vector<std::vector<std::vector<double>>> B1_block; // [sample][t_off][K_t * K_{t-1}]
    std::vector<std::vector<std::vector<double>>> B2_block; // [sample][t_off][K_t * K_{t-1}]
    std::vector<std::vector<double>> U;                     // [sample][N * N * L * T_eff]
    std::vector<std::vector<double>> Sigma1;                // [sample][N * N]
    std::vector<std::vector<double>> Sigma2;                // [sample][N * N]
    std::vector<std::vector<double>> Sigma3;                // [sample][L * L]
    std::vector<double> r;                                  // [sample]
    std::vector<double> log_likelihood;                     // [sample]
    double rgsm_acceptance_rate = 0.0;
};

/**
 * @brief Block-wise Polya-Gamma & CRT Gibbs sampler for Chapter 5 models
 * (Sections 5.1, 5.2, 5.3, and 5.4).
 */
class TensorRegressionSampler {
public:
    TensorRegressionSampler(const data::NetworkTensor& Y,
                            TensorRegressionConfig cfg = TensorRegressionConfig{},
                            std::uint64_t seed = 42,
                            std::vector<double> custom_X = {})
        : Y_(Y),
          cfg_(cfg),
          state_(Y.N(), Y.L(), Y.T(), cfg.a_r, cfg.b_r, cfg.initial_r, cfg.t_start),
          degrees_(Y.N(), 1, cfg.sigma_a, false),
          intercept_(Y.L(), Y.T(), cfg.t_start, cfg.m0, cfg.sigma_mu0, cfg.sigma_alpha, cfg.sigma_delta),
          grid_blocks_(Y.N(), Y.L(), Y.T(), predictors::PartitionIndexingMode::PerTime,
                       cfg.gamma, cfg.mu_A, cfg.sigma_A, cfg.t_start),
          psi_T_(partitions::calibrate_psi_time(Y.N(), cfg.c_T)),
          rng_(seed) {
        if (cfg_.use_mltr && cfg_.use_block_mltr) {
            throw std::invalid_argument("Choose either node-level MLTR or Block-MLTR, not both");
        }
        if (cfg_.use_block_mltr && cfg_.t_start < 1) {
            throw std::invalid_argument("Block-MLTR lag-1 operator requires t_start >= 1");
        }

        std::vector<double> X_buf = std::move(custom_X);
        if ((cfg_.use_mltr || cfg_.use_block_mltr) && X_buf.empty()) {
            if (cfg_.t_start < 1) {
                throw std::invalid_argument(
                    "Default lag-1 covariates X_t = log(Y_{t-1} + 1) require t_start >= 1");
            }
            X_buf = Y_.compute_lagged_log_covariates();
        }

        if (cfg_.use_mltr) {
            mltr_ = std::make_unique<predictors::MLTREffect>(
                Y_.N(), Y_.L(), Y_.T(), std::move(X_buf), cfg_.t_start,
                cfg_.rho_B1, cfg_.sigma_B1, cfg_.rho_B2, cfg_.sigma_B2, cfg_.rho_B3, cfg_.sigma_B3);
        } else if (cfg_.use_block_mltr) {
            block_mltr_ = std::make_unique<predictors::BlockMLTREffect>(
                Y_.N(), Y_.L(), Y_.T(), std::move(X_buf), cfg_.t_start,
                cfg_.sigma_B1, cfg_.sigma_B2, cfg_.rho_B3, cfg_.sigma_B3);
        }

        if (cfg_.use_array_normal) {
            shock_ = std::make_unique<predictors::ArrayNormalShock>(
                Y_.N(), Y_.L(), Y_.T(), cfg_.t_start,
                cfg_.nu1, cfg_.nu2, cfg_.nu3, cfg_.scale_U_init,
                cfg_.pcg_tol, cfg_.pcg_max_iter);
        }

        if (has_dynamic_partitions()) {
            grid_blocks_.initialize_from_prior(cfg_.gamma, rng_);
        }
        rebuild_predictor();
    }

    const TensorRegressionConfig& config() const noexcept { return cfg_; }
    const AugmentationState& state() const noexcept { return state_; }
    const predictors::GridBlockEffect& grid_blocks() const noexcept { return grid_blocks_; }

    void set_initial_partitions(const std::vector<std::vector<int>>& init_parts) {
        if (static_cast<int>(init_parts.size()) != Y_.T()) {
            throw std::invalid_argument("Expected T time-indexed initial partitions");
        }
        for (int t = 0; t < Y_.T(); ++t) {
            grid_blocks_.set_partition_assignments(t, init_parts[t]);
        }
        rebuild_predictor();
    }

    /**
     * @brief Continuous-parameter warm-up step keeping K_t = 1 fixed.
     */
    void step_continuous_only() {
        state_.sample_polya_gamma(Y_, rng_);

        if (cfg_.use_degrees) {
            degrees_.update(Y_, state_, rng_);
        }
        if (cfg_.use_intercept) {
            intercept_.update(Y_, state_, rng_);
        }
        if (cfg_.use_blocks) {
            grid_blocks_.update_all_blocks(Y_, state_, rng_);
        }
        if (mltr_) {
            mltr_->update(Y_, state_, rng_);
        }
        if (block_mltr_) {
            block_mltr_->update(Y_, collect_time_partitions(), state_, rng_);
        }
        if (shock_) {
            shock_->update(Y_, state_, rng_);
        }

        state_.sample_crt_and_dispersion(Y_, rng_);
    }

    /**
     * @brief One full block-wise Polya-Gamma + CRT + causal CPP Gibbs sweep.
     */
    void step() {
        state_.sample_polya_gamma(Y_, rng_);

        if (cfg_.use_degrees) {
            degrees_.update(Y_, state_, rng_);
        }
        if (cfg_.use_intercept) {
            intercept_.update(Y_, state_, rng_);
        }
        if (cfg_.use_blocks) {
            grid_blocks_.update_all_blocks(Y_, state_, rng_);
        }
        if (mltr_) {
            mltr_->update(Y_, state_, rng_);
        }
        if (block_mltr_) {
            block_mltr_->update(Y_, collect_time_partitions(), state_, rng_);
        }
        if (shock_) {
            shock_->update(Y_, state_, rng_);
        }

        if (cfg_.use_blocks) {
            update_causal_time_partitions_with_blocks();
            if (block_mltr_) {
                block_mltr_->update(Y_, collect_time_partitions(), state_, rng_);
            }
        } else if (cfg_.use_block_mltr) {
            update_causal_time_partitions_block_mltr_only();
            block_mltr_->update(Y_, collect_time_partitions(), state_, rng_);
        }

        state_.sample_crt_and_dispersion(Y_, rng_);
    }

    TensorRegressionTrace run(int n_samples, int burn_in = 500, int thin = 1) {
        if (n_samples < 1 || burn_in < 0 || thin < 1) {
            throw std::invalid_argument("Invalid MCMC iteration counts in TensorRegressionSampler::run");
        }

        rgsm_accepted_ = 0;
        rgsm_attempted_ = 0;

        for (int b = 0; b < burn_in; ++b) {
            step();
        }

        TensorRegressionTrace trace;
        trace.N = Y_.N();
        trace.L = Y_.L();
        trace.T = Y_.T();
        trace.t_start = cfg_.t_start;

        trace.partitions.reserve(n_samples);
        trace.K.reserve(n_samples);
        trace.a_out.reserve(n_samples);
        trace.a_in.reserve(n_samples);
        trace.mu0.reserve(n_samples);
        trace.alpha.reserve(n_samples);
        trace.delta.reserve(n_samples);
        trace.A.reserve(n_samples);
        trace.B1.reserve(n_samples);
        trace.B2.reserve(n_samples);
        trace.B3.reserve(n_samples);
        trace.B1_block.reserve(n_samples);
        trace.B2_block.reserve(n_samples);
        trace.U.reserve(n_samples);
        trace.Sigma1.reserve(n_samples);
        trace.Sigma2.reserve(n_samples);
        trace.Sigma3.reserve(n_samples);
        trace.r.reserve(n_samples);
        trace.log_likelihood.reserve(n_samples);

        for (int s = 0; s < n_samples; ++s) {
            for (int th = 0; th < thin; ++th) {
                step();
            }

            std::vector<std::vector<int>> parts_t(Y_.T());
            std::vector<int> k_t(Y_.T(), 1);
            for (int t = 0; t < Y_.T(); ++t) {
                parts_t[t] = grid_blocks_.partition(t).assignments();
                k_t[t] = grid_blocks_.partition(t).K();
            }
            trace.partitions.push_back(std::move(parts_t));
            trace.K.push_back(std::move(k_t));

            trace.a_out.push_back(degrees_.raw_out());
            trace.a_in.push_back(degrees_.raw_in());
            trace.mu0.push_back(intercept_.mu0());
            trace.alpha.push_back(intercept_.alpha());
            trace.delta.push_back(intercept_.delta());

            std::vector<std::vector<double>> slices_A;
            slices_A.reserve(static_cast<std::size_t>(Y_.L()) * Y_.T());
            for (int l = 0; l < Y_.L(); ++l) {
                for (int t = 0; t < Y_.T(); ++t) {
                    slices_A.push_back(grid_blocks_.slice_block(l, t).raw_matrix());
                }
            }
            trace.A.push_back(std::move(slices_A));

            if (mltr_) {
                trace.B1.push_back(mltr_->B1());
                trace.B2.push_back(mltr_->B2());
                trace.B3.push_back(mltr_->B3());
            } else if (block_mltr_) {
                trace.B1_block.push_back(block_mltr_->B1_slices());
                trace.B2_block.push_back(block_mltr_->B2_slices());
                trace.B3.push_back(block_mltr_->B3());
            }

            if (shock_) {
                trace.U.push_back(shock_->raw_U());
                trace.Sigma1.push_back(shock_->Sigma1());
                trace.Sigma2.push_back(shock_->Sigma2());
                trace.Sigma3.push_back(shock_->Sigma3());
            }

            trace.r.push_back(state_.r());
            trace.log_likelihood.push_back(state_.log_likelihood(Y_));
        }

        trace.rgsm_acceptance_rate = (rgsm_attempted_ > 0)
            ? (static_cast<double>(rgsm_accepted_) / static_cast<double>(rgsm_attempted_))
            : 0.0;
        return trace;
    }

private:
    bool has_dynamic_partitions() const noexcept {
        return cfg_.use_blocks || cfg_.use_block_mltr;
    }

    std::vector<partitions::GnedinPartition> collect_time_partitions() const {
        std::vector<partitions::GnedinPartition> parts;
        parts.reserve(Y_.T());
        for (int t = 0; t < Y_.T(); ++t) {
            parts.push_back(grid_blocks_.partition(t));
        }
        return parts;
    }

    void rebuild_predictor() {
        state_.reset_predictor(0.0);
        if (cfg_.use_degrees) {
            degrees_.add_to_predictor(state_);
        }
        if (cfg_.use_intercept) {
            intercept_.add_to_predictor(state_);
        }
        if (cfg_.use_blocks) {
            grid_blocks_.add_to_predictor(state_);
        }
        if (mltr_) {
            mltr_->add_to_predictor(state_);
        }
        if (block_mltr_) {
            block_mltr_->add_to_predictor(collect_time_partitions(), state_);
        }
        if (shock_) {
            shock_->add_to_predictor(state_);
        }
    }

    /**
     * @brief Updates time-indexed partitions Pi_t (t >= t_start) paired with slice block matrices
     * A^{(l,t)} under the causal Markovian CPP prior (Eq. 2.15), including auxiliary exchange moves
     * for Z(Pi_t, psi_T) when t < T - 1.
     */
    void update_causal_time_partitions_with_blocks() {
        const int N = Y_.N();
        const int L = Y_.L();
        const int T = Y_.T();

        for (int t = cfg_.t_start; t < T; ++t) {
            auto& pi_t = grid_blocks_.partition(t);
            const partitions::GnedinPartition* pi_prev = (t > 0) ? &grid_blocks_.partition(t - 1) : nullptr;
            const partitions::GnedinPartition* pi_next = (t + 1 < T) ? &grid_blocks_.partition(t + 1) : nullptr;

            if (L == 1) {
                data::NetworkTensor Y_lt(N, 1, 1);
                AugmentationState st_lt(N, 1, 1, cfg_.a_r, cfg_.b_r, state_.r(), 0);
                for (int i = 0; i < N; ++i) {
                    for (int j = 0; j < N; ++j) {
                        if (i == j) {
                            continue;
                        }
                        Y_lt(i, j, 0, 0) = Y_(i, j, 0, t);
                        st_lt.H(i, j, 0, 0) = state_.H(i, j, 0, t);
                        st_lt.omega(i, j, 0, 0) = state_.omega(i, j, 0, t);
                    }
                }

                auto neal8_penalty = [&](int node_i, int cand_k) -> double {
                    if (psi_T_ <= 0.0) {
                        return 0.0;
                    }
                    double pen = 0.0;
                    if (pi_prev != nullptr) {
                        partitions::ReducedContingencyTable h_prev(pi_t, *pi_prev, node_i);
                        pen -= psi_T_ * h_prev.delta_vi_relative_to_new(
                            cand_k, pi_prev->assignment(node_i));
                    }
                    if (pi_next != nullptr) {
                        partitions::ReducedContingencyTable h_next(pi_t, *pi_next, node_i);
                        pen -= psi_T_ * h_next.delta_vi_relative_to_new(
                            cand_k, pi_next->assignment(node_i));
                    }
                    return pen;
                };

                auto sm_penalty = [&](const partitions::GnedinPartition& pi_new,
                                      const partitions::GnedinPartition& pi_old) -> double {
                    if (psi_T_ <= 0.0) {
                        return 0.0;
                    }
                    double diff = 0.0;
                    if (pi_prev != nullptr) {
                        diff -= psi_T_ * (partitions::variation_of_information(pi_new, *pi_prev) -
                                          partitions::variation_of_information(pi_old, *pi_prev));
                    }
                    if (pi_next != nullptr) {
                        diff -= psi_T_ * (partitions::variation_of_information(*pi_next, pi_new) -
                                          partitions::variation_of_information(*pi_next, pi_old));
                    }
                    return diff;
                };

                auto& A_0t = grid_blocks_.slice_block(0, t);
                neal8_sweep(Y_lt, pi_t, A_0t, st_lt, cfg_.move_cfg.m_aux, rng_, neal8_penalty);
                if (cfg_.move_cfg.do_split_merge) {
                    ++rgsm_attempted_;
                    if (rgsm_split_merge_move(Y_lt, pi_t, A_0t, st_lt,
                                              cfg_.move_cfg.n_rgsm_scans, rng_, sm_penalty)) {
                        ++rgsm_accepted_;
                    }
                }

                for (int i = 0; i < N; ++i) {
                    for (int j = 0; j < N; ++j) {
                        if (i != j) {
                            state_.H(i, j, 0, t) = st_lt.H(i, j, 0, 0);
                        }
                    }
                }
            } else {
                update_multilayer_shared_t_partition(t, pi_t, pi_prev, pi_next);
            }

            // Auxiliary exchange move for intractable Z(pi_t, psi_T) when t < T - 1
            if (psi_T_ > 0.0 && pi_next != nullptr) {
                std::uniform_int_distribution<int> node_dist(0, N - 1);
                const int node_i = node_dist(rng_);

                partitions::GnedinPartition pi_prop = pi_t;
                const partitions::RemoveResult rem = pi_prop.remove_node(node_i);
                const int K_rem = pi_prop.K();
                std::uniform_int_distribution<int> cand_dist(0, K_rem);
                const int cand_k = cand_dist(rng_);
                const bool opened_new = pi_prop.assign_node(node_i, cand_k);

                std::vector<std::vector<double>> aux_out(L, std::vector<double>(K_rem, cfg_.mu_A));
                std::vector<std::vector<double>> aux_in(L, std::vector<double>(K_rem, cfg_.mu_A));
                std::vector<double> aux_self(L, cfg_.mu_A);
                if (opened_new) {
                    std::normal_distribution<double> prior_A(cfg_.mu_A, cfg_.sigma_A);
                    for (int l = 0; l < L; ++l) {
                        for (int c = 0; c < K_rem; ++c) {
                            aux_out[l][c] = prior_A(rng_);
                            aux_in[l][c] = prior_A(rng_);
                        }
                        aux_self[l] = prior_A(rng_);
                    }
                }

                const int g_curr_i = pi_t.assignment(node_i);
                double log_lik_diff = 0.0;
                for (int j = 0; j < N; ++j) {
                    if (j == node_i) {
                        continue;
                    }
                    const int g_curr_j = pi_t.assignment(j);
                    const int g_prop_j = pi_prop.assignment(j);
                    for (int l = 0; l < L; ++l) {
                        const auto& A_lt = grid_blocks_.slice_block(l, t);
                        const double a_curr_ij = A_lt(g_curr_i, g_curr_j);
                        const double a_curr_ji = A_lt(g_curr_j, g_curr_i);

                        const double h_base_ij = state_.H(node_i, j, l, t) - a_curr_ij;
                        const double h_base_ji = state_.H(j, node_i, l, t) - a_curr_ji;

                        double a_prop_ij = 0.0;
                        double a_prop_ji = 0.0;
                        if (opened_new) {
                            a_prop_ij = aux_out[l][g_prop_j];
                            a_prop_ji = aux_in[l][g_prop_j];
                        } else {
                            const int r_old_i = (rem.cluster_removed && cand_k == rem.old_cluster)
                                ? rem.swapped_from : cand_k;
                            const int r_old_j = (rem.cluster_removed && g_prop_j == rem.old_cluster)
                                ? rem.swapped_from : g_prop_j;
                            a_prop_ij = A_lt(r_old_i, r_old_j);
                            a_prop_ji = A_lt(r_old_j, r_old_i);
                        }

                        const double h_prop_ij = h_base_ij + a_prop_ij;
                        const double h_prop_ji = h_base_ji + a_prop_ji;
                        const double h_curr_ij = state_.H(node_i, j, l, t);
                        const double h_curr_ji = state_.H(j, node_i, l, t);

                        const double w_ij = state_.omega(node_i, j, l, t);
                        const double z_ij = state_.z(node_i, j, l, t, Y_);
                        const double w_ji = state_.omega(j, node_i, l, t);
                        const double z_ji = state_.z(j, node_i, l, t, Y_);

                        const double ll_prop = (z_ij * h_prop_ij - 0.5 * w_ij * h_prop_ij * h_prop_ij) +
                                               (z_ji * h_prop_ji - 0.5 * w_ji * h_prop_ji * h_prop_ji);
                        const double ll_curr = (z_ij * h_curr_ij - 0.5 * w_ij * h_curr_ij * h_curr_ij) +
                                               (z_ji * h_curr_ji - 0.5 * w_ji * h_curr_ji * h_curr_ji);
                        log_lik_diff += (ll_prop - ll_curr);
                    }
                }

                double log_prior_diff = pi_prop.log_eppf() - pi_t.log_eppf();
                if (pi_prev != nullptr) {
                    log_prior_diff -= psi_T_ * (partitions::variation_of_information(pi_prop, *pi_prev) -
                                                partitions::variation_of_information(pi_t, *pi_prev));
                }
                log_prior_diff -= psi_T_ * (partitions::variation_of_information(*pi_next, pi_prop) -
                                            partitions::variation_of_information(*pi_next, pi_t));

                const partitions::GnedinPartition pi_aux =
                    partitions::GnedinPartition::sample_prior(N, cfg_.gamma, rng_);
                const double log_exch =
                    -psi_T_ * (partitions::variation_of_information(pi_aux, pi_t) -
                               partitions::variation_of_information(pi_aux, pi_prop));

                std::uniform_real_distribution<double> unif(0.0, 1.0);
                if (std::log(std::max(1e-300, unif(rng_))) < (log_lik_diff + log_prior_diff + log_exch)) {
                    for (int j = 0; j < N; ++j) {
                        if (j == node_i) {
                            continue;
                        }
                        const int g_curr_j = pi_t.assignment(j);
                        for (int l = 0; l < L; ++l) {
                            const auto& A_lt = grid_blocks_.slice_block(l, t);
                            state_.H(node_i, j, l, t) -= A_lt(g_curr_i, g_curr_j);
                            state_.H(j, node_i, l, t) -= A_lt(g_curr_j, g_curr_i);
                        }
                    }

                    pi_t = std::move(pi_prop);
                    for (int l = 0; l < L; ++l) {
                        auto& A_lt = grid_blocks_.slice_block(l, t);
                        if (rem.cluster_removed) {
                            A_lt.on_cluster_removed(rem);
                        }
                        if (opened_new) {
                            A_lt.on_cluster_added(aux_out[l], aux_in[l], aux_self[l]);
                        }
                    }

                    const int g_new_i = pi_t.assignment(node_i);
                    for (int j = 0; j < N; ++j) {
                        if (j == node_i) {
                            continue;
                        }
                        const int g_new_j = pi_t.assignment(j);
                        for (int l = 0; l < L; ++l) {
                            const auto& A_lt = grid_blocks_.slice_block(l, t);
                            state_.H(node_i, j, l, t) += A_lt(g_new_i, g_new_j);
                            state_.H(j, node_i, l, t) += A_lt(g_new_j, g_new_i);
                        }
                    }
                }
            }
        }
    }

    /**
     * @brief Multi-layer partition update at time t when L > 1 and Pi_t is shared across layers.
     */
    void update_multilayer_shared_t_partition(int t,
                                              partitions::GnedinPartition& pi_t,
                                              const partitions::GnedinPartition* pi_prev,
                                              const partitions::GnedinPartition* pi_next) {
        const int N = Y_.N();
        const int L = Y_.L();
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        std::normal_distribution<double> std_norm(0.0, 1.0);
        const double mu_A = cfg_.mu_A;
        const double sigma_A = cfg_.sigma_A;

        for (int i = 0; i < N; ++i) {
            const int old_g = pi_t.assignment(i);
            const bool was_singleton = (pi_t.cluster_size(old_g) == 1);

            std::vector<std::vector<double>> saved_out(L);
            std::vector<std::vector<double>> saved_in(L);
            std::vector<double> saved_self(L, mu_A);

            if (was_singleton) {
                const int K_old = pi_t.K();
                for (int l = 0; l < L; ++l) {
                    const auto& A_lt = grid_blocks_.slice_block(l, t);
                    saved_self[l] = A_lt(old_g, old_g);
                    for (int c = 0; c < K_old; ++c) {
                        if (c == old_g) {
                            continue;
                        }
                        saved_out[l].push_back(A_lt(old_g, c));
                        saved_in[l].push_back(A_lt(c, old_g));
                    }
                }
            }

            // Subtract node i's current block contributions from state_.H
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int gj = pi_t.assignment(j);
                for (int l = 0; l < L; ++l) {
                    const auto& A_lt = grid_blocks_.slice_block(l, t);
                    state_.H(i, j, l, t) -= A_lt(old_g, gj);
                    state_.H(j, i, l, t) -= A_lt(gj, old_g);
                }
            }

            std::unique_ptr<partitions::ReducedContingencyTable> h_prev;
            std::unique_ptr<partitions::ReducedContingencyTable> h_next;
            if (psi_T_ > 0.0 && pi_prev != nullptr) {
                h_prev = std::make_unique<partitions::ReducedContingencyTable>(pi_t, *pi_prev, i);
            }
            if (psi_T_ > 0.0 && pi_next != nullptr) {
                h_next = std::make_unique<partitions::ReducedContingencyTable>(pi_t, *pi_next, i);
            }

            const partitions::RemoveResult rem = pi_t.remove_node(i);
            if (rem.cluster_removed) {
                for (int l = 0; l < L; ++l) {
                    grid_blocks_.slice_block(l, t).on_cluster_removed(rem);
                }
            }

            const int K_rem = pi_t.K();
            const int m_aux = cfg_.move_cfg.m_aux;
            const int n_cand = K_rem + m_aux;

            // Draw auxiliary block parameters for candidate new clusters
            std::vector<std::vector<std::vector<double>>> aux_out(
                m_aux, std::vector<std::vector<double>>(L, std::vector<double>(K_rem, mu_A)));
            std::vector<std::vector<std::vector<double>>> aux_in(
                m_aux, std::vector<std::vector<double>>(L, std::vector<double>(K_rem, mu_A)));
            std::vector<std::vector<double>> aux_self(m_aux, std::vector<double>(L, mu_A));

            for (int m = 0; m < m_aux; ++m) {
                for (int l = 0; l < L; ++l) {
                    if (m == 0 && was_singleton) {
                        aux_self[m][l] = saved_self[l];
                        int idx_c = 0;
                        for (int c = 0; c < K_rem; ++c) {
                            if (rem.cluster_removed && rem.swapped_from != old_g && c == old_g) {
                                aux_out[m][l][c] = saved_out[l].back();
                                aux_in[m][l][c] = saved_in[l].back();
                            } else {
                                aux_out[m][l][c] = saved_out[l][idx_c];
                                aux_in[m][l][c] = saved_in[l][idx_c];
                                ++idx_c;
                            }
                        }
                    } else {
                        aux_self[m][l] = mu_A + sigma_A * std_norm(rng_);
                        for (int c = 0; c < K_rem; ++c) {
                            aux_out[m][l][c] = mu_A + sigma_A * std_norm(rng_);
                            aux_in[m][l][c] = mu_A + sigma_A * std_norm(rng_);
                        }
                    }
                }
            }

            std::vector<double> log_weights(n_cand, 0.0);
            const double exist_factor = static_cast<double>(N - 1 - K_rem) + cfg_.gamma;
            const double new_weight =
                (static_cast<double>(K_rem) * (static_cast<double>(K_rem) - cfg_.gamma)) /
                static_cast<double>(m_aux);

            for (int cand = 0; cand < n_cand; ++cand) {
                double lw = (cand < K_rem)
                    ? std::log(static_cast<double>(pi_t.cluster_size(cand) + 1) * exist_factor)
                    : std::log(std::max(1e-300, new_weight));

                if (h_prev) {
                    lw -= psi_T_ * h_prev->delta_vi_relative_to_new(cand, pi_prev->assignment(i));
                }
                if (h_next) {
                    lw -= psi_T_ * h_next->delta_vi_relative_to_new(cand, pi_next->assignment(i));
                }

                for (int j = 0; j < N; ++j) {
                    if (i == j) {
                        continue;
                    }
                    const int gj = pi_t.assignment(j);
                    for (int l = 0; l < L; ++l) {
                        const auto& A_lt = grid_blocks_.slice_block(l, t);
                        const double a_ij = (cand < K_rem) ? A_lt(cand, gj) : aux_out[cand - K_rem][l][gj];
                        const double a_ji = (cand < K_rem) ? A_lt(gj, cand) : aux_in[cand - K_rem][l][gj];

                        const double h_ij = state_.H(i, j, l, t) + a_ij;
                        const double h_ji = state_.H(j, i, l, t) + a_ji;
                        const double w_ij = state_.omega(i, j, l, t);
                        const double z_ij = state_.z(i, j, l, t, Y_);
                        const double w_ji = state_.omega(j, i, l, t);
                        const double z_ji = state_.z(j, i, l, t, Y_);

                        lw += (z_ij * h_ij - 0.5 * w_ij * h_ij * h_ij) +
                              (z_ji * h_ji - 0.5 * w_ji * h_ji * h_ji);
                    }
                }
                log_weights[cand] = lw;
            }

            const double max_lw = *std::max_element(log_weights.begin(), log_weights.end());
            double sum_exp = 0.0;
            for (double& lw : log_weights) {
                lw = std::exp(lw - max_lw);
                sum_exp += lw;
            }
            const double u_draw = unif(rng_) * sum_exp;
            double cum = 0.0;
            int chosen = n_cand - 1;
            for (int cand = 0; cand < n_cand; ++cand) {
                cum += log_weights[cand];
                if (u_draw <= cum) {
                    chosen = cand;
                    break;
                }
            }

            if (chosen < K_rem) {
                pi_t.assign_node(i, chosen);
            } else {
                const int m = chosen - K_rem;
                pi_t.assign_node(i, K_rem);
                for (int l = 0; l < L; ++l) {
                    grid_blocks_.slice_block(l, t).on_cluster_added(
                        aux_out[m][l], aux_in[m][l], aux_self[m][l]);
                }
            }

            const int final_g = pi_t.assignment(i);
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                const int gj = pi_t.assignment(j);
                for (int l = 0; l < L; ++l) {
                    const auto& A_lt = grid_blocks_.slice_block(l, t);
                    state_.H(i, j, l, t) += A_lt(final_g, gj);
                    state_.H(j, i, l, t) += A_lt(gj, final_g);
                }
            }
        }
    }

    /**
     * @brief Neal Algorithm 8 partition sweep for Model 5.2.2 (use_blocks=false, use_block_mltr=true)
     * where Pi_t enters H_t exclusively through the block-reduced multilinear tensor operator.
     */
    void update_causal_time_partitions_block_mltr_only() {
        const int N = Y_.N();
        const int L = Y_.L();
        const int T = Y_.T();
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        std::normal_distribution<double> std_norm(0.0, 1.0);

        for (int t = cfg_.t_start; t < T; ++t) {
            const int t_off = t - cfg_.t_start;
            auto& pi_t = grid_blocks_.partition(t);
            const auto& pi_prev = grid_blocks_.partition(t - 1);
            const partitions::GnedinPartition* pi_next =
                (t + 1 < T) ? &grid_blocks_.partition(t + 1) : nullptr;
            const int Kprev = pi_prev.K();

            for (int i = 0; i < N; ++i) {
                const int old_g = pi_t.assignment(i);
                const bool was_singleton = (pi_t.cluster_size(old_g) == 1);

                std::vector<double> saved_b1_row(Kprev, 0.0);
                std::vector<double> saved_b2_row(Kprev, 0.0);
                if (was_singleton) {
                    for (int gp = 0; gp < Kprev; ++gp) {
                        saved_b1_row[gp] = block_mltr_->B1_slices()[t_off][
                            static_cast<std::size_t>(old_g) * Kprev + gp];
                        saved_b2_row[gp] = block_mltr_->B2_slices()[t_off][
                            static_cast<std::size_t>(old_g) * Kprev + gp];
                    }
                }

                // Build reduced contingency tables before remove_node(i) invalidates assignment(i)
                std::unique_ptr<partitions::ReducedContingencyTable> h_prev;
                std::unique_ptr<partitions::ReducedContingencyTable> h_next;
                if (psi_T_ > 0.0) {
                    h_prev = std::make_unique<partitions::ReducedContingencyTable>(pi_t, pi_prev, i);
                    if (pi_next != nullptr) {
                        h_next = std::make_unique<partitions::ReducedContingencyTable>(pi_t, *pi_next, i);
                    }
                }

                // Subtract current Block-MLTR contribution at time t from state_.H
                for (int u = 0; u < N; ++u) {
                    for (int v = 0; v < N; ++v) {
                        if (u != v) {
                            for (int l = 0; l < L; ++l) {
                                state_.H(u, v, l, t) -= block_mltr_->M(u, v, l, t_off);
                            }
                        }
                    }
                }

                // Capture current B1_t, B2_t rows before removal
                const std::vector<double> B1_before = block_mltr_->B1_slices()[t_off];
                const std::vector<double> B2_before = block_mltr_->B2_slices()[t_off];

                const partitions::RemoveResult rem = pi_t.remove_node(i);
                const int K_rem = pi_t.K();

                std::vector<double> B1_rem(static_cast<std::size_t>(K_rem) * Kprev, 0.0);
                std::vector<double> B2_rem(static_cast<std::size_t>(K_rem) * Kprev, 0.0);
                for (int r_new = 0; r_new < K_rem; ++r_new) {
                    const int r_old = (rem.cluster_removed && r_new == old_g) ? rem.swapped_from : r_new;
                    for (int gp = 0; gp < Kprev; ++gp) {
                        B1_rem[static_cast<std::size_t>(r_new) * Kprev + gp] =
                            B1_before[static_cast<std::size_t>(r_old) * Kprev + gp];
                        B2_rem[static_cast<std::size_t>(r_new) * Kprev + gp] =
                            B2_before[static_cast<std::size_t>(r_old) * Kprev + gp];
                    }
                }

                const int m_aux = cfg_.move_cfg.m_aux;
                const int n_cand = K_rem + m_aux;
                std::vector<std::vector<double>> aux_b1(m_aux, std::vector<double>(Kprev, 0.0));
                std::vector<std::vector<double>> aux_b2(m_aux, std::vector<double>(Kprev, 0.0));

                for (int m = 0; m < m_aux; ++m) {
                    if (m == 0 && was_singleton) {
                        aux_b1[m] = saved_b1_row;
                        aux_b2[m] = saved_b2_row;
                    } else {
                        for (int gp = 0; gp < Kprev; ++gp) {
                            aux_b1[m][gp] = block_mltr_->sigma_B1() * std_norm(rng_);
                            aux_b2[m][gp] = block_mltr_->sigma_B2() * std_norm(rng_);
                        }
                    }
                }

                std::vector<double> log_weights(n_cand, 0.0);
                const double exist_factor = static_cast<double>(N - 1 - K_rem) + cfg_.gamma;
                const double new_weight =
                    (static_cast<double>(K_rem) * (static_cast<double>(K_rem) - cfg_.gamma)) /
                    static_cast<double>(m_aux);

                for (int cand = 0; cand < n_cand; ++cand) {
                    const int K_cand = (cand < K_rem) ? K_rem : (K_rem + 1);
                    std::vector<double> B1_cand = B1_rem;
                    std::vector<double> B2_cand = B2_rem;
                    if (cand >= K_rem) {
                        const int m = cand - K_rem;
                        B1_cand.insert(B1_cand.end(), aux_b1[m].begin(), aux_b1[m].end());
                        B2_cand.insert(B2_cand.end(), aux_b2[m].begin(), aux_b2[m].end());
                    }

                    const std::vector<double> M_block = block_mltr_->compute_block_predictor_tensor(
                        t_off, K_cand, B1_cand, B2_cand, pi_prev);

                    double lw = (cand < K_rem)
                        ? std::log(static_cast<double>(pi_t.cluster_size(cand) + 1) * exist_factor)
                        : std::log(std::max(1e-300, new_weight));

                    if (h_prev) {
                        lw -= psi_T_ * h_prev->delta_vi_relative_to_new(cand, pi_prev.assignment(i));
                    }
                    if (h_next) {
                        lw -= psi_T_ * h_next->delta_vi_relative_to_new(cand, pi_next->assignment(i));
                    }

                    const int ci = (cand < K_rem) ? cand : K_rem;
                    for (int j = 0; j < N; ++j) {
                        if (i == j) {
                            continue;
                        }
                        const int cj = pi_t.assignment(j);
                        for (int l = 0; l < L; ++l) {
                            const double m_ij =
                                M_block[(static_cast<std::size_t>(ci) * K_cand + cj) * L + l];
                            const double m_ji =
                                M_block[(static_cast<std::size_t>(cj) * K_cand + ci) * L + l];
                            const double h_ij = state_.H(i, j, l, t) + m_ij;
                            const double h_ji = state_.H(j, i, l, t) + m_ji;
                            const double w_ij = state_.omega(i, j, l, t);
                            const double z_ij = state_.z(i, j, l, t, Y_);
                            const double w_ji = state_.omega(j, i, l, t);
                            const double z_ji = state_.z(j, i, l, t, Y_);

                            lw += (z_ij * h_ij - 0.5 * w_ij * h_ij * h_ij) +
                                  (z_ji * h_ji - 0.5 * w_ji * h_ji * h_ji);
                        }
                    }
                    log_weights[cand] = lw;
                }

                const double max_lw = *std::max_element(log_weights.begin(), log_weights.end());
                double sum_exp = 0.0;
                for (double& lw : log_weights) {
                    lw = std::exp(lw - max_lw);
                    sum_exp += lw;
                }
                const double u_draw = unif(rng_) * sum_exp;
                double cum = 0.0;
                int chosen = n_cand - 1;
                for (int cand = 0; cand < n_cand; ++cand) {
                    cum += log_weights[cand];
                    if (u_draw <= cum) {
                        chosen = cand;
                        break;
                    }
                }

                if (chosen < K_rem) {
                    pi_t.assign_node(i, chosen);
                } else {
                    pi_t.assign_node(i, K_rem);
                }

                block_mltr_->sync_dimensions_and_recompute(collect_time_partitions());
                for (int u = 0; u < N; ++u) {
                    for (int v = 0; v < N; ++v) {
                        if (u != v) {
                            for (int l = 0; l < L; ++l) {
                                state_.H(u, v, l, t) += block_mltr_->M(u, v, l, t_off);
                            }
                        }
                    }
                }
            }
        }
    }

    data::NetworkTensor Y_;
    TensorRegressionConfig cfg_;
    AugmentationState state_;
    predictors::DegreeEffect degrees_;
    predictors::InterceptEffect intercept_;
    predictors::GridBlockEffect grid_blocks_;
    std::unique_ptr<predictors::MLTREffect> mltr_;
    std::unique_ptr<predictors::BlockMLTREffect> block_mltr_;
    std::unique_ptr<predictors::ArrayNormalShock> shock_;
    double psi_T_;
    std::mt19937_64 rng_;
    int rgsm_accepted_ = 0;
    int rgsm_attempted_ = 0;
};

}  // namespace cdbn::inference