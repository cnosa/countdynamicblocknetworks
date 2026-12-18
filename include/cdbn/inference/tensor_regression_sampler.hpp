#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/inference/grid_sbm_sampler.hpp"
#include "cdbn/inference/model_evaluator.hpp"
#include "cdbn/inference/partition_moves.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/array_normal_shock.hpp"
#include "cdbn/predictors/degree_effect.hpp"
#include "cdbn/predictors/grid_block_effect.hpp"
#include "cdbn/predictors/intercept_effect.hpp"
#include "cdbn/predictors/joint_structural_updater.hpp"
#include "cdbn/predictors/mltr_effect.hpp"

namespace cdbn::inference {

/**
 * @brief Configuration covering all Chapter 5 models (Table tab:all_models_summary):
 *  - M5.1 (NB-DC-MLTR baseline):
 *      use_intercept=true, use_degrees=true, use_blocks=false, use_mltr=true
 *  - M5.2 (Multilayer 4D CPP DC-SBM):
 *      use_intercept=true, use_degrees=true, use_blocks=true, use_mltr=false,
 *      partition_mode=PartitionIndexingMode::PerLayer, c_L > 0
 *  - M5.3 (Dynamic 4D Markov-CPP DC-SBM):
 *      use_intercept=true, use_degrees=true, use_blocks=true, use_mltr=false,
 *      partition_mode=PartitionIndexingMode::PerTime, c_T > 0
 *  - M5.4 (Multilayer NB-DC-SBM-MLTR):
 *      use_intercept=true, use_degrees=true, use_blocks=true, use_mltr=true,
 *      partition_mode=PartitionIndexingMode::PerLayer, c_L > 0
 *  - M5.5 (Dynamic NB-DC-SBM-MLTR):
 *      use_intercept=true, use_degrees=true, use_blocks=true, use_mltr=true,
 *      partition_mode=PartitionIndexingMode::PerTime, c_T > 0
 */
struct TensorRegressionConfig {
    bool use_degrees = true;
    bool use_intercept = true;
    bool use_blocks = true;
    bool use_mltr = true;
    bool use_block_mltr = false;
    bool use_array_normal = false;

    predictors::PartitionIndexingMode partition_mode = predictors::PartitionIndexingMode::PerTime;

    int t_start = 1;
    double gamma = 0.5;
    double c_L = 0.0;
    double c_T = 1.0;

    // Degree & block priors
    double sigma_a = 1.0;
    double mu_A = 0.0;
    double sigma_A = 2.0;

    // Dispersion prior r ~ Gamma(a_r, b_r)
    double a_r = 1.0;
    double b_r = 1.0;
    double initial_r = 1.0;

    // Homogeneous intercept priors (mu_{l,t} = mu_0 + alpha_l + delta_t)
    double m0 = 0.0;
    double sigma_mu0 = 5.0;
    double sigma_alpha = 1.0;
    double sigma_delta = 1.0;

    // MLTR priors (5-mode general form: B1, B2, B3, b4, B5)
    double rho_B1 = -1.0;
    double sigma_B1 = 0.25;
    double rho_B2 = -1.0;
    double sigma_B2 = 0.25;
    double rho_B3 = 1.0;
    double sigma_B3 = 0.5;
    int n_lags = 1;
    int n_cov = 1;
    double sigma_b4 = 0.5;
    double sigma_B5 = 0.5;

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

    std::vector<std::vector<std::vector<int>>> partitions;  // [sample][p][i]
    std::vector<std::vector<int>> K;                        // [sample][p]
    std::vector<std::vector<double>> a_out;                 // [sample][i]
    std::vector<std::vector<double>> a_in;                  // [sample][j]
    std::vector<double> mu0;                                // [sample]
    std::vector<std::vector<double>> alpha;                 // [sample][l]
    std::vector<std::vector<double>> delta;                 // [sample][t_off]
    std::vector<std::vector<std::vector<double>>> A;        // [sample][l*T + t][K_p * K_p]
    std::vector<std::vector<double>> B1;                    // [sample][N * N]
    std::vector<std::vector<double>> B2;                    // [sample][N * N]
    std::vector<std::vector<double>> B3;                    // [sample][L * L]
    std::vector<std::vector<double>> b4;                    // [sample][P]
    std::vector<std::vector<double>> B5;                    // [sample][Q]
    std::vector<std::vector<std::vector<double>>> B1_block; // [sample][t_off][K_t * K_{t-1}]
    std::vector<std::vector<std::vector<double>>> B2_block; // [sample][t_off][K_t * K_{t-1}]
    std::vector<std::vector<double>> U;                     // [sample][N * N * L * T_eff]
    std::vector<std::vector<double>> Sigma1;                // [sample][N * N]
    std::vector<std::vector<double>> Sigma2;                // [sample][N * N]
    std::vector<std::vector<double>> Sigma3;                // [sample][L * L]
    std::vector<double> r;                                  // [sample]
    std::vector<double> log_likelihood;                     // [sample]
    double rgsm_acceptance_rate = 0.0;

    // Streaming evaluation outputs (from model_evaluator.hpp)
    ModelEvaluationSummary eval{};
    std::vector<std::vector<double>> psm;                   // [p][N * N]
    double r_ess = 0.0;
    double mu0_ess = 0.0;
};

/**
 * @brief Block-wise Polya-Gamma & CRT Gibbs sampler for Chapter 5 models (M5.1 - M5.5),
 * enforcing zero-sum identifiability constraints on alpha, delta, a^{out}, a^{in}, and A.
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
          grid_blocks_(Y.N(), Y.L(), Y.T(), cfg.partition_mode,
                       cfg.gamma, cfg.mu_A, cfg.sigma_A, cfg.t_start),
          psi_L_(partitions::calibrate_psi_layer(Y.N(), Y.L(), cfg.c_L)),
          psi_T_(partitions::calibrate_psi_time(Y.N(), cfg.c_T)),
          rng_(seed) {
        if (cfg_.use_mltr && cfg_.use_block_mltr) {
            throw std::invalid_argument("Choose either node-level MLTR or Block-MLTR, not both");
        }
        if (cfg_.use_block_mltr && cfg_.t_start < 1) {
            throw std::invalid_argument("Block-MLTR lag-1 operator requires t_start >= 1");
        }
        if (cfg_.use_block_mltr && cfg_.partition_mode != predictors::PartitionIndexingMode::PerTime) {
            throw std::invalid_argument("Block-MLTR requires partition_mode = PerTime");
        }
        if (cfg_.n_lags < 1 || cfg_.n_cov < 1) {
            throw std::invalid_argument("MLTR requires n_lags >= 1 and n_cov >= 1");
        }

        std::vector<double> X_buf = std::move(custom_X);
        if ((cfg_.use_mltr || cfg_.use_block_mltr) && X_buf.empty()) {
            if (cfg_.t_start < cfg_.n_lags) {
                throw std::invalid_argument(
                    "Default lagged covariates require t_start >= n_lags");
            }
            if (cfg_.n_lags > 1 || cfg_.n_cov > 1) {
                throw std::invalid_argument(
                    "When n_lags > 1 or n_cov > 1, pass custom_X explicitly with shape (N, N, L, P, Q, T_eff)");
            }
            X_buf = Y_.compute_lagged_log_covariates();
        }

        if (cfg_.use_mltr) {
            mltr_ = std::make_unique<predictors::MLTREffect>(
                Y_.N(), Y_.L(), Y_.T(), std::move(X_buf), cfg_.t_start,
                cfg_.rho_B1, cfg_.sigma_B1, cfg_.rho_B2, cfg_.sigma_B2, cfg_.rho_B3, cfg_.sigma_B3,
                cfg_.n_lags, cfg_.n_cov, cfg_.sigma_b4, cfg_.sigma_B5);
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
        } else {
            // Safe trivial K = 1 initialization for M5.1 (use_blocks = false, use_block_mltr = false)
            const std::vector<int> single_block(Y_.N(), 0);
            for (int p = 0; p < grid_blocks_.num_partitions(); ++p) {
                grid_blocks_.set_partition_assignments(p, single_block);
            }
        }
        rebuild_predictor();
    }

    const TensorRegressionConfig& config() const noexcept { return cfg_; }
    const AugmentationState& state() const noexcept { return state_; }
    const predictors::GridBlockEffect& grid_blocks() const noexcept { return grid_blocks_; }
    double psi_L() const noexcept { return psi_L_; }
    double psi_T() const noexcept { return psi_T_; }
    int num_partitions() const noexcept { return grid_blocks_.num_partitions(); }

    void set_initial_partitions(const std::vector<std::vector<int>>& init_parts) {
        if (static_cast<int>(init_parts.size()) != grid_blocks_.num_partitions()) {
            throw std::invalid_argument("Expected num_partitions() initial partitions");
        }
        for (int p = 0; p < grid_blocks_.num_partitions(); ++p) {
            grid_blocks_.set_partition_assignments(p, init_parts[p]);
        }
        rebuild_predictor();
    }

    /**
     * @brief Continuous-parameter warm-up step keeping partitions fixed.
     */
    void step_continuous_only() {
        const int n_sub = std::max(1, cfg_.move_cfg.n_cont_substeps);
        for (int s = 0; s < n_sub; ++s) {
            state_.sample_polya_gamma(Y_, rng_);

            if (cfg_.use_intercept || cfg_.use_degrees || cfg_.use_blocks) {
                predictors::update_joint_structural_block(
                    Y_,
                    state_,
                    rng_,
                    cfg_.use_intercept ? &intercept_ : nullptr,
                    cfg_.use_degrees ? &degrees_ : nullptr,
                    nullptr,
                    nullptr,
                    cfg_.use_blocks ? &grid_blocks_ : nullptr);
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
            state_.sample_r_marginal_mh(Y_, rng_, 0.25);
        }
    }

    /**
     * @brief One full block-wise Polya-Gamma + CRT + marginal-r + CPP Gibbs sweep.
     */
    void step() {
        step_continuous_only();

        if (!cfg_.move_cfg.fix_partitions) {
            if (cfg_.use_blocks) {
                update_grid_partitions_with_blocks();
                if (block_mltr_) {
                    block_mltr_->update(Y_, collect_time_partitions(), state_, rng_);
                }
            } else if (cfg_.use_block_mltr) {
                update_causal_time_partitions_block_mltr_only();
                block_mltr_->update(Y_, collect_time_partitions(), state_, rng_);
            }
        }
    }

    TensorRegressionTrace run(int n_samples,
                              int burn_in = 500,
                              int thin = 1,
                              std::vector<std::uint8_t> test_mask = {}) {
        if (n_samples < 1 || burn_in < 0 || thin < 1) {
            throw std::invalid_argument("Invalid MCMC iteration counts in TensorRegressionSampler::run");
        }

        rgsm_accepted_ = 0;
        rgsm_attempted_ = 0;

        const int n_continuous_warmup = std::min(50, burn_in / 4);
        for (int w = 0; w < n_continuous_warmup; ++w) {
            step_continuous_only();
        }

        const int remaining_burn_in = burn_in - n_continuous_warmup;
        for (int b = 0; b < remaining_burn_in; ++b) {
            step();
        }

        const int P = has_dynamic_partitions() ? grid_blocks_.num_partitions() : 0;
        StreamingModelEvaluator evaluator(
            Y_.N(), Y_.L(), Y_.T(), cfg_.t_start, P, std::move(test_mask));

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
        trace.b4.reserve(n_samples);
        trace.B5.reserve(n_samples);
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

            std::vector<std::vector<int>> parts_s(P);
            std::vector<int> k_s(P, 1);
            for (int p = 0; p < P; ++p) {
                parts_s[p] = grid_blocks_.partition(p).assignments();
                k_s[p] = grid_blocks_.partition(p).K();
            }

            evaluator.update(Y_, state_, parts_s);

            trace.partitions.push_back(std::move(parts_s));
            trace.K.push_back(std::move(k_s));

            trace.a_out.push_back(degrees_.raw_out());
            trace.a_in.push_back(degrees_.raw_in());
            trace.mu0.push_back(intercept_.mu0());
            trace.alpha.push_back(intercept_.alpha());
            trace.delta.push_back(intercept_.delta());

            if (cfg_.use_blocks) {
                std::vector<std::vector<double>> slices_A;
                slices_A.reserve(static_cast<std::size_t>(Y_.L()) * Y_.T());
                for (int l = 0; l < Y_.L(); ++l) {
                    for (int t = 0; t < Y_.T(); ++t) {
                        slices_A.push_back(grid_blocks_.slice_block(l, t).raw_matrix());
                    }
                }
                trace.A.push_back(std::move(slices_A));
            } else {
                trace.A.emplace_back();
            }

            if (mltr_) {
                trace.B1.push_back(mltr_->B1());
                trace.B2.push_back(mltr_->B2());
                trace.B3.push_back(mltr_->B3());
                trace.b4.push_back(mltr_->b4());
                trace.B5.push_back(mltr_->B5());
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

        trace.eval = evaluator.finalize(Y_);
        if (P > 0) {
            trace.psm.reserve(P);
            for (int p = 0; p < P; ++p) {
                trace.psm.push_back(evaluator.posterior_similarity_matrix(p));
            }
        }
        trace.r_ess = StreamingModelEvaluator::compute_ess(trace.r);
        trace.mu0_ess = StreamingModelEvaluator::compute_ess(trace.mu0);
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
     * @brief Generalized partition updater supporting Shared, PerLayer (M5.2/M5.4),
     * PerTime (M5.3/M5.5), and PerLayerTime CPP priors.
     */
    void update_grid_partitions_with_blocks() {
        const int N = Y_.N();
        const int L = Y_.L();
        const int T = Y_.T();
        const int t_start = cfg_.t_start;
        const bool track_rgsm = (cfg_.move_cfg.do_split_merge && N >= 2);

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
                        Y_, grid_blocks_, 0, slices, state_, cfg_.move_cfg, rng_, {}, {})) {
                    ++rgsm_accepted_;
                }
                break;
            }

            case predictors::PartitionIndexingMode::PerLayer: {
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
                            Y_, grid_blocks_, l, slices, state_, cfg_.move_cfg, rng_, nbrs, strengths)) {
                        ++rgsm_accepted_;
                    }
                }
                break;
            }

            case predictors::PartitionIndexingMode::PerTime: {
                std::vector<int> all_layers(L);
                std::iota(all_layers.begin(), all_layers.end(), 0);

                for (int t = t_start; t < T; ++t) {
                    auto& pi_t = grid_blocks_.partition(t);
                    const partitions::GnedinPartition* pi_prev =
                        (t > t_start) ? &grid_blocks_.partition(t - 1) : nullptr;
                    const partitions::GnedinPartition* pi_next =
                        (t + 1 < T) ? &grid_blocks_.partition(t + 1) : nullptr;

                    std::vector<std::pair<int, int>> slices_t;
                    slices_t.reserve(L);
                    for (int l = 0; l < L; ++l) {
                        slices_t.emplace_back(l, t);
                    }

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
                            Y_, grid_blocks_, t, slices_t, state_, cfg_.move_cfg, rng_, nbrs, strengths)) {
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
                            ++rgsm_attempted_;
                        }
                        if (update_grid_partition(
                                Y_, grid_blocks_, p_idx, single_slice, state_, cfg_.move_cfg, rng_,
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

    /**
     * @brief Neal Algorithm 8 partition sweep when use_blocks=false, use_block_mltr=true.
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

                std::unique_ptr<partitions::ReducedContingencyTable> h_prev;
                std::unique_ptr<partitions::ReducedContingencyTable> h_next;
                if (psi_T_ > 0.0) {
                    h_prev = std::make_unique<partitions::ReducedContingencyTable>(pi_t, pi_prev, i);
                    if (pi_next != nullptr) {
                        h_next = std::make_unique<partitions::ReducedContingencyTable>(pi_t, *pi_next, i);
                    }
                }

                for (int u = 0; u < N; ++u) {
                    for (int v = 0; v < N; ++v) {
                        if (u != v) {
                            for (int l = 0; l < L; ++l) {
                                state_.H(u, v, l, t) -= block_mltr_->M(u, v, l, t_off);
                            }
                        }
                    }
                }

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
    double psi_L_;
    double psi_T_;
    std::mt19937_64 rng_;
    int rgsm_accepted_ = 0;
    int rgsm_attempted_ = 0;
};

}  // namespace cdbn::inference