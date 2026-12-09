#pragma once

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/block_effect.hpp"

namespace cdbn::predictors {

/**
 * @brief Indexing structure for partitions across layers l in [L] and time t in [T]
 * (Sections 4.1, 4.2, and 5.3).
 */
enum class PartitionIndexingMode {
    Shared,        // Single partition Pi across all (l, t)
    PerLayer,      // Layer-indexed partitions Pi_l (l in [L])
    PerTime,       // Time-indexed partitions Pi_t (t in [T])
    PerLayerTime   // Layer-time-indexed partitions Pi_{l,t}
};

/**
 * @brief Collection of slice-specific block intensity matrices A^{(l,t)} in R^{K_{m(l,t)} x K_{m(l,t)}}
 * subject to sum_{g,k} A^{(l,t)}_{g,k} = 0, paired with a grid of Gnedin partitions indexed
 * according to PartitionIndexingMode.
 */
class GridBlockEffect {
public:
    GridBlockEffect(int n_nodes,
                    int n_layers,
                    int n_time,
                    PartitionIndexingMode mode,
                    double gamma = 0.5,
                    double mu_A = 0.0,
                    double sigma_A = 2.0,
                    int t_start = 0)
        : N_(n_nodes),
          L_(n_layers),
          T_(n_time),
          t_start_(t_start),
          mode_(mode),
          mu_A_(0.0),
          sigma_A_(sigma_A) {
        (void)mu_A;  // Zero-sum identifiability enforces E[A^{(l,t)}] = 0
        if (N_ < 2 || L_ < 1 || T_ < 1 || t_start_ < 0 || t_start_ >= T_) {
            throw std::invalid_argument("Invalid dimensions in GridBlockEffect");
        }
        const int n_parts = num_partitions();
        partitions_.reserve(n_parts);
        for (int p = 0; p < n_parts; ++p) {
            partitions_.emplace_back(N_, gamma);
        }

        const int n_slices = L_ * T_;
        slice_blocks_.reserve(n_slices);
        for (int s = 0; s < n_slices; ++s) {
            slice_blocks_.emplace_back(1, 0.0, sigma_A_);
        }
    }

    int N() const noexcept { return N_; }
    int L() const noexcept { return L_; }
    int T() const noexcept { return T_; }
    int t_start() const noexcept { return t_start_; }
    PartitionIndexingMode mode() const noexcept { return mode_; }
    double mu_A() const noexcept { return mu_A_; }
    double sigma_A() const noexcept { return sigma_A_; }

    int num_partitions() const noexcept {
        switch (mode_) {
            case PartitionIndexingMode::Shared:
                return 1;
            case PartitionIndexingMode::PerLayer:
                return L_;
            case PartitionIndexingMode::PerTime:
                return T_;
            case PartitionIndexingMode::PerLayerTime:
                return L_ * T_;
        }
        return 1;
    }

    int partition_index(int l, int t) const noexcept {
        switch (mode_) {
            case PartitionIndexingMode::Shared:
                return 0;
            case PartitionIndexingMode::PerLayer:
                return l;
            case PartitionIndexingMode::PerTime:
                return t;
            case PartitionIndexingMode::PerLayerTime:
                return l * T_ + t;
        }
        return 0;
    }

    int slice_index(int l, int t) const noexcept {
        return l * T_ + t;
    }

    partitions::GnedinPartition& partition(int p_idx) noexcept {
        return partitions_[p_idx];
    }

    const partitions::GnedinPartition& partition(int p_idx) const noexcept {
        return partitions_[p_idx];
    }

    partitions::GnedinPartition& partition_at(int l, int t) noexcept {
        return partitions_[partition_index(l, t)];
    }

    const partitions::GnedinPartition& partition_at(int l, int t) const noexcept {
        return partitions_[partition_index(l, t)];
    }

    BlockEffect& slice_block(int l, int t) noexcept {
        return slice_blocks_[slice_index(l, t)];
    }

    const BlockEffect& slice_block(int l, int t) const noexcept {
        return slice_blocks_[slice_index(l, t)];
    }

    /**
     * @brief Initializes all partitions from Gnedin(gamma) and resizes slice block matrices.
     */
    template <typename RNG>
    void initialize_from_prior(double gamma, RNG& rng) {
        for (int p = 0; p < num_partitions(); ++p) {
            partitions_[p] = partitions::GnedinPartition::sample_prior(N_, gamma, rng);
        }
        sync_block_dimensions();
    }

    void set_partition_assignments(int p_idx, const std::vector<int>& assignments) {
        partitions_.at(p_idx).set_assignments(assignments);
        sync_block_dimensions();
    }

    void sync_block_dimensions() {
        for (int l = 0; l < L_; ++l) {
            for (int t = 0; t < T_; ++t) {
                const int K_lt = partition_at(l, t).K();
                if (slice_block(l, t).K() != K_lt) {
                    slice_block(l, t) = BlockEffect(K_lt, 0.0, sigma_A_);
                }
            }
        }
    }

    /**
     * @brief Adds A^{(l,t)}_{xi_{i,m(l,t)}, xi_{j,m(l,t)}} to state.H across all active entries.
     */
    void add_to_predictor(inference::AugmentationState& state) const {
        if (state.N() != N_ || state.L() != L_ || state.T() != T_) {
            throw std::invalid_argument("GridBlockEffect dimensions do not match AugmentationState");
        }
        for (int l = 0; l < L_; ++l) {
            for (int t = t_start_; t < T_; ++t) {
                const auto& pi = partition_at(l, t);
                const auto& A_lt = slice_block(l, t);
                if (A_lt.K() <= 1) {
                    continue;
                }
                for (int i = 0; i < N_; ++i) {
                    const int g = pi.assignment(i);
                    for (int j = 0; j < N_; ++j) {
                        if (i == j) {
                            continue;
                        }
                        state.H(i, j, l, t) += A_lt(g, pi.assignment(j));
                    }
                }
            }
        }
    }

    /**
     * @brief Constrained Gaussian Gibbs update for all slice block matrices A^{(l,t)}
     * subject to sum_{g,k} A^{(l,t)}_{g,k} = 0 across (l, t) with t >= t_start,
     * updating state.H incrementally.
     */
    template <typename RNG>
    void update_all_blocks(const data::NetworkTensor& Y,
                           inference::AugmentationState& state,
                           RNG& rng) {
        std::normal_distribution<double> std_norm(0.0, 1.0);

        for (int l = 0; l < L_; ++l) {
            for (int t = t_start_; t < T_; ++t) {
                const auto& pi = partition_at(l, t);
                auto& A_lt = slice_block(l, t);
                const int K_curr = pi.K();
                const double inv_var_A = A_lt.inv_sigma_A_sq();

                if (K_curr <= 1) {
                    const double old_a = A_lt(0, 0);
                    A_lt(0, 0) = 0.0;
                    if (old_a != 0.0) {
                        for (int i = 0; i < N_; ++i) {
                            for (int j = 0; j < N_; ++j) {
                                if (i != j) {
                                    state.H(i, j, l, t) -= old_a;
                                }
                            }
                        }
                    }
                    continue;
                }

                const std::size_t K_sq = static_cast<std::size_t>(K_curr) * K_curr;
                std::vector<double> sum_w(K_sq, 0.0);
                std::vector<double> sum_r(K_sq, 0.0);

                for (int i = 0; i < N_; ++i) {
                    const int g = pi.assignment(i);
                    for (int j = 0; j < N_; ++j) {
                        if (i == j) {
                            continue;
                        }
                        const int k = pi.assignment(j);
                        const std::size_t gk = static_cast<std::size_t>(g) * K_curr + k;
                        const double old_a = A_lt(g, k);
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double h_rem = state.H(i, j, l, t) - old_a;
                        sum_w[gk] += w;
                        sum_r[gk] += z - w * h_rem;
                    }
                }

                std::vector<double> inv_tau(K_sq, 0.0);
                std::vector<double> tilde_A(K_sq, 0.0);
                double sum_inv_tau = 0.0;
                double sum_tilde_A = 0.0;

                for (std::size_t gk = 0; gk < K_sq; ++gk) {
                    const double post_var = 1.0 / (inv_var_A + sum_w[gk]);
                    const double post_mean = post_var * sum_r[gk];
                    const double draw = post_mean + std::sqrt(post_var) * std_norm(rng);
                    inv_tau[gk] = post_var;
                    tilde_A[gk] = draw;
                    sum_inv_tau += post_var;
                    sum_tilde_A += draw;
                }

                // Exact precision-weighted projection onto 1_{K^2}^T vec(A^{(l,t)}) = 0
                const double lagrange_mult = sum_tilde_A / sum_inv_tau;
                std::vector<double> delta_A(K_sq, 0.0);
                for (std::size_t gk = 0; gk < K_sq; ++gk) {
                    const double new_a = tilde_A[gk] - lagrange_mult * inv_tau[gk];
                }
                for (int g = 0; g < K_curr; ++g) {
                    for (int k = 0; k < K_curr; ++k) {
                        const std::size_t gk = static_cast<std::size_t>(g) * K_curr + k;
                        const double new_a = tilde_A[gk] - lagrange_mult * inv_tau[gk];
                        delta_A[gk] = new_a - A_lt(g, k);
                        A_lt(g, k) = new_a;
                    }
                }

                for (int i = 0; i < N_; ++i) {
                    const int g = pi.assignment(i);
                    for (int j = 0; j < N_; ++j) {
                        if (i == j) {
                            continue;
                        }
                        const int k = pi.assignment(j);
                        state.H(i, j, l, t) += delta_A[static_cast<std::size_t>(g) * K_curr + k];
                    }
                }
            }
        }
    }

private:
    int N_;
    int L_;
    int T_;
    int t_start_;
    PartitionIndexingMode mode_;
    double mu_A_;
    double sigma_A_;
    std::vector<partitions::GnedinPartition> partitions_;
    std::vector<BlockEffect> slice_blocks_;
};

}  // namespace cdbn::predictors