#pragma once

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/math/numerics.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/degree_effect.hpp"

namespace cdbn::predictors {

namespace detail {

template <typename T, typename = void>
struct has_old_cluster : std::false_type {};
template <typename T>
struct has_old_cluster<T, std::void_t<decltype(std::declval<T>().old_cluster)>> : std::true_type {};

template <typename T, typename = void>
struct has_removed_index : std::false_type {};
template <typename T>
struct has_removed_index<T, std::void_t<decltype(std::declval<T>().removed_index)>> : std::true_type {};

template <typename T, typename = void>
struct has_removed_idx : std::false_type {};
template <typename T>
struct has_removed_idx<T, std::void_t<decltype(std::declval<T>().removed_idx)>> : std::true_type {};

template <typename T, typename = void>
struct has_swapped_to : std::false_type {};
template <typename T>
struct has_swapped_to<T, std::void_t<decltype(std::declval<T>().swapped_to)>> : std::true_type {};

template <typename T, typename = void>
struct has_swapped_into : std::false_type {};
template <typename T>
struct has_swapped_into<T, std::void_t<decltype(std::declval<T>().swapped_into)>> : std::true_type {};

template <typename T, typename = void>
struct has_old_index : std::false_type {};
template <typename T>
struct has_old_index<T, std::void_t<decltype(std::declval<T>().old_index)>> : std::true_type {};

template <typename T, typename = void>
struct has_cluster_index : std::false_type {};
template <typename T>
struct has_cluster_index<T, std::void_t<decltype(std::declval<T>().cluster_index)>> : std::true_type {};

template <typename T, typename = void>
struct has_cluster_id : std::false_type {};
template <typename T>
struct has_cluster_id<T, std::void_t<decltype(std::declval<T>().cluster_id)>> : std::true_type {};

template <typename RemoveRes>
int get_removed_cluster_index(const RemoveRes& rem) {
    if constexpr (has_old_cluster<RemoveRes>::value) {
        return rem.old_cluster;
    } else if constexpr (has_removed_index<RemoveRes>::value) {
        return rem.removed_index;
    } else if constexpr (has_removed_idx<RemoveRes>::value) {
        return rem.removed_idx;
    } else if constexpr (has_swapped_to<RemoveRes>::value) {
        return rem.swapped_to;
    } else if constexpr (has_swapped_into<RemoveRes>::value) {
        return rem.swapped_into;
    } else if constexpr (has_old_index<RemoveRes>::value) {
        return rem.old_index;
    } else if constexpr (has_cluster_index<RemoveRes>::value) {
        return rem.cluster_index;
    } else if constexpr (has_cluster_id<RemoveRes>::value) {
        return rem.cluster_id;
    } else {
        return -1;
    }
}

}  // namespace detail

/**
 * @brief Multiplicative DC-SBM parameters (kappa^{out}, kappa^{in}, Theta) recovered
 * from posterior draws via Eq. (3.5).
 */
struct MultiplicativeDCSBMParams {
    std::vector<double> kappa_out;  // length N, normalized within each block
    std::vector<double> kappa_in;   // length N, normalized within each block
    std::vector<double> theta;      // K x K row-major expected block volumes
    int K = 0;
};

/**
 * @brief Asymmetric baseline block log-intensities A = (A_{g,k}) in R^{K x K}
 * subject to the global sum-to-zero constraint sum_{g,k} A_{g,k} = 0 under the
 * singular Gaussian prior vec(A) ~ Normal_{K^2}(0, sigma_A^2 P_{K^2})
 * (Section 3.1.1, Eq. 3.3; Section 3.1.2; Section 3.2.1, Eq. 3.10).
 */
class BlockEffect {
public:
    BlockEffect(int initial_K = 1, double mu_A = 0.0, double sigma_A = 2.0)
        : K_(initial_K),
          mu_A_(0.0),
          sigma_A_(sigma_A),
          inv_sigma_A_sq_(1.0 / (sigma_A * sigma_A)),
          A_(static_cast<std::size_t>(initial_K) * initial_K, 0.0) {
        (void)mu_A;  // Zero-sum identifiability enforces E[A] = 0
        if (K_ < 1) {
            throw std::invalid_argument("BlockEffect requires initial_K >= 1");
        }
        if (sigma_A_ <= 0.0 || !std::isfinite(sigma_A_)) {
            throw std::invalid_argument("BlockEffect requires finite sigma_A > 0");
        }
    }

    int K() const noexcept { return K_; }
    double mu_A() const noexcept { return mu_A_; }
    double sigma_A() const noexcept { return sigma_A_; }
    double inv_sigma_A_sq() const noexcept { return inv_sigma_A_sq_; }

    double operator()(int g, int k) const noexcept {
        return A_[static_cast<std::size_t>(g) * K_ + k];
    }

    double& operator()(int g, int k) noexcept {
        return A_[static_cast<std::size_t>(g) * K_ + k];
    }

    const std::vector<double>& raw_matrix() const noexcept { return A_; }

    void set_matrix(int new_K, std::vector<double> new_A) {
        if (new_K < 1 || new_A.size() != static_cast<std::size_t>(new_K) * new_K) {
            throw std::invalid_argument("BlockEffect matrix size mismatch");
        }
        K_ = new_K;
        A_ = std::move(new_A);
        center_uniformly();
    }

    /**
     * @brief Projects A onto the sum-to-zero hyperplane sum_{g,k} A_{g,k} = 0.
     */
    void center_uniformly() noexcept {
        if (K_ <= 1) {
            if (!A_.empty()) {
                A_[0] = 0.0;
            }
            return;
        }
        double sum = 0.0;
        for (double val : A_) {
            sum += val;
        }
        const double mean = sum / static_cast<double>(A_.size());
        for (double& val : A_) {
            val -= mean;
        }
    }

    /**
     * @brief Evaluates the singular Gaussian prior log-density on the zero-sum subspace
     * sum_{g,k} A_{g,k} = 0 with (K^2 - 1) degrees of freedom:
     * -0.5 * (K^2 - 1) * log(2 * pi * sigma_A^2) - 0.5 / sigma_A^2 * sum_{g,k} A_{g,k}^2.
     */
    double log_prior() const noexcept {
        if (K_ <= 1) {
            return 0.0;
        }
        const int dof = K_ * K_ - 1;
        const double log_norm_const =
            -0.5 * static_cast<double>(dof) * (math::LOG_TWO_PI + 2.0 * std::log(sigma_A_));
        double quad = 0.0;
        for (double val : A_) {
            quad += val * val;
        }
        return log_norm_const - 0.5 * quad * inv_sigma_A_sq_;
    }

    /**
     * @brief Evaluates the quadratic prior kernel -0.5 * x^2 / sigma_A^2 for a single entry.
     */
    double entry_log_prior_kernel(double x) const noexcept {
        return -0.5 * x * x * inv_sigma_A_sq_;
    }

    /**
     * @brief Evaluates the unconstrained Gaussian prior log-density of a single scalar entry x.
     */
    double entry_log_prior(double x) const noexcept {
        return -0.5 * math::LOG_TWO_PI - std::log(sigma_A_) - 0.5 * x * x * inv_sigma_A_sq_;
    }

    /**
     * @brief Adds A_{xi_i, xi_j} to state.H across all off-diagonal entries.
     */
    void add_to_predictor(const partitions::GnedinPartition& pi,
                          inference::AugmentationState& state) const {
        if (pi.K() != K_ || pi.N() != state.N()) {
            throw std::invalid_argument("Partition dimensions do not match BlockEffect/State");
        }
        if (K_ <= 1) {
            return;  // A_{0,0} = 0 under sum-to-zero constraint
        }
        for (int i = 0; i < state.N(); ++i) {
            const int g = pi.assignment(i);
            for (int j = 0; j < state.N(); ++j) {
                if (i == j) {
                    continue;
                }
                const double a_gk = (*this)(g, pi.assignment(j));
                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        state.H(i, j, l, t) += a_gk;
                    }
                }
            }
        }
    }

    /**
     * @brief Step 2 of Gibbs sampler: draws A | rest under the zero-sum constraint
     * sum_{g,k} A_{g,k} = 0 via precision-weighted hyperplane projection (Eq. 3.10)
     * and updates state.H incrementally.
     */
    template <typename RNG>
    void update(const data::NetworkTensor& Y,
                const partitions::GnedinPartition& pi,
                inference::AugmentationState& state,
                RNG& rng) {
        if (pi.K() != K_ || pi.N() != state.N()) {
            throw std::invalid_argument("Partition dimensions do not match BlockEffect/State");
        }

        const int K_curr = K_;
        if (K_curr <= 1) {
            // Only element is A_{0,0} = 0; ensure state.H has no residual drift
            const double old_a = A_[0];
            A_[0] = 0.0;
            if (old_a != 0.0) {
                for (int i = 0; i < state.N(); ++i) {
                    for (int j = 0; j < state.N(); ++j) {
                        if (i == j) {
                            continue;
                        }
                        for (int l = 0; l < state.L(); ++l) {
                            for (int t = state.t_start(); t < state.T(); ++t) {
                                state.H(i, j, l, t) -= old_a;
                            }
                        }
                    }
                }
            }
            return;
        }

        const std::size_t K_sq = static_cast<std::size_t>(K_curr) * K_curr;
        std::vector<double> sum_omega(K_sq, 0.0);
        std::vector<double> sum_resid(K_sq, 0.0);

        for (int i = 0; i < state.N(); ++i) {
            const int g = pi.assignment(i);
            for (int j = 0; j < state.N(); ++j) {
                if (i == j) {
                    continue;
                }
                const int k = pi.assignment(j);
                const std::size_t gk = static_cast<std::size_t>(g) * K_curr + k;
                const double old_a = A_[gk];

                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double h_rem = state.H(i, j, l, t) - old_a;
                        sum_omega[gk] += w;
                        sum_resid[gk] += z - w * h_rem;
                    }
                }
            }
        }

        std::normal_distribution<double> std_norm(0.0, 1.0);
        std::vector<double> inv_tau(K_sq, 0.0);
        std::vector<double> tilde_A(K_sq, 0.0);
        double sum_inv_tau = 0.0;
        double sum_tilde_A = 0.0;

        for (std::size_t gk = 0; gk < K_sq; ++gk) {
            const double post_var = 1.0 / (inv_sigma_A_sq_ + sum_omega[gk]);
            const double post_mean = post_var * sum_resid[gk];
            const double draw = post_mean + std::sqrt(post_var) * std_norm(rng);
            inv_tau[gk] = post_var;
            tilde_A[gk] = draw;
            sum_inv_tau += post_var;
            sum_tilde_A += draw;
        }

        // Exact precision-weighted projection onto 1_{K^2}^T vec(A) = 0
        const double lagrange_mult = sum_tilde_A / sum_inv_tau;
        std::vector<double> delta_A(K_sq, 0.0);
        for (std::size_t gk = 0; gk < K_sq; ++gk) {
            const double new_a = tilde_A[gk] - lagrange_mult * inv_tau[gk];
            delta_A[gk] = new_a - A_[gk];
            A_[gk] = new_a;
        }

        // Propagate updates to state.H
        for (int i = 0; i < state.N(); ++i) {
            const int g = pi.assignment(i);
            for (int j = 0; j < state.N(); ++j) {
                if (i == j) {
                    continue;
                }
                const int k = pi.assignment(j);
                const double diff = delta_A[static_cast<std::size_t>(g) * K_curr + k];
                for (int l = 0; l < state.L(); ++l) {
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        state.H(i, j, l, t) += diff;
                    }
                }
            }
        }
    }

    /**
     * @brief Synchronizes matrix A when GnedinPartition removes an emptied cluster
     * (swapping row/column swapped_from into the vacated cluster index when needed)
     * and re-projects onto sum_{g,k} A_{g,k} = 0.
     */
    void on_cluster_removed(const partitions::RemoveResult& rem, int fallback_g = -1) {
        if (!rem.cluster_removed) {
            return;
        }
        const int detected_g = detail::get_removed_cluster_index(rem);
        const int g = (detected_g >= 0) ? detected_g : fallback_g;
        if (g < 0 || g >= K_) {
            throw std::logic_error("Could not determine removed cluster index from RemoveResult");
        }

        const int old_K = K_;
        const int new_K = old_K - 1;
        const int last = rem.swapped_from;

        std::vector<double> new_A(static_cast<std::size_t>(new_K) * new_K, 0.0);
        for (int r_new = 0; r_new < new_K; ++r_new) {
            const int r_old = (r_new == g) ? last : r_new;
            for (int c_new = 0; c_new < new_K; ++c_new) {
                const int c_old = (c_new == g) ? last : c_new;
                new_A[static_cast<std::size_t>(r_new) * new_K + c_new] =
                    A_[static_cast<std::size_t>(r_old) * old_K + c_old];
            }
        }
        K_ = new_K;
        A_ = std::move(new_A);
        center_uniformly();
    }

    /**
     * @brief Appends a new cluster row/column at index K using supplied outgoing,
     * incoming, and self-interaction log-intensities, enforcing sum_{g,k} A_{g,k} = 0.
     */
    void on_cluster_added(const std::vector<double>& aux_out,
                          const std::vector<double>& aux_in,
                          double aux_self) {
        const int old_K = K_;
        const int new_K = old_K + 1;

        std::vector<double> new_A(static_cast<std::size_t>(new_K) * new_K, 0.0);
        for (int r = 0; r < old_K; ++r) {
            for (int c = 0; c < old_K; ++c) {
                new_A[static_cast<std::size_t>(r) * new_K + c] =
                    A_[static_cast<std::size_t>(r) * old_K + c];
            }
            new_A[static_cast<std::size_t>(r) * new_K + old_K] = aux_in[r];
        }
        for (int c = 0; c < old_K; ++c) {
            new_A[static_cast<std::size_t>(old_K) * new_K + c] = aux_out[c];
        }
        new_A[static_cast<std::size_t>(old_K) * new_K + old_K] = aux_self;

        K_ = new_K;
        A_ = std::move(new_A);
        center_uniformly();
    }

    /**
     * @brief Recovers the identifiable multiplicative DC-SBM parameters
     * (kappa^{out}, kappa^{in}, Theta) from posterior draws via Eq. (3.5).
     */
    MultiplicativeDCSBMParams recover_multiplicative_parameters(
        const partitions::GnedinPartition& pi,
        const DegreeEffect& degrees,
        double r,
        int layer = 0) const {
        if (pi.K() != K_ || pi.N() != degrees.N()) {
            throw std::invalid_argument("Incompatible dimensions for multiplicative parameter recovery");
        }
        const int N = pi.N();
        MultiplicativeDCSBMParams out_params;
        out_params.K = K_;
        out_params.kappa_out.resize(N, 0.0);
        out_params.kappa_in.resize(N, 0.0);
        out_params.theta.resize(static_cast<std::size_t>(K_) * K_, 0.0);

        std::vector<double> sum_exp_out(K_, 0.0);
        std::vector<double> sum_exp_in(K_, 0.0);
        std::vector<double> exp_out(N, 0.0);
        std::vector<double> exp_in(N, 0.0);

        for (int i = 0; i < N; ++i) {
            const int g = pi.assignment(i);
            exp_out[i] = std::exp(degrees.out(i, layer));
            exp_in[i] = std::exp(degrees.in(i, layer));
            sum_exp_out[g] += exp_out[i];
            sum_exp_in[g] += exp_in[i];
        }

        for (int i = 0; i < N; ++i) {
            const int g = pi.assignment(i);
            out_params.kappa_out[i] = exp_out[i] / sum_exp_out[g];
            out_params.kappa_in[i] = exp_in[i] / sum_exp_in[g];
        }

        for (int g = 0; g < K_; ++g) {
            for (int k = 0; k < K_; ++k) {
                out_params.theta[static_cast<std::size_t>(g) * K_ + k] =
                    r * std::exp((*this)(g, k)) * sum_exp_out[g] * sum_exp_in[k];
            }
        }
        return out_params;
    }

private:
    int K_;
    double mu_A_;
    double sigma_A_;
    double inv_sigma_A_sq_;
    std::vector<double> A_;
};

}  // namespace cdbn::predictors