#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/distributions/crt.hpp"
#include "cdbn/distributions/polya_gamma.hpp"
#include "cdbn/math/numerics.hpp"

namespace cdbn::inference {

namespace detail {

inline uint64_t aug_splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace detail

/**
 * @brief Data-augmentation state (Omega, L, H, r) for the Negative Binomial
 * log-ratio likelihood y_{i,j,l,t} ~ NB(r * exp(h_{i,j,l,t}), r)
 * (Sections 2.3.2, 3.2, 4.3, and 5.4; Eqs. 3.7-3.9, 3.13-3.14).
 *
 * Parallelized with OpenMP across active off-diagonal entries while preserving
 * exact reproducibility via per-row SplitMix64 seeding.
 */
class AugmentationState {
public:
    AugmentationState(int n_nodes,
                      int n_layers,
                      int n_time,
                      double a_r = 1.0,
                      double b_r = 1.0,
                      double initial_r = 1.0,
                      int t_start = 0)
        : N_(n_nodes),
          L_(n_layers),
          T_(n_time),
          t_start_(t_start),
          a_r_(a_r),
          b_r_(b_r),
          r_(initial_r),
          beta_(1.0),
          H_(static_cast<std::size_t>(n_nodes) * n_nodes * n_layers * n_time, 0.0),
          omega_(static_cast<std::size_t>(n_nodes) * n_nodes * n_layers * n_time, 0.0),
          crt_L_(static_cast<std::size_t>(n_nodes) * n_nodes * n_layers * n_time, 0) {
        if (N_ < 2 || L_ < 1 || T_ < 1) {
            throw std::invalid_argument("AugmentationState requires N >= 2, L >= 1, and T >= 1");
        }
        if (t_start_ < 0 || t_start_ >= T_) {
            throw std::invalid_argument("AugmentationState requires 0 <= t_start < T");
        }
        if (a_r_ <= 0.0 || b_r_ <= 0.0 || r_ <= 0.0 || !std::isfinite(r_)) {
            throw std::invalid_argument("AugmentationState requires positive finite Gamma prior and initial r");
        }
    }

    int N() const noexcept { return N_; }
    int L() const noexcept { return L_; }
    int T() const noexcept { return T_; }
    int t_start() const noexcept { return t_start_; }
    std::size_t size() const noexcept { return H_.size(); }

    double r() const noexcept { return r_; }
    void set_r(double r_val) {
        if (r_val <= 0.0 || !std::isfinite(r_val)) {
            throw std::invalid_argument("Dispersion parameter r must be positive and finite");
        }
        r_ = r_val;
    }

    double beta() const noexcept { return beta_; }
    void set_beta(double beta_val) {
        if (beta_val <= 0.0 || beta_val > 1.0 || !std::isfinite(beta_val)) {
            throw std::invalid_argument("Inverse temperature beta must be in (0, 1]");
        }
        beta_ = beta_val;
    }

    double a_r() const noexcept { return a_r_; }
    double b_r() const noexcept { return b_r_; }

    std::size_t index(int i, int j, int l, int t) const noexcept {
        return (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_) + t;
    }

    double H(int i, int j, int l = 0, int t = 0) const noexcept {
        return H_[index(i, j, l, t)];
    }

    double& H(int i, int j, int l = 0, int t = 0) noexcept {
        return H_[index(i, j, l, t)];
    }

    double omega(int i, int j, int l = 0, int t = 0) const noexcept {
        return omega_[index(i, j, l, t)];
    }

    double& omega(int i, int j, int l = 0, int t = 0) noexcept {
        return omega_[index(i, j, l, t)];
    }

    int64_t crt(int i, int j, int l = 0, int t = 0) const noexcept {
        return crt_L_[index(i, j, l, t)];
    }

    int64_t& crt(int i, int j, int l = 0, int t = 0) noexcept {
        return crt_L_[index(i, j, l, t)];
    }

    /**
     * @brief Tempered latent centered count z_{i,j,l,t} = 0.5 * beta * (y_{i,j,l,t} - r).
     */
    double z(int i, int j, int l, int t, const data::NetworkTensor& Y) const noexcept {
        return 0.5 * beta_ * (static_cast<double>(Y(i, j, l, t)) - r_);
    }

    const std::vector<double>& raw_H() const noexcept { return H_; }
    std::vector<double>& raw_H() noexcept { return H_; }

    const std::vector<double>& raw_omega() const noexcept { return omega_; }
    std::vector<double>& raw_omega() noexcept { return omega_; }

    const std::vector<int64_t>& raw_crt() const noexcept { return crt_L_; }
    std::vector<int64_t>& raw_crt() noexcept { return crt_L_; }

    void reset_predictor(double value = 0.0) noexcept {
        std::fill(H_.begin(), H_.end(), value);
    }

    /**
     * @brief Step 1 of Gibbs sampler: draws omega_{i,j,l,t} ~ PG(beta * (y_{i,j,l,t} + r), h_{i,j,l,t})
     * in parallel across all active off-diagonal entries.
     */
    template <typename RNG>
    void sample_polya_gamma(const data::NetworkTensor& Y, RNG& rng) {
        validate_tensor_dims(Y);
        const uint64_t base_seed = detail::aug_splitmix64(static_cast<uint64_t>(rng()));
        const int T_eff = T_ - t_start_;
        const std::size_t total_cells = static_cast<std::size_t>(N_) * N_ * L_ * T_eff;

#pragma omp parallel for schedule(static) if (total_cells > 4096)
        for (int i = 0; i < N_; ++i) {
            std::mt19937_64 rng_i(detail::aug_splitmix64(base_seed + static_cast<uint64_t>(i) * 1315423911ULL));
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    std::size_t idx = index(i, j, l, t_start_);
                    for (int t = t_start_; t < T_; ++t, ++idx) {
                        const double b = beta_ * (static_cast<double>(Y(i, j, l, t)) + r_);
                        omega_[idx] = distributions::sample_pg(b, H_[idx], rng_i);
                    }
                }
            }
        }
    }

    /**
     * @brief Step 4 of Gibbs sampler: draws l_{i,j,l,t} ~ CRT(y_{i,j,l,t}, r)
     * and updates r ~ Gamma(a_r + beta * sum l_{i,j,l,t}, b_r + beta * sum log(1 + exp(h_{i,j,l,t})))
     * in parallel across active entries.
     */
    template <typename RNG>
    void sample_crt_and_dispersion(const data::NetworkTensor& Y, RNG& rng) {
        validate_tensor_dims(Y);
        const uint64_t base_seed = detail::aug_splitmix64(static_cast<uint64_t>(rng()));
        const int T_eff = T_ - t_start_;
        const std::size_t total_cells = static_cast<std::size_t>(N_) * N_ * L_ * T_eff;

        int64_t total_tables = 0;
        double total_log1pexp = 0.0;

#pragma omp parallel for schedule(static) reduction(+ : total_tables, total_log1pexp) if (total_cells > 4096)
        for (int i = 0; i < N_; ++i) {
            std::mt19937_64 rng_i(detail::aug_splitmix64(base_seed + static_cast<uint64_t>(i) * 2654435761ULL));
            int64_t local_tables = 0;
            double local_log1pexp = 0.0;
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    std::size_t idx = index(i, j, l, t_start_);
                    for (int t = t_start_; t < T_; ++t, ++idx) {
                        const int64_t y_val = Y(i, j, l, t);
                        const int64_t tables = distributions::sample_crt(y_val, r_, rng_i);
                        crt_L_[idx] = tables;
                        local_tables += tables;
                        local_log1pexp += math::log1pexp(H_[idx]);
                    }
                }
            }
            total_tables += local_tables;
            total_log1pexp += local_log1pexp;
        }

        const double post_shape = a_r_ + beta_ * static_cast<double>(total_tables);
        const double post_rate = b_r_ + beta_ * total_log1pexp;
        std::gamma_distribution<double> gamma_post(post_shape, 1.0 / post_rate);
        r_ = std::max(1e-8, gamma_post(rng));
    }

    /**
     * @brief Collapsed multi-step Metropolis-Hastings update on log(r) marginalizing
     * out CRT latent counts l_{i,j,l,t} analytically (Eq. 3.7). Automatically scales
     * proposal step size with active tensor size N*(N-1)*L*T_eff and runs multiple
     * sub-steps so r mixes rapidly even on large tensors without a free global intercept.
     */
    template <typename RNG>
    bool sample_r_marginal_mh(const data::NetworkTensor& Y,
                              RNG& rng,
                              double prop_sd = 0.25,
                              int n_substeps = 5) {
        validate_tensor_dims(Y);
        const int T_eff = T_ - t_start_;
        const std::size_t total_cells = static_cast<std::size_t>(N_) * N_ * L_ * T_eff;
        const double active_dyads = static_cast<double>(N_) * (N_ - 1) * L_ * T_eff;
        const double scaled_sd = std::min(prop_sd, 3.0 / std::sqrt(std::max(1.0, active_dyads)));

        std::uniform_real_distribution<double> unif(0.0, 1.0);
        bool any_accepted = false;

        for (int sub = 0; sub < n_substeps; ++sub) {
            const double step_sd = (sub % 2 == 0) ? scaled_sd : (2.5 * scaled_sd);
            std::normal_distribution<double> norm(0.0, step_sd);

            const double log_r_curr = std::log(r_);
            const double log_r_prop = log_r_curr + norm(rng);
            const double r_prop = std::exp(log_r_prop);
            if (!std::isfinite(r_prop) || r_prop <= 1e-8) {
                continue;
            }

            const double lgamma_r_curr = std::lgamma(r_);
            const double lgamma_r_prop = std::lgamma(r_prop);
            double ll_diff = 0.0;

#pragma omp parallel for schedule(static) reduction(+ : ll_diff) if (total_cells > 4096)
            for (int i = 0; i < N_; ++i) {
                double local_diff = 0.0;
                for (int j = 0; j < N_; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = 0; l < L_; ++l) {
                        std::size_t idx = index(i, j, l, t_start_);
                        for (int t = t_start_; t < T_; ++t, ++idx) {
                            const double y_val = static_cast<double>(Y(i, j, l, t));
                            const double log1pe = math::log1pexp(H_[idx]);
                            const double ll_prop = std::lgamma(y_val + r_prop) - lgamma_r_prop
                                                   - (y_val + r_prop) * log1pe;
                            const double ll_curr = std::lgamma(y_val + r_) - lgamma_r_curr
                                                   - (y_val + r_) * log1pe;
                            local_diff += (ll_prop - ll_curr);
                        }
                    }
                }
                ll_diff += local_diff;
            }

            // Gamma(a_r, b_r) prior on r with Jacobian |dr / d(log r)| = r -> log p(log r) = a_r * log(r) - b_r * r
            const double log_prior_diff =
                a_r_ * (log_r_prop - log_r_curr) - b_r_ * (r_prop - r_);

            const double log_alpha = beta_ * ll_diff + log_prior_diff;
            if (std::log(std::max(1e-300, unif(rng))) < log_alpha) {
                r_ = r_prop;
                any_accepted = true;
            }
        }
        return any_accepted;
    }

    /**
     * @brief Exact untempered Negative Binomial log-likelihood summed over active off-diagonal entries
     * (Eq. 3.7). Used for Parallel Tempering swap ratios, WAIC, and diagnostics.
     */
    double log_likelihood(const data::NetworkTensor& Y) const {
        validate_tensor_dims(Y);
        const double lgamma_r = std::lgamma(r_);
        const int T_eff = T_ - t_start_;
        const std::size_t total_cells = static_cast<std::size_t>(N_) * N_ * L_ * T_eff;
        double ll = 0.0;

#pragma omp parallel for schedule(static) reduction(+ : ll) if (total_cells > 4096)
        for (int i = 0; i < N_; ++i) {
            double local_ll = 0.0;
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    std::size_t idx = index(i, j, l, t_start_);
                    for (int t = t_start_; t < T_; ++t, ++idx) {
                        const double y_val = static_cast<double>(Y(i, j, l, t));
                        const double h_val = H_[idx];
                        local_ll += std::lgamma(y_val + r_) - lgamma_r - std::lgamma(y_val + 1.0)
                                    + y_val * h_val - (y_val + r_) * math::log1pexp(h_val);
                    }
                }
            }
            ll += local_ll;
        }
        return ll;
    }

    /**
     * @brief Tempered quadratic Polya-Gamma augmented log-likelihood term.
     */
    double augmented_quadratic_potential(const data::NetworkTensor& Y) const {
        validate_tensor_dims(Y);
        double pot = 0.0;
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    std::size_t idx = index(i, j, l, t_start_);
                    for (int t = t_start_; t < T_; ++t, ++idx) {
                        const double z_val = 0.5 * beta_ * (static_cast<double>(Y(i, j, l, t)) - r_);
                        const double h_val = H_[idx];
                        pot += z_val * h_val - 0.5 * omega_[idx] * h_val * h_val;
                    }
                }
            }
        }
        return pot;
    }

private:
    void validate_tensor_dims(const data::NetworkTensor& Y) const {
        if (Y.N() != N_ || Y.L() != L_ || Y.T() != T_) {
            throw std::invalid_argument("NetworkTensor dimensions do not match AugmentationState");
        }
    }

    int N_;
    int L_;
    int T_;
    int t_start_;
    double a_r_;
    double b_r_;
    double r_;
    double beta_;
    std::vector<double> H_;
    std::vector<double> omega_;
    std::vector<int64_t> crt_L_;
};

}  // namespace cdbn::inference