#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/distributions/crt.hpp"
#include "cdbn/distributions/polya_gamma.hpp"
#include "cdbn/math/numerics.hpp"

namespace cdbn::inference {

/**
 * @brief Data-augmentation state (Omega, L, H, r) for the Negative Binomial
 * log-ratio likelihood y_{i,j,l,t} ~ NB(r * exp(h_{i,j,l,t}), r)
 * (Sections 2.3.2, 3.2, 4.3, and 5.4; Eqs. 3.7-3.9, 3.13-3.14).
 *
 * Supports static (L=1, T=1, t_start=0), multilayer (T=1, t_start=0),
 * dynamic (L=1, t_start=0), and lag-1 autoregressive (t_start=1) models.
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
     * @brief Latent centered count z_{i,j,l,t} = 0.5 * (y_{i,j,l,t} - r) (Eq. 3.8).
     */
    double z(int i, int j, int l, int t, const data::NetworkTensor& Y) const noexcept {
        return 0.5 * (static_cast<double>(Y(i, j, l, t)) - r_);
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
     * @brief Step 1 of Gibbs sampler: draws omega_{i,j,l,t} ~ PG(y_{i,j,l,t} + r, h_{i,j,l,t})
     * independently across all active off-diagonal entries (Eq. 3.9).
     */
    template <typename RNG>
    void sample_polya_gamma(const data::NetworkTensor& Y, RNG& rng) {
        validate_tensor_dims(Y);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        const std::size_t idx = index(i, j, l, t);
                        const double b = static_cast<double>(Y(i, j, l, t)) + r_;
                        omega_[idx] = distributions::sample_pg(b, H_[idx], rng);
                    }
                }
            }
        }
    }

    /**
     * @brief Step 4 of Gibbs sampler: draws l_{i,j,l,t} ~ CRT(y_{i,j,l,t}, r) (Eq. 3.13)
     * and updates r ~ Gamma(a_r + sum l_{i,j,l,t}, b_r + sum log(1 + exp(h_{i,j,l,t})))
     * in shape-rate parameterization (Eq. 3.14).
     */
    template <typename RNG>
    void sample_crt_and_dispersion(const data::NetworkTensor& Y, RNG& rng) {
        validate_tensor_dims(Y);
        int64_t total_tables = 0;
        double total_log1pexp = 0.0;

        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        const std::size_t idx = index(i, j, l, t);
                        const int64_t y_val = Y(i, j, l, t);
                        const int64_t tables = distributions::sample_crt(y_val, r_, rng);
                        crt_L_[idx] = tables;
                        total_tables += tables;
                        total_log1pexp += math::log1pexp(H_[idx]);
                    }
                }
            }
        }

        const double post_shape = a_r_ + static_cast<double>(total_tables);
        const double post_rate = b_r_ + total_log1pexp;
        // std::gamma_distribution takes (shape, scale = 1 / rate)
        std::gamma_distribution<double> gamma_post(post_shape, 1.0 / post_rate);
        r_ = std::max(1e-8, gamma_post(rng));
    }

    /**
     * @brief Exact Negative Binomial log-likelihood summed over active off-diagonal entries
     * (Eq. 3.7). Used for posterior predictive diagnostics, WAIC, and convergence checks.
     */
    double log_likelihood(const data::NetworkTensor& Y) const {
        validate_tensor_dims(Y);
        const double lgamma_r = std::lgamma(r_);
        double ll = 0.0;

        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        const double y_val = static_cast<double>(Y(i, j, l, t));
                        const double h_val = H(i, j, l, t);
                        ll += std::lgamma(y_val + r_) - lgamma_r - std::lgamma(y_val + 1.0)
                              + y_val * h_val - (y_val + r_) * math::log1pexp(h_val);
                    }
                }
            }
        }
        return ll;
    }

    /**
     * @brief Quadratic Polya-Gamma augmented log-likelihood term
     * sum_{i != j, l, t >= t_start} (z_{i,j,l,t} * h_{i,j,l,t} - 0.5 * omega_{i,j,l,t} * h_{i,j,l,t}^2)
     * (Eq. 3.8).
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
                    for (int t = t_start_; t < T_; ++t) {
                        const std::size_t idx = index(i, j, l, t);
                        const double z_val = 0.5 * (static_cast<double>(Y(i, j, l, t)) - r_);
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
    std::vector<double> H_;
    std::vector<double> omega_;
    std::vector<int64_t> crt_L_;
};

}  // namespace cdbn::inference