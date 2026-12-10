#pragma once

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"

namespace cdbn::predictors {

/**
 * @brief Homogeneous additive intercept mu_{l,t} = mu_0 + alpha_l + delta_t
 * subject to sum_{l=0}^{L-1} alpha_l = 0 and sum_{t=t_start}^{T-1} delta_t = 0
 * (Chapter 5, Section 5.1 & Section 5.2.2).
 */
class InterceptEffect {
public:
    InterceptEffect(int n_layers,
                    int n_time,
                    int t_start = 1,
                    double m0 = 0.0,
                    double sigma_mu0 = 5.0,
                    double sigma_alpha = 1.0,
                    double sigma_delta = 1.0)
        : L_(n_layers),
          T_(n_time),
          t_start_(t_start),
          T_eff_(n_time - t_start),
          m0_(m0),
          sigma_mu0_(sigma_mu0),
          sigma_alpha_(sigma_alpha),
          sigma_delta_(sigma_delta),
          inv_var_mu0_(1.0 / (sigma_mu0 * sigma_mu0)),
          inv_var_alpha_(1.0 / (sigma_alpha * sigma_alpha)),
          inv_var_delta_(1.0 / (sigma_delta * sigma_delta)),
          mu0_(m0),
          alpha_(n_layers, 0.0),
          delta_(n_time - t_start, 0.0) {
        if (L_ < 1 || T_ < 1 || t_start_ < 0 || t_start_ >= T_) {
            throw std::invalid_argument("Invalid dimensions in InterceptEffect");
        }
        if (sigma_mu0_ <= 0.0 || sigma_alpha_ <= 0.0 || sigma_delta_ <= 0.0 ||
            !std::isfinite(m0_) || !std::isfinite(sigma_mu0_) ||
            !std::isfinite(sigma_alpha_) || !std::isfinite(sigma_delta_)) {
            throw std::invalid_argument("Invalid prior hyperparameters in InterceptEffect");
        }
    }

    int L() const noexcept { return L_; }
    int T() const noexcept { return T_; }
    int t_start() const noexcept { return t_start_; }
    int T_eff() const noexcept { return T_eff_; }

    double m0() const noexcept { return m0_; }
    double sigma_mu0() const noexcept { return sigma_mu0_; }
    double sigma_alpha() const noexcept { return sigma_alpha_; }
    double sigma_delta() const noexcept { return sigma_delta_; }
    double inv_var_mu0() const noexcept { return inv_var_mu0_; }
    double inv_var_alpha() const noexcept { return inv_var_alpha_; }
    double inv_var_delta() const noexcept { return inv_var_delta_; }

    double mu0() const noexcept { return mu0_; }
    const std::vector<double>& alpha() const noexcept { return alpha_; }
    const std::vector<double>& delta() const noexcept { return delta_; }

    double operator()(int l, int t) const noexcept {
        return mu0_ + alpha_[l] + delta_[t - t_start_];
    }

    void set_parameters(double mu0,
                        const std::vector<double>& alpha,
                        const std::vector<double>& delta) {
        if (static_cast<int>(alpha.size()) != L_ || static_cast<int>(delta.size()) != T_eff_) {
            throw std::invalid_argument("InterceptEffect parameter dimension mismatch");
        }
        mu0_ = mu0;
        alpha_ = alpha;
        delta_ = delta;
        center_vectors();
    }

    /**
     * @brief Adds mu_{l,t} = mu_0 + alpha_l + delta_t to state.H across all active off-diagonal entries.
     */
    void add_to_predictor(inference::AugmentationState& state) const {
        validate_state(state);
        for (int i = 0; i < state.N(); ++i) {
            for (int j = 0; j < state.N(); ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        state.H(i, j, l, t) += (*this)(l, t);
                    }
                }
            }
        }
    }

    /**
     * @brief Exact conjugate Gibbs updates for mu_0, alpha (if L > 1), and delta (if T_eff > 1)
     * with precision-weighted sum-to-zero projections, updating state.H incrementally.
     */
    template <typename RNG>
    void update(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        validate_state(state);
        update_mu0(Y, state, rng);
        if (L_ > 1) {
            update_alpha(Y, state, rng);
        }
        if (T_eff_ > 1) {
            update_delta(Y, state, rng);
        }
    }

private:
    void validate_state(const inference::AugmentationState& state) const {
        if (state.L() != L_ || state.T() != T_ || state.t_start() != t_start_) {
            throw std::invalid_argument("InterceptEffect dimensions do not match AugmentationState");
        }
    }

    void center_vectors() noexcept {
        if (L_ > 1) {
            double sum_a = 0.0;
            for (double v : alpha_) {
                sum_a += v;
            }
            const double mean_a = sum_a / static_cast<double>(L_);
            for (double& v : alpha_) {
                v -= mean_a;
            }
        } else {
            alpha_[0] = 0.0;
        }

        if (T_eff_ > 1) {
            double sum_d = 0.0;
            for (double v : delta_) {
                sum_d += v;
            }
            const double mean_d = sum_d / static_cast<double>(T_eff_);
            for (double& v : delta_) {
                v -= mean_d;
            }
        } else {
            delta_[0] = 0.0;
        }
    }

    template <typename RNG>
    void update_mu0(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        const int N = state.N();
        double sum_w = 0.0;
        double sum_r = 0.0;

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double h_rem = state.H(i, j, l, t) - mu0_;
                        sum_w += w;
                        sum_r += z - w * h_rem;
                    }
                }
            }
        }

        std::normal_distribution<double> std_norm(0.0, 1.0);
        const double post_var = 1.0 / (inv_var_mu0_ + sum_w);
        const double post_mean = post_var * (m0_ * inv_var_mu0_ + sum_r);
        const double new_mu0 = post_mean + std::sqrt(post_var) * std_norm(rng);
        const double diff = new_mu0 - mu0_;
        mu0_ = new_mu0;

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        state.H(i, j, l, t) += diff;
                    }
                }
            }
        }
    }

    template <typename RNG>
    void update_alpha(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        const int N = state.N();
        std::normal_distribution<double> std_norm(0.0, 1.0);
        std::vector<double> inv_tau(L_, 0.0);
        std::vector<double> tilde_a(L_, 0.0);
        double sum_inv_tau = 0.0;
        double sum_tilde = 0.0;

        for (int l = 0; l < L_; ++l) {
            const double old_a = alpha_[l];
            double tau = inv_var_alpha_;
            double rhs = 0.0;

            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int t = t_start_; t < T_; ++t) {
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double h_rem = state.H(i, j, l, t) - old_a;
                        tau += w;
                        rhs += z - w * h_rem;
                    }
                }
            }

            const double var_l = 1.0 / tau;
            const double draw_l = var_l * rhs + std::sqrt(var_l) * std_norm(rng);
            inv_tau[l] = var_l;
            tilde_a[l] = draw_l;
            sum_inv_tau += var_l;
            sum_tilde += draw_l;
        }

        const double lagrange = sum_tilde / sum_inv_tau;
        for (int l = 0; l < L_; ++l) {
            const double new_a = tilde_a[l] - lagrange * inv_tau[l];
            const double diff = new_a - alpha_[l];
            alpha_[l] = new_a;

            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int t = t_start_; t < T_; ++t) {
                        state.H(i, j, l, t) += diff;
                    }
                }
            }
        }
    }

    template <typename RNG>
    void update_delta(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        const int N = state.N();
        std::normal_distribution<double> std_norm(0.0, 1.0);
        std::vector<double> inv_tau(T_eff_, 0.0);
        std::vector<double> tilde_d(T_eff_, 0.0);
        double sum_inv_tau = 0.0;
        double sum_tilde = 0.0;

        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;
            const double old_d = delta_[t_off];
            double tau = inv_var_delta_;
            double rhs = 0.0;

            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = 0; l < L_; ++l) {
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double h_rem = state.H(i, j, l, t) - old_d;
                        tau += w;
                        rhs += z - w * h_rem;
                    }
                }
            }

            const double var_t = 1.0 / tau;
            const double draw_t = var_t * rhs + std::sqrt(var_t) * std_norm(rng);
            inv_tau[t_off] = var_t;
            tilde_d[t_off] = draw_t;
            sum_inv_tau += var_t;
            sum_tilde += draw_t;
        }

        const double lagrange = sum_tilde / sum_inv_tau;
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;
            const double new_d = tilde_d[t_off] - lagrange * inv_tau[t_off];
            const double diff = new_d - delta_[t_off];
            delta_[t_off] = new_d;

            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = 0; l < L_; ++l) {
                        state.H(i, j, l, t) += diff;
                    }
                }
            }
        }
    }

    int L_;
    int T_;
    int t_start_;
    int T_eff_;
    double m0_;
    double sigma_mu0_;
    double sigma_alpha_;
    double sigma_delta_;
    double inv_var_mu0_;
    double inv_var_alpha_;
    double inv_var_delta_;
    double mu0_;
    std::vector<double> alpha_;
    std::vector<double> delta_;
};

}  // namespace cdbn::predictors