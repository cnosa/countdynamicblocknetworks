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
 * @brief Node-specific out-degree and in-degree log-propensities a^{out}, a^{in}
 * subject to the global sum-to-zero constraints sum_i a_i^{out} = sum_j a_j^{in} = 0
 * (Section 3.1.1, Eq. 3.4; Section 3.1.2; Section 3.2.1, Eqs. 3.11-3.12).
 *
 * Supports both global propensities (per_layer = false, used in Chapter 3, Section 4.1.1,
 * Section 4.2, and Chapter 5) and layer-specific propensities (per_layer = true, used in
 * Sections 4.1.2-4.1.3).
 */
class DegreeEffect {
public:
    DegreeEffect(int n_nodes,
                 int n_layers = 1,
                 double sigma_a = 1.0,
                 bool per_layer = false)
        : N_(n_nodes),
          L_eff_(per_layer ? n_layers : 1),
          per_layer_(per_layer),
          sigma_a_(sigma_a),
          inv_sigma_a_sq_(1.0 / (sigma_a * sigma_a)),
          a_out_(static_cast<std::size_t>(n_nodes) * L_eff_, 0.0),
          a_in_(static_cast<std::size_t>(n_nodes) * L_eff_, 0.0) {
        if (N_ < 2 || n_layers < 1) {
            throw std::invalid_argument("DegreeEffect requires N >= 2 and L >= 1");
        }
        if (sigma_a_ <= 0.0 || !std::isfinite(sigma_a_)) {
            throw std::invalid_argument("DegreeEffect requires finite sigma_a > 0");
        }
    }

    int N() const noexcept { return N_; }
    int L_eff() const noexcept { return L_eff_; }
    bool per_layer() const noexcept { return per_layer_; }
    double sigma_a() const noexcept { return sigma_a_; }

    double out(int i, int l = 0) const noexcept {
        return a_out_[idx(i, l)];
    }

    double in(int j, int l = 0) const noexcept {
        return a_in_[idx(j, l)];
    }

    const std::vector<double>& raw_out() const noexcept { return a_out_; }
    const std::vector<double>& raw_in() const noexcept { return a_in_; }

    void set_parameters(const std::vector<double>& new_out, const std::vector<double>& new_in) {
        if (new_out.size() != a_out_.size() || new_in.size() != a_in_.size()) {
            throw std::invalid_argument("DegreeEffect parameter vector size mismatch");
        }
        a_out_ = new_out;
        a_in_ = new_in;
        center_uniformly();
    }

    /**
     * @brief Adds (a_i^{out} + a_j^{in}) to state.H across all active off-diagonal entries.
     */
    void add_to_predictor(inference::AugmentationState& state) const {
        validate_state(state);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < state.L(); ++l) {
                    const double contrib = out(i, l) + in(j, l);
                    for (int t = state.t_start(); t < state.T(); ++t) {
                        state.H(i, j, l, t) += contrib;
                    }
                }
            }
        }
    }

    /**
     * @brief Exact constrained Gibbs update for a^{out} and a^{in} via precision-weighted
     * projection onto the zero-sum hyperplane 1_N^T a = 0 (Eqs. 3.11-3.12), updating state.H
     * incrementally in O(N^2 L T) operations.
     */
    template <typename RNG>
    void update(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        validate_state(state);
        update_out_degrees(Y, state, rng);
        update_in_degrees(Y, state, rng);
    }

private:
    std::size_t idx(int i, int l) const noexcept {
        const int l_slot = per_layer_ ? l : 0;
        return static_cast<std::size_t>(l_slot) * N_ + i;
    }

    void validate_state(const inference::AugmentationState& state) const {
        if (state.N() != N_) {
            throw std::invalid_argument("DegreeEffect N does not match AugmentationState");
        }
        if (per_layer_ && state.L() != L_eff_) {
            throw std::invalid_argument("DegreeEffect per-layer dimension mismatch");
        }
    }

    void center_uniformly() noexcept {
        for (int s = 0; s < L_eff_; ++s) {
            double sum_o = 0.0;
            double sum_i = 0.0;
            for (int i = 0; i < N_; ++i) {
                sum_o += a_out_[static_cast<std::size_t>(s) * N_ + i];
                sum_i += a_in_[static_cast<std::size_t>(s) * N_ + i];
            }
            const double mean_o = sum_o / static_cast<double>(N_);
            const double mean_i = sum_i / static_cast<double>(N_);
            for (int i = 0; i < N_; ++i) {
                a_out_[static_cast<std::size_t>(s) * N_ + i] -= mean_o;
                a_in_[static_cast<std::size_t>(s) * N_ + i] -= mean_i;
            }
        }
    }

    template <typename RNG>
    void update_out_degrees(const data::NetworkTensor& Y,
                            inference::AugmentationState& state,
                            RNG& rng) {
        std::normal_distribution<double> std_norm(0.0, 1.0);
        std::vector<double> inv_tau(N_, 0.0);
        std::vector<double> tilde_a(N_, 0.0);

        for (int s = 0; s < L_eff_; ++s) {
            const int l_begin = per_layer_ ? s : 0;
            const int l_end = per_layer_ ? (s + 1) : state.L();

            double sum_inv_tau = 0.0;
            double sum_tilde_a = 0.0;

            for (int i = 0; i < N_; ++i) {
                const double old_a = a_out_[static_cast<std::size_t>(s) * N_ + i];
                double tau_i = inv_sigma_a_sq_;
                double rhs_i = 0.0;

                for (int j = 0; j < N_; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = l_begin; l < l_end; ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            const double w = state.omega(i, j, l, t);
                            const double z = state.z(i, j, l, t, Y);
                            const double h_rem = state.H(i, j, l, t) - old_a;
                            tau_i += w;
                            rhs_i += z - w * h_rem;
                        }
                    }
                }

                const double var_i = 1.0 / tau_i;
                const double mean_i = var_i * rhs_i;
                const double draw_i = mean_i + std::sqrt(var_i) * std_norm(rng);

                inv_tau[i] = var_i;
                tilde_a[i] = draw_i;
                sum_inv_tau += var_i;
                sum_tilde_a += draw_i;
            }

            // Precision-weighted projection onto 1_N^T a^{out} = 0 (Eq. 3.11)
            const double lagrange_mult = sum_tilde_a / sum_inv_tau;
            for (int i = 0; i < N_; ++i) {
                const double old_a = a_out_[static_cast<std::size_t>(s) * N_ + i];
                const double new_a = tilde_a[i] - lagrange_mult * inv_tau[i];
                const double diff = new_a - old_a;
                a_out_[static_cast<std::size_t>(s) * N_ + i] = new_a;

                for (int j = 0; j < N_; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = l_begin; l < l_end; ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            state.H(i, j, l, t) += diff;
                        }
                    }
                }
            }
        }
    }

    template <typename RNG>
    void update_in_degrees(const data::NetworkTensor& Y,
                           inference::AugmentationState& state,
                           RNG& rng) {
        std::normal_distribution<double> std_norm(0.0, 1.0);
        std::vector<double> inv_tau(N_, 0.0);
        std::vector<double> tilde_a(N_, 0.0);

        for (int s = 0; s < L_eff_; ++s) {
            const int l_begin = per_layer_ ? s : 0;
            const int l_end = per_layer_ ? (s + 1) : state.L();

            double sum_inv_tau = 0.0;
            double sum_tilde_a = 0.0;

            for (int j = 0; j < N_; ++j) {
                const double old_a = a_in_[static_cast<std::size_t>(s) * N_ + j];
                double tau_j = inv_sigma_a_sq_;
                double rhs_j = 0.0;

                for (int i = 0; i < N_; ++i) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = l_begin; l < l_end; ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            const double w = state.omega(i, j, l, t);
                            const double z = state.z(i, j, l, t, Y);
                            const double h_rem = state.H(i, j, l, t) - old_a;
                            tau_j += w;
                            rhs_j += z - w * h_rem;
                        }
                    }
                }

                const double var_j = 1.0 / tau_j;
                const double mean_j = var_j * rhs_j;
                const double draw_j = mean_j + std::sqrt(var_j) * std_norm(rng);

                inv_tau[j] = var_j;
                tilde_a[j] = draw_j;
                sum_inv_tau += var_j;
                sum_tilde_a += draw_j;
            }

            // Precision-weighted projection onto 1_N^T a^{in} = 0 (Eq. 3.12)
            const double lagrange_mult = sum_tilde_a / sum_inv_tau;
            for (int j = 0; j < N_; ++j) {
                const double old_a = a_in_[static_cast<std::size_t>(s) * N_ + j];
                const double new_a = tilde_a[j] - lagrange_mult * inv_tau[j];
                const double diff = new_a - old_a;
                a_in_[static_cast<std::size_t>(s) * N_ + j] = new_a;

                for (int i = 0; i < N_; ++i) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = l_begin; l < l_end; ++l) {
                        for (int t = state.t_start(); t < state.T(); ++t) {
                            state.H(i, j, l, t) += diff;
                        }
                    }
                }
            }
        }
    }

    int N_;
    int L_eff_;
    bool per_layer_;
    double sigma_a_;
    double inv_sigma_a_sq_;
    std::vector<double> a_out_;
    std::vector<double> a_in_;
};

}  // namespace cdbn::predictors