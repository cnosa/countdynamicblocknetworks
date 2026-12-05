#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"

namespace cdbn::predictors {

namespace detail {

/**
 * @brief In-place Cholesky factorization of a symmetric positive-definite D x D matrix A = L L^T
 * (row-major). Adds tiny diagonal jitter if needed for numerical stability.
 */
inline void spd_cholesky(int D, std::vector<double>& A) {
    for (int attempt = 0; attempt < 6; ++attempt) {
        std::vector<double> L = A;
        if (attempt > 0) {
            const double jitter = std::pow(10.0, -12 + 2 * attempt);
            for (int d = 0; d < D; ++d) {
                L[static_cast<std::size_t>(d) * D + d] += jitter;
            }
        }
        bool ok = true;
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = L[static_cast<std::size_t>(i) * D + j];
                for (int k = 0; k < j; ++k) {
                    sum -= L[static_cast<std::size_t>(i) * D + k] *
                           L[static_cast<std::size_t>(j) * D + k];
                }
                if (i == j) {
                    if (sum <= 1e-15 || !std::isfinite(sum)) {
                        ok = false;
                        break;
                    }
                    L[static_cast<std::size_t>(i) * D + j] = std::sqrt(sum);
                } else {
                    L[static_cast<std::size_t>(i) * D + j] =
                        sum / L[static_cast<std::size_t>(j) * D + j];
                }
            }
            if (!ok) {
                break;
            }
            for (int j = i + 1; j < D; ++j) {
                L[static_cast<std::size_t>(i) * D + j] = 0.0;
            }
        }
        if (ok) {
            A = std::move(L);
            return;
        }
    }
    throw std::runtime_error("SPD Cholesky factorization failed in MLTR");
}

/**
 * @brief Draws x ~ Normal_D(P^{-1} b, P^{-1}) given precision matrix P and linear term b
 * via Cholesky factorization P = L L^T: solves L y = b, then L^T x = y + z with z ~ N(0, I_D).
 */
template <typename RNG>
inline std::vector<double> sample_mvnormal_canonical(int D,
                                                     std::vector<double> P,
                                                     const std::vector<double>& b,
                                                     RNG& rng) {
    spd_cholesky(D, P);
    // Forward substitution: L * y = b
    std::vector<double> y(D, 0.0);
    for (int i = 0; i < D; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) {
            sum -= P[static_cast<std::size_t>(i) * D + k] * y[k];
        }
        y[i] = sum / P[static_cast<std::size_t>(i) * D + i];
    }

    // Perturb: rhs = y + z
    std::normal_distribution<double> std_norm(0.0, 1.0);
    std::vector<double> rhs(D, 0.0);
    for (int i = 0; i < D; ++i) {
        rhs[i] = y[i] + std_norm(rng);
    }

    // Backward substitution: L^T * x = rhs
    std::vector<double> x(D, 0.0);
    for (int i = D - 1; i >= 0; --i) {
        double sum = rhs[i];
        for (int k = i + 1; k < D; ++k) {
            sum -= P[static_cast<std::size_t>(k) * D + i] * x[k];
        }
        x[i] = sum / P[static_cast<std::size_t>(i) * D + i];
    }
    return x;
}

inline double frobenius_norm(const std::vector<double>& M) noexcept {
    double ss = 0.0;
    for (double v : M) {
        ss += v * v;
    }
    return std::sqrt(ss);
}

}  // namespace detail

/**
 * @brief Node-level Multilinear Tensor Regression predictor (Chapter 5, Eq. 5.1):
 *   M_t^{MLTR} = X_t x_1 B^{(1)} x_2 B^{(2)} x_3 B^{(3)}
 * with B^{(1)}, B^{(2)} in R^{N x N} identified via ||B^{(1)}||_F = ||B^{(2)}||_F = 1
 * and B^{(3)} in R^{L x L}.
 */
class MLTREffect {
public:
    MLTREffect(int n_nodes,
               int n_layers,
               int n_time,
               std::vector<double> X_covariates,
               int t_start = 1,
               double rho_B1 = -1.0,
               double sigma_B1 = 0.25,
               double rho_B2 = -1.0,
               double sigma_B2 = 0.25,
               double rho_B3 = 1.0,
               double sigma_B3 = 0.5)
        : N_(n_nodes),
          L_(n_layers),
          T_(n_time),
          t_start_(t_start),
          T_eff_(n_time - t_start),
          X_(std::move(X_covariates)),
          rho_B1_(rho_B1 > 0.0 ? rho_B1 : (1.0 / std::sqrt(static_cast<double>(n_nodes)))),
          sigma_B1_(sigma_B1),
          rho_B2_(rho_B2 > 0.0 ? rho_B2 : (1.0 / std::sqrt(static_cast<double>(n_nodes)))),
          sigma_B2_(sigma_B2),
          rho_B3_(rho_B3),
          sigma_B3_(sigma_B3),
          inv_var_B1_(1.0 / (sigma_B1 * sigma_B1)),
          inv_var_B2_(1.0 / (sigma_B2 * sigma_B2)),
          inv_var_B3_(1.0 / (sigma_B3 * sigma_B3)),
          B1_(static_cast<std::size_t>(n_nodes) * n_nodes, 0.0),
          B2_(static_cast<std::size_t>(n_nodes) * n_nodes, 0.0),
          B3_(static_cast<std::size_t>(n_layers) * n_layers, 0.0),
          cached_M_(static_cast<std::size_t>(n_nodes) * n_nodes * n_layers * (n_time - t_start), 0.0) {
        if (N_ < 2 || L_ < 1 || T_ < 1 || t_start_ < 0 || t_start_ >= T_) {
            throw std::invalid_argument("Invalid dimensions in MLTREffect");
        }
        const std::size_t expected_X = static_cast<std::size_t>(N_) * N_ * L_ * T_eff_;
        if (X_.size() != expected_X) {
            throw std::invalid_argument("Covariate tensor X size mismatch in MLTREffect");
        }
        if (sigma_B1_ <= 0.0 || sigma_B2_ <= 0.0 || sigma_B3_ <= 0.0) {
            throw std::invalid_argument("MLTREffect requires positive prior standard deviations");
        }

        // Initialize B1 = (1/sqrt(N)) I_N, B2 = (1/sqrt(N)) I_N, B3 = 0.5 * I_L
        const double inv_sqrt_N = 1.0 / std::sqrt(static_cast<double>(N_));
        for (int i = 0; i < N_; ++i) {
            B1_[static_cast<std::size_t>(i) * N_ + i] = inv_sqrt_N;
            B2_[static_cast<std::size_t>(i) * N_ + i] = inv_sqrt_N;
        }
        for (int l = 0; l < L_; ++l) {
            B3_[static_cast<std::size_t>(l) * L_ + l] = 0.5;
        }
        recompute_cached_M();
    }

    int N() const noexcept { return N_; }
    int L() const noexcept { return L_; }
    int T() const noexcept { return T_; }
    int t_start() const noexcept { return t_start_; }
    int T_eff() const noexcept { return T_eff_; }

    const std::vector<double>& B1() const noexcept { return B1_; }
    const std::vector<double>& B2() const noexcept { return B2_; }
    const std::vector<double>& B3() const noexcept { return B3_; }
    const std::vector<double>& cached_predictor() const noexcept { return cached_M_; }

    double B1(int i, int i_prime) const noexcept {
        return B1_[static_cast<std::size_t>(i) * N_ + i_prime];
    }
    double B2(int j, int j_prime) const noexcept {
        return B2_[static_cast<std::size_t>(j) * N_ + j_prime];
    }
    double B3(int l, int l_prime) const noexcept {
        return B3_[static_cast<std::size_t>(l) * L_ + l_prime];
    }

    double X(int i, int j, int l, int t_off) const noexcept {
        return X_[(((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off];
    }

    double M(int i, int j, int l, int t_off) const noexcept {
        return cached_M_[(((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off];
    }

    void set_matrices(std::vector<double> B1, std::vector<double> B2, std::vector<double> B3) {
        if (B1.size() != static_cast<std::size_t>(N_) * N_ ||
            B2.size() != static_cast<std::size_t>(N_) * N_ ||
            B3.size() != static_cast<std::size_t>(L_) * L_) {
            throw std::invalid_argument("MLTREffect matrix dimension mismatch");
        }
        B1_ = std::move(B1);
        B2_ = std::move(B2);
        B3_ = std::move(B3);
        enforce_frobenius_identification();
        recompute_cached_M();
    }

    /**
     * @brief Adds M_{i,j,l,t}^{MLTR} to state.H across all active off-diagonal entries.
     */
    void add_to_predictor(inference::AugmentationState& state) const {
        validate_state(state);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        state.H(i, j, l, t_start_ + t_off) += M(i, j, l, t_off);
                    }
                }
            }
        }
    }

    /**
     * @brief Block-wise row-conditional Gaussian Gibbs updates for B^{(1)}, B^{(2)}, and B^{(3)}
     * (Section 5.4), preserving ||B^{(1)}||_F = ||B^{(2)}||_F = 1 and synchronizing state.H.
     */
    template <typename RNG>
    void update(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        validate_state(state);
        update_B1(Y, state, rng);
        update_B2(Y, state, rng);
        update_B3(Y, state, rng);
    }

private:
    void validate_state(const inference::AugmentationState& state) const {
        if (state.N() != N_ || state.L() != L_ || state.T() != T_ || state.t_start() != t_start_) {
            throw std::invalid_argument("MLTREffect dimensions do not match AugmentationState");
        }
    }

    void enforce_frobenius_identification() noexcept {
        const double s1 = detail::frobenius_norm(B1_);
        if (s1 > 1e-12) {
            const double inv_s1 = 1.0 / s1;
            for (double& v : B1_) {
                v *= inv_s1;
            }
            for (double& v : B3_) {
                v *= s1;
            }
        }
        const double s2 = detail::frobenius_norm(B2_);
        if (s2 > 1e-12) {
            const double inv_s2 = 1.0 / s2;
            for (double& v : B2_) {
                v *= inv_s2;
            }
            for (double& v : B3_) {
                v *= s2;
            }
        }
    }

    void recompute_cached_M() {
        // Step 1: C3[i', j', l, t_off] = sum_{l'} B3(l, l') * X(i', j', l', t_off)
        std::vector<double> C3(static_cast<std::size_t>(N_) * N_ * L_ * T_eff_, 0.0);
        for (int ip = 0; ip < N_; ++ip) {
            for (int jp = 0; jp < N_; ++jp) {
                for (int l = 0; l < L_; ++l) {
                    for (int lp = 0; lp < L_; ++lp) {
                        const double b3 = B3(l, lp);
                        if (b3 == 0.0) {
                            continue;
                        }
                        for (int t_off = 0; t_off < T_eff_; ++t_off) {
                            const std::size_t idx =
                                (((static_cast<std::size_t>(ip) * N_ + jp) * L_ + l) * T_eff_) + t_off;
                            C3[idx] += b3 * X(ip, jp, lp, t_off);
                        }
                    }
                }
            }
        }

        // Step 2: C23[i', j, l, t_off] = sum_{j'} B2(j, j') * C3[i', j', l, t_off]
        std::vector<double> C23(static_cast<std::size_t>(N_) * N_ * L_ * T_eff_, 0.0);
        for (int ip = 0; ip < N_; ++ip) {
            for (int j = 0; j < N_; ++j) {
                for (int jp = 0; jp < N_; ++jp) {
                    const double b2 = B2(j, jp);
                    if (b2 == 0.0) {
                        continue;
                    }
                    for (int l = 0; l < L_; ++l) {
                        for (int t_off = 0; t_off < T_eff_; ++t_off) {
                            const std::size_t dst =
                                (((static_cast<std::size_t>(ip) * N_ + j) * L_ + l) * T_eff_) + t_off;
                            const std::size_t src =
                                (((static_cast<std::size_t>(ip) * N_ + jp) * L_ + l) * T_eff_) + t_off;
                            C23[dst] += b2 * C3[src];
                        }
                    }
                }
            }
        }

        // Step 3: M[i, j, l, t_off] = sum_{i'} B1(i, i') * C23[i', j, l, t_off]
        std::fill(cached_M_.begin(), cached_M_.end(), 0.0);
        for (int i = 0; i < N_; ++i) {
            for (int ip = 0; ip < N_; ++ip) {
                const double b1 = B1(i, ip);
                if (b1 == 0.0) {
                    continue;
                }
                for (int j = 0; j < N_; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int l = 0; l < L_; ++l) {
                        for (int t_off = 0; t_off < T_eff_; ++t_off) {
                            const std::size_t dst =
                                (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off;
                            const std::size_t src =
                                (((static_cast<std::size_t>(ip) * N_ + j) * L_ + l) * T_eff_) + t_off;
                            cached_M_[dst] += b1 * C23[src];
                        }
                    }
                }
            }
        }
    }

    template <typename RNG>
    void update_B1(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        // Precompute F1[(j, l, t_off), i'] = (X_t x_2 B2 x_3 B3)_{i', j, l}
        const std::size_t n_obs = static_cast<std::size_t>(N_) * L_ * T_eff_;
        std::vector<double> C3(static_cast<std::size_t>(N_) * N_ * L_ * T_eff_, 0.0);
        for (int ip = 0; ip < N_; ++ip) {
            for (int jp = 0; jp < N_; ++jp) {
                for (int l = 0; l < L_; ++l) {
                    for (int lp = 0; lp < L_; ++lp) {
                        const double b3 = B3(l, lp);
                        for (int t_off = 0; t_off < T_eff_; ++t_off) {
                            const std::size_t idx =
                                (((static_cast<std::size_t>(ip) * N_ + jp) * L_ + l) * T_eff_) + t_off;
                            C3[idx] += b3 * X(ip, jp, lp, t_off);
                        }
                    }
                }
            }
        }

        std::vector<double> F1(n_obs * N_, 0.0);
        for (int j = 0; j < N_; ++j) {
            for (int l = 0; l < L_; ++l) {
                for (int t_off = 0; t_off < T_eff_; ++t_off) {
                    const std::size_t row = (static_cast<std::size_t>(j) * L_ + l) * T_eff_ + t_off;
                    for (int ip = 0; ip < N_; ++ip) {
                        double val = 0.0;
                        for (int jp = 0; jp < N_; ++jp) {
                            const std::size_t c_idx =
                                (((static_cast<std::size_t>(ip) * N_ + jp) * L_ + l) * T_eff_) + t_off;
                            val += B2(j, jp) * C3[c_idx];
                        }
                        F1[row * N_ + ip] = val;
                    }
                }
            }
        }

        std::vector<double> P(static_cast<std::size_t>(N_) * N_, 0.0);
        std::vector<double> rhs(N_, 0.0);

        for (int i = 0; i < N_; ++i) {
            std::fill(P.begin(), P.end(), 0.0);
            std::fill(rhs.begin(), rhs.end(), 0.0);
            for (int d = 0; d < N_; ++d) {
                P[static_cast<std::size_t>(d) * N_ + d] = inv_var_B1_;
            }
            rhs[i] = inv_var_B1_ * rho_B1_;

            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        const int t = t_start_ + t_off;
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double old_m = M(i, j, l, t_off);
                        const double r_res = z - w * (state.H(i, j, l, t) - old_m);

                        const std::size_t f_row =
                            ((static_cast<std::size_t>(j) * L_ + l) * T_eff_ + t_off) * N_;
                        for (int p = 0; p < N_; ++p) {
                            const double fp = F1[f_row + p];
                            rhs[p] += r_res * fp;
                            const double w_fp = w * fp;
                            for (int q = p; q < N_; ++q) {
                                P[static_cast<std::size_t>(p) * N_ + q] += w_fp * F1[f_row + q];
                            }
                        }
                    }
                }
            }

            for (int p = 0; p < N_; ++p) {
                for (int q = 0; q < p; ++q) {
                    P[static_cast<std::size_t>(p) * N_ + q] =
                        P[static_cast<std::size_t>(q) * N_ + p];
                }
            }

            const std::vector<double> new_row = detail::sample_mvnormal_canonical(N_, P, rhs, rng);
            for (int ip = 0; ip < N_; ++ip) {
                B1_[static_cast<std::size_t>(i) * N_ + ip] = new_row[ip];
            }

            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        const std::size_t f_row =
                            ((static_cast<std::size_t>(j) * L_ + l) * T_eff_ + t_off) * N_;
                        double new_m = 0.0;
                        for (int ip = 0; ip < N_; ++ip) {
                            new_m += new_row[ip] * F1[f_row + ip];
                        }
                        const std::size_t m_idx =
                            (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off;
                        state.H(i, j, l, t_start_ + t_off) += (new_m - cached_M_[m_idx]);
                        cached_M_[m_idx] = new_m;
                    }
                }
            }
        }

        // Enforce ||B1||_F = 1 by transferring norm into B3 (leaves M and state.H invariant)
        const double s1 = detail::frobenius_norm(B1_);
        if (s1 > 1e-12) {
            const double inv_s1 = 1.0 / s1;
            for (double& v : B1_) {
                v *= inv_s1;
            }
            for (double& v : B3_) {
                v *= s1;
            }
        }
    }

    template <typename RNG>
    void update_B2(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        const std::size_t n_obs = static_cast<std::size_t>(N_) * L_ * T_eff_;
        std::vector<double> C3(static_cast<std::size_t>(N_) * N_ * L_ * T_eff_, 0.0);
        for (int ip = 0; ip < N_; ++ip) {
            for (int jp = 0; jp < N_; ++jp) {
                for (int l = 0; l < L_; ++l) {
                    for (int lp = 0; lp < L_; ++lp) {
                        const double b3 = B3(l, lp);
                        for (int t_off = 0; t_off < T_eff_; ++t_off) {
                            const std::size_t idx =
                                (((static_cast<std::size_t>(ip) * N_ + jp) * L_ + l) * T_eff_) + t_off;
                            C3[idx] += b3 * X(ip, jp, lp, t_off);
                        }
                    }
                }
            }
        }

        // F2[(i, l, t_off), j'] = (X_t x_1 B1 x_3 B3)_{i, j', l}
        std::vector<double> F2(n_obs * N_, 0.0);
        for (int i = 0; i < N_; ++i) {
            for (int l = 0; l < L_; ++l) {
                for (int t_off = 0; t_off < T_eff_; ++t_off) {
                    const std::size_t row = (static_cast<std::size_t>(i) * L_ + l) * T_eff_ + t_off;
                    for (int jp = 0; jp < N_; ++jp) {
                        double val = 0.0;
                        for (int ip = 0; ip < N_; ++ip) {
                            const std::size_t c_idx =
                                (((static_cast<std::size_t>(ip) * N_ + jp) * L_ + l) * T_eff_) + t_off;
                            val += B1(i, ip) * C3[c_idx];
                        }
                        F2[row * N_ + jp] = val;
                    }
                }
            }
        }

        std::vector<double> P(static_cast<std::size_t>(N_) * N_, 0.0);
        std::vector<double> rhs(N_, 0.0);

        for (int j = 0; j < N_; ++j) {
            std::fill(P.begin(), P.end(), 0.0);
            std::fill(rhs.begin(), rhs.end(), 0.0);
            for (int d = 0; d < N_; ++d) {
                P[static_cast<std::size_t>(d) * N_ + d] = inv_var_B2_;
            }
            rhs[j] = inv_var_B2_ * rho_B2_;

            for (int i = 0; i < N_; ++i) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        const int t = t_start_ + t_off;
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double old_m = M(i, j, l, t_off);
                        const double r_res = z - w * (state.H(i, j, l, t) - old_m);

                        const std::size_t f_row =
                            ((static_cast<std::size_t>(i) * L_ + l) * T_eff_ + t_off) * N_;
                        for (int p = 0; p < N_; ++p) {
                            const double fp = F2[f_row + p];
                            rhs[p] += r_res * fp;
                            const double w_fp = w * fp;
                            for (int q = p; q < N_; ++q) {
                                P[static_cast<std::size_t>(p) * N_ + q] += w_fp * F2[f_row + q];
                            }
                        }
                    }
                }
            }

            for (int p = 0; p < N_; ++p) {
                for (int q = 0; q < p; ++q) {
                    P[static_cast<std::size_t>(p) * N_ + q] =
                        P[static_cast<std::size_t>(q) * N_ + p];
                }
            }

            const std::vector<double> new_row = detail::sample_mvnormal_canonical(N_, P, rhs, rng);
            for (int jp = 0; jp < N_; ++jp) {
                B2_[static_cast<std::size_t>(j) * N_ + jp] = new_row[jp];
            }

            for (int i = 0; i < N_; ++i) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        const std::size_t f_row =
                            ((static_cast<std::size_t>(i) * L_ + l) * T_eff_ + t_off) * N_;
                        double new_m = 0.0;
                        for (int jp = 0; jp < N_; ++jp) {
                            new_m += new_row[jp] * F2[f_row + jp];
                        }
                        const std::size_t m_idx =
                            (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off;
                        state.H(i, j, l, t_start_ + t_off) += (new_m - cached_M_[m_idx]);
                        cached_M_[m_idx] = new_m;
                    }
                }
            }
        }

        // Enforce ||B2||_F = 1 by transferring norm into B3 (leaves M and state.H invariant)
        const double s2 = detail::frobenius_norm(B2_);
        if (s2 > 1e-12) {
            const double inv_s2 = 1.0 / s2;
            for (double& v : B2_) {
                v *= inv_s2;
            }
            for (double& v : B3_) {
                v *= s2;
            }
        }
    }

    template <typename RNG>
    void update_B3(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        // C1[i, j', l', t_off] = sum_{i'} B1(i, i') * X(i', j', l', t_off)
        std::vector<double> C1(static_cast<std::size_t>(N_) * N_ * L_ * T_eff_, 0.0);
        for (int i = 0; i < N_; ++i) {
            for (int ip = 0; ip < N_; ++ip) {
                const double b1 = B1(i, ip);
                for (int jp = 0; jp < N_; ++jp) {
                    for (int lp = 0; lp < L_; ++lp) {
                        for (int t_off = 0; t_off < T_eff_; ++t_off) {
                            const std::size_t idx =
                                (((static_cast<std::size_t>(i) * N_ + jp) * L_ + lp) * T_eff_) + t_off;
                            C1[idx] += b1 * X(ip, jp, lp, t_off);
                        }
                    }
                }
            }
        }

        // F3[(i, j, t_off), l'] = sum_{j'} B2(j, j') * C1[i, j', l', t_off]
        const std::size_t n_obs = static_cast<std::size_t>(N_) * N_ * T_eff_;
        std::vector<double> F3(n_obs * L_, 0.0);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int t_off = 0; t_off < T_eff_; ++t_off) {
                    const std::size_t row = (static_cast<std::size_t>(i) * N_ + j) * T_eff_ + t_off;
                    for (int lp = 0; lp < L_; ++lp) {
                        double val = 0.0;
                        for (int jp = 0; jp < N_; ++jp) {
                            const std::size_t c_idx =
                                (((static_cast<std::size_t>(i) * N_ + jp) * L_ + lp) * T_eff_) + t_off;
                            val += B2(j, jp) * C1[c_idx];
                        }
                        F3[row * L_ + lp] = val;
                    }
                }
            }
        }

        std::vector<double> P(static_cast<std::size_t>(L_) * L_, 0.0);
        std::vector<double> rhs(L_, 0.0);

        for (int l = 0; l < L_; ++l) {
            std::fill(P.begin(), P.end(), 0.0);
            std::fill(rhs.begin(), rhs.end(), 0.0);
            for (int d = 0; d < L_; ++d) {
                P[static_cast<std::size_t>(d) * L_ + d] = inv_var_B3_;
            }
            rhs[l] = inv_var_B3_ * rho_B3_;

            for (int i = 0; i < N_; ++i) {
                for (int j = 0; j < N_; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        const int t = t_start_ + t_off;
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double old_m = M(i, j, l, t_off);
                        const double r_res = z - w * (state.H(i, j, l, t) - old_m);

                        const std::size_t f_row =
                            ((static_cast<std::size_t>(i) * N_ + j) * T_eff_ + t_off) * L_;
                        for (int p = 0; p < L_; ++p) {
                            const double fp = F3[f_row + p];
                            rhs[p] += r_res * fp;
                            const double w_fp = w * fp;
                            for (int q = p; q < L_; ++q) {
                                P[static_cast<std::size_t>(p) * L_ + q] += w_fp * F3[f_row + q];
                            }
                        }
                    }
                }
            }

            for (int p = 0; p < L_; ++p) {
                for (int q = 0; q < p; ++q) {
                    P[static_cast<std::size_t>(p) * L_ + q] =
                        P[static_cast<std::size_t>(q) * L_ + p];
                }
            }

            const std::vector<double> new_row = detail::sample_mvnormal_canonical(L_, P, rhs, rng);
            for (int lp = 0; lp < L_; ++lp) {
                B3_[static_cast<std::size_t>(l) * L_ + lp] = new_row[lp];
            }

            for (int i = 0; i < N_; ++i) {
                for (int j = 0; j < N_; ++j) {
                    if (i == j) {
                        continue;
                    }
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        const std::size_t f_row =
                            ((static_cast<std::size_t>(i) * N_ + j) * T_eff_ + t_off) * L_;
                        double new_m = 0.0;
                        for (int lp = 0; lp < L_; ++lp) {
                            new_m += new_row[lp] * F3[f_row + lp];
                        }
                        const std::size_t m_idx =
                            (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off;
                        state.H(i, j, l, t_start_ + t_off) += (new_m - cached_M_[m_idx]);
                        cached_M_[m_idx] = new_m;
                    }
                }
            }
        }
    }

    int N_;
    int L_;
    int T_;
    int t_start_;
    int T_eff_;
    std::vector<double> X_;
    double rho_B1_;
    double sigma_B1_;
    double rho_B2_;
    double sigma_B2_;
    double rho_B3_;
    double sigma_B3_;
    double inv_var_B1_;
    double inv_var_B2_;
    double inv_var_B3_;
    std::vector<double> B1_;
    std::vector<double> B2_;
    std::vector<double> B3_;
    std::vector<double> cached_M_;
};

/**
 * @brief Community-reduced Multilinear Tensor Regression operator (Chapter 5, Section 5.2,
 * Models 2 and 3):
 *   m_{i,j,l,t}^{Block-MLTR} = sum_{g', k', l'} Btilde^{(1)}_{t, xi_{i,t}, g'} *
 *     Btilde^{(2)}_{t, xi_{j,t}, k'} * B^{(3)}_{l, l'} *
 *     sum_{i' in B_{g', t-1}} sum_{j' in B_{k', t-1}} x_{i', j', l', t}
 */
class BlockMLTREffect {
public:
    BlockMLTREffect(int n_nodes,
                    int n_layers,
                    int n_time,
                    std::vector<double> X_covariates,
                    int t_start = 1,
                    double sigma_B1 = 0.5,
                    double sigma_B2 = 0.5,
                    double rho_B3 = 1.0,
                    double sigma_B3 = 0.5)
        : N_(n_nodes),
          L_(n_layers),
          T_(n_time),
          t_start_(t_start),
          T_eff_(n_time - t_start),
          X_(std::move(X_covariates)),
          sigma_B1_(sigma_B1),
          sigma_B2_(sigma_B2),
          rho_B3_(rho_B3),
          sigma_B3_(sigma_B3),
          inv_var_B1_(1.0 / (sigma_B1 * sigma_B1)),
          inv_var_B2_(1.0 / (sigma_B2 * sigma_B2)),
          inv_var_B3_(1.0 / (sigma_B3 * sigma_B3)),
          B1_slices_(T_eff_),
          B2_slices_(T_eff_),
          K_curr_(T_eff_, 1),
          K_prev_(T_eff_, 1),
          B3_(static_cast<std::size_t>(n_layers) * n_layers, 0.0),
          cached_M_(static_cast<std::size_t>(n_nodes) * n_nodes * n_layers * (n_time - t_start), 0.0) {
        if (N_ < 2 || L_ < 1 || T_ < 2 || t_start_ < 1 || t_start_ >= T_) {
            throw std::invalid_argument("BlockMLTREffect requires T >= 2 and 1 <= t_start < T");
        }
        const std::size_t expected_X = static_cast<std::size_t>(N_) * N_ * L_ * T_eff_;
        if (X_.size() != expected_X) {
            throw std::invalid_argument("Covariate tensor X size mismatch in BlockMLTREffect");
        }
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            B1_slices_[t_off] = {0.2};
            B2_slices_[t_off] = {0.2};
        }
        for (int l = 0; l < L_; ++l) {
            B3_[static_cast<std::size_t>(l) * L_ + l] = 0.5;
        }
    }

    int N() const noexcept { return N_; }
    int L() const noexcept { return L_; }
    int T() const noexcept { return T_; }
    int t_start() const noexcept { return t_start_; }
    int T_eff() const noexcept { return T_eff_; }
    double sigma_B1() const noexcept { return sigma_B1_; }
    double sigma_B2() const noexcept { return sigma_B2_; }

    const std::vector<std::vector<double>>& B1_slices() const noexcept { return B1_slices_; }
    const std::vector<std::vector<double>>& B2_slices() const noexcept { return B2_slices_; }
    const std::vector<int>& K_curr_dims() const noexcept { return K_curr_; }
    const std::vector<int>& K_prev_dims() const noexcept { return K_prev_; }
    const std::vector<double>& B3() const noexcept { return B3_; }

    double B3(int l, int l_prime) const noexcept {
        return B3_[static_cast<std::size_t>(l) * L_ + l_prime];
    }

    double X(int i, int j, int l, int t_off) const noexcept {
        return X_[(((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off];
    }

    double M(int i, int j, int l, int t_off) const noexcept {
        return cached_M_[(((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off];
    }

    /**
     * @brief Recomputes cached_M_ from current B1_slices_, B2_slices_, B3_, and partitions Pi_{0:T-1}.
     * Resizes any slice whose (K_t, K_{t-1}) changed using prior mean initialization.
     */
    void sync_dimensions_and_recompute(const std::vector<partitions::GnedinPartition>& parts) {
        if (static_cast<int>(parts.size()) != T_) {
            throw std::invalid_argument("BlockMLTREffect expects T time-indexed partitions");
        }
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;
            const int Kt = parts[t].K();
            const int Kprev = parts[t - 1].K();
            if (K_curr_[t_off] != Kt || K_prev_[t_off] != Kprev) {
                K_curr_[t_off] = Kt;
                K_prev_[t_off] = Kprev;
                B1_slices_[t_off].assign(static_cast<std::size_t>(Kt) * Kprev, 0.0);
                B2_slices_[t_off].assign(static_cast<std::size_t>(Kt) * Kprev, 0.0);
                const int diag_len = std::min(Kt, Kprev);
                const double init_val = 1.0 / std::sqrt(static_cast<double>(std::max(1, diag_len)));
                for (int d = 0; d < diag_len; ++d) {
                    B1_slices_[t_off][static_cast<std::size_t>(d) * Kprev + d] = init_val;
                    B2_slices_[t_off][static_cast<std::size_t>(d) * Kprev + d] = init_val;
                }
            }
            recompute_slice_M(t_off, parts[t], parts[t - 1]);
        }
    }

    void add_to_predictor(const std::vector<partitions::GnedinPartition>& parts,
                          inference::AugmentationState& state) {
        sync_dimensions_and_recompute(parts);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        state.H(i, j, l, t_start_ + t_off) += M(i, j, l, t_off);
                    }
                }
            }
        }
    }

    /**
     * @brief Exact row-wise Gaussian Gibbs updates for Btilde^{(1)}_t, Btilde^{(2)}_t (t >= t_start)
     * and B^{(3)}, syncing dimensions with Pi_{0:T-1} and updating state.H incrementally.
     */
    template <typename RNG>
    void update(const data::NetworkTensor& Y,
                const std::vector<partitions::GnedinPartition>& parts,
                inference::AugmentationState& state,
                RNG& rng) {
        if (static_cast<int>(parts.size()) != T_) {
            throw std::invalid_argument("BlockMLTREffect expects T time-indexed partitions");
        }

        // First synchronize slice dimensions and state.H if partitions changed K_t or K_{t-1}
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;
            const int Kt = parts[t].K();
            const int Kprev = parts[t - 1].K();
            if (K_curr_[t_off] != Kt || K_prev_[t_off] != Kprev) {
                K_curr_[t_off] = Kt;
                K_prev_[t_off] = Kprev;
                B1_slices_[t_off].assign(static_cast<std::size_t>(Kt) * Kprev, 0.0);
                B2_slices_[t_off].assign(static_cast<std::size_t>(Kt) * Kprev, 0.0);
            }
            // Refresh cached_M_ for current assignments (handles both K changes and node moves)
            update_slice_and_H(t_off, parts[t], parts[t - 1], state);
        }

        // Update Btilde^{(1)}_t and Btilde^{(2)}_t for each active time slice t
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;
            const auto& pi_t = parts[t];
            const auto& pi_prev = parts[t - 1];
            const int Kt = pi_t.K();
            const int Kprev = pi_prev.K();
            const std::vector<double> X_bar = aggregate_covariates_slice(t_off, pi_prev);

            // Contract mode 3: C3[gp, kp, l] = sum_{lp} B3(l, lp) * X_bar[gp, kp, lp]
            std::vector<double> C3(static_cast<std::size_t>(Kprev) * Kprev * L_, 0.0);
            for (int gp = 0; gp < Kprev; ++gp) {
                for (int kp = 0; kp < Kprev; ++kp) {
                    for (int l = 0; l < L_; ++l) {
                        double s = 0.0;
                        for (int lp = 0; lp < L_; ++lp) {
                            s += B3(l, lp) *
                                 X_bar[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + lp];
                        }
                        C3[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + l] = s;
                    }
                }
            }

            // 1. Update Btilde^{(1)}_t (Kt x Kprev)
            // F1[(k, l), gp] = sum_{kp} Btilde2(k, kp) * C3[gp, kp, l]
            std::vector<double> F1(static_cast<std::size_t>(Kt) * L_ * Kprev, 0.0);
            for (int k = 0; k < Kt; ++k) {
                for (int l = 0; l < L_; ++l) {
                    const std::size_t row = static_cast<std::size_t>(k) * L_ + l;
                    for (int gp = 0; gp < Kprev; ++gp) {
                        double val = 0.0;
                        for (int kp = 0; kp < Kprev; ++kp) {
                            val += B2_slices_[t_off][static_cast<std::size_t>(k) * Kprev + kp] *
                                   C3[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + l];
                        }
                        F1[row * Kprev + gp] = val;
                    }
                }
            }

            std::vector<double> P(static_cast<std::size_t>(Kprev) * Kprev, 0.0);
            std::vector<double> rhs(Kprev, 0.0);
            for (int g = 0; g < Kt; ++g) {
                std::fill(P.begin(), P.end(), 0.0);
                std::fill(rhs.begin(), rhs.end(), 0.0);
                for (int d = 0; d < Kprev; ++d) {
                    P[static_cast<std::size_t>(d) * Kprev + d] = inv_var_B1_;
                }
                if (g < Kprev) {
                    rhs[g] = inv_var_B1_ * (1.0 / std::sqrt(static_cast<double>(std::min(Kt, Kprev))));
                }

                for (int i : pi_t.cluster_members(g)) {
                    for (int j = 0; j < N_; ++j) {
                        if (i == j) {
                            continue;
                        }
                        const int k = pi_t.assignment(j);
                        for (int l = 0; l < L_; ++l) {
                            const double w = state.omega(i, j, l, t);
                            const double z = state.z(i, j, l, t, Y);
                            const double old_m = M(i, j, l, t_off);
                            const double r_res = z - w * (state.H(i, j, l, t) - old_m);
                            const std::size_t f_row = (static_cast<std::size_t>(k) * L_ + l) * Kprev;
                            for (int p = 0; p < Kprev; ++p) {
                                const double fp = F1[f_row + p];
                                rhs[p] += r_res * fp;
                                const double w_fp = w * fp;
                                for (int q = p; q < Kprev; ++q) {
                                    P[static_cast<std::size_t>(p) * Kprev + q] += w_fp * F1[f_row + q];
                                }
                            }
                        }
                    }
                }
                for (int p = 0; p < Kprev; ++p) {
                    for (int q = 0; q < p; ++q) {
                        P[static_cast<std::size_t>(p) * Kprev + q] =
                            P[static_cast<std::size_t>(q) * Kprev + p];
                    }
                }
                const std::vector<double> new_row =
                    detail::sample_mvnormal_canonical(Kprev, P, rhs, rng);
                for (int gp = 0; gp < Kprev; ++gp) {
                    B1_slices_[t_off][static_cast<std::size_t>(g) * Kprev + gp] = new_row[gp];
                }
            }
            update_slice_and_H(t_off, pi_t, pi_prev, state);

            // 2. Update Btilde^{(2)}_t (Kt x Kprev)
            // F2[(g, l), kp] = sum_{gp} Btilde1(g, gp) * C3[gp, kp, l]
            std::vector<double> F2(static_cast<std::size_t>(Kt) * L_ * Kprev, 0.0);
            for (int g = 0; g < Kt; ++g) {
                for (int l = 0; l < L_; ++l) {
                    const std::size_t row = static_cast<std::size_t>(g) * L_ + l;
                    for (int kp = 0; kp < Kprev; ++kp) {
                        double val = 0.0;
                        for (int gp = 0; gp < Kprev; ++gp) {
                            val += B1_slices_[t_off][static_cast<std::size_t>(g) * Kprev + gp] *
                                   C3[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + l];
                        }
                        F2[row * Kprev + kp] = val;
                    }
                }
            }

            for (int k = 0; k < Kt; ++k) {
                std::fill(P.begin(), P.end(), 0.0);
                std::fill(rhs.begin(), rhs.end(), 0.0);
                for (int d = 0; d < Kprev; ++d) {
                    P[static_cast<std::size_t>(d) * Kprev + d] = inv_var_B2_;
                }
                if (k < Kprev) {
                    rhs[k] = inv_var_B2_ * (1.0 / std::sqrt(static_cast<double>(std::min(Kt, Kprev))));
                }

                for (int j : pi_t.cluster_members(k)) {
                    for (int i = 0; i < N_; ++i) {
                        if (i == j) {
                            continue;
                        }
                        const int g = pi_t.assignment(i);
                        for (int l = 0; l < L_; ++l) {
                            const double w = state.omega(i, j, l, t);
                            const double z = state.z(i, j, l, t, Y);
                            const double old_m = M(i, j, l, t_off);
                            const double r_res = z - w * (state.H(i, j, l, t) - old_m);
                            const std::size_t f_row = (static_cast<std::size_t>(g) * L_ + l) * Kprev;
                            for (int p = 0; p < Kprev; ++p) {
                                const double fp = F2[f_row + p];
                                rhs[p] += r_res * fp;
                                const double w_fp = w * fp;
                                for (int q = p; q < Kprev; ++q) {
                                    P[static_cast<std::size_t>(p) * Kprev + q] += w_fp * F2[f_row + q];
                                }
                            }
                        }
                    }
                }
                for (int p = 0; p < Kprev; ++p) {
                    for (int q = 0; q < p; ++q) {
                        P[static_cast<std::size_t>(p) * Kprev + q] =
                            P[static_cast<std::size_t>(q) * Kprev + p];
                    }
                }
                const std::vector<double> new_row =
                    detail::sample_mvnormal_canonical(Kprev, P, rhs, rng);
                for (int kp = 0; kp < Kprev; ++kp) {
                    B2_slices_[t_off][static_cast<std::size_t>(k) * Kprev + kp] = new_row[kp];
                }
            }
            update_slice_and_H(t_off, pi_t, pi_prev, state);
        }

        // 3. Update shared layer matrix B^{(3)} (L x L) across all t >= t_start
        std::vector<std::vector<double>> F3_slices(T_eff_);
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;
            const auto& pi_t = parts[t];
            const auto& pi_prev = parts[t - 1];
            const int Kt = pi_t.K();
            const int Kprev = pi_prev.K();
            const std::vector<double> X_bar = aggregate_covariates_slice(t_off, pi_prev);

            F3_slices[t_off].assign(static_cast<std::size_t>(Kt) * Kt * L_, 0.0);
            for (int g = 0; g < Kt; ++g) {
                for (int k = 0; k < Kt; ++k) {
                    for (int lp = 0; lp < L_; ++lp) {
                        double val = 0.0;
                        for (int gp = 0; gp < Kprev; ++gp) {
                            const double b1 =
                                B1_slices_[t_off][static_cast<std::size_t>(g) * Kprev + gp];
                            for (int kp = 0; kp < Kprev; ++kp) {
                                const double b2 =
                                    B2_slices_[t_off][static_cast<std::size_t>(k) * Kprev + kp];
                                val += b1 * b2 *
                                       X_bar[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + lp];
                            }
                        }
                        F3_slices[t_off][(static_cast<std::size_t>(g) * Kt + k) * L_ + lp] = val;
                    }
                }
            }
        }

        std::vector<double> P3(static_cast<std::size_t>(L_) * L_, 0.0);
        std::vector<double> rhs3(L_, 0.0);
        for (int l = 0; l < L_; ++l) {
            std::fill(P3.begin(), P3.end(), 0.0);
            std::fill(rhs3.begin(), rhs3.end(), 0.0);
            for (int d = 0; d < L_; ++d) {
                P3[static_cast<std::size_t>(d) * L_ + d] = inv_var_B3_;
            }
            rhs3[l] = inv_var_B3_ * rho_B3_;

            for (int t_off = 0; t_off < T_eff_; ++t_off) {
                const int t = t_start_ + t_off;
                const auto& pi_t = parts[t];
                const int Kt = pi_t.K();
                for (int i = 0; i < N_; ++i) {
                    const int g = pi_t.assignment(i);
                    for (int j = 0; j < N_; ++j) {
                        if (i == j) {
                            continue;
                        }
                        const int k = pi_t.assignment(j);
                        const double w = state.omega(i, j, l, t);
                        const double z = state.z(i, j, l, t, Y);
                        const double old_m = M(i, j, l, t_off);
                        const double r_res = z - w * (state.H(i, j, l, t) - old_m);
                        const std::size_t f_row = (static_cast<std::size_t>(g) * Kt + k) * L_;
                        for (int p = 0; p < L_; ++p) {
                            const double fp = F3_slices[t_off][f_row + p];
                            rhs3[p] += r_res * fp;
                            const double w_fp = w * fp;
                            for (int q = p; q < L_; ++q) {
                                P3[static_cast<std::size_t>(p) * L_ + q] +=
                                    w_fp * F3_slices[t_off][f_row + q];
                            }
                        }
                    }
                }
            }
            for (int p = 0; p < L_; ++p) {
                for (int q = 0; q < p; ++q) {
                    P3[static_cast<std::size_t>(p) * L_ + q] =
                        P3[static_cast<std::size_t>(q) * L_ + p];
                }
            }
            const std::vector<double> new_row =
                detail::sample_mvnormal_canonical(L_, P3, rhs3, rng);
            for (int lp = 0; lp < L_; ++lp) {
                B3_[static_cast<std::size_t>(l) * L_ + lp] = new_row[lp];
            }
        }

        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;
            update_slice_and_H(t_off, parts[t], parts[t - 1], state);
        }
    }

    /**
     * @brief Computes candidate block-level predictor tensor Mtilde_{g, k, l} (Kt x Kt x L)
     * at slice t_off for arbitrary Btilde1 (Kt x Kprev) and Btilde2 (Kt x Kprev).
     */
    std::vector<double> compute_block_predictor_tensor(
        int t_off,
        int Kt,
        const std::vector<double>& Btilde1,
        const std::vector<double>& Btilde2,
        const partitions::GnedinPartition& pi_prev) const {
        const int Kprev = pi_prev.K();
        const std::vector<double> X_bar = aggregate_covariates_slice(t_off, pi_prev);

        std::vector<double> C3(static_cast<std::size_t>(Kprev) * Kprev * L_, 0.0);
        for (int gp = 0; gp < Kprev; ++gp) {
            for (int kp = 0; kp < Kprev; ++kp) {
                for (int l = 0; l < L_; ++l) {
                    double s = 0.0;
                    for (int lp = 0; lp < L_; ++lp) {
                        s += B3(l, lp) *
                             X_bar[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + lp];
                    }
                    C3[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + l] = s;
                }
            }
        }

        std::vector<double> C23(static_cast<std::size_t>(Kprev) * Kt * L_, 0.0);
        for (int gp = 0; gp < Kprev; ++gp) {
            for (int k = 0; k < Kt; ++k) {
                for (int kp = 0; kp < Kprev; ++kp) {
                    const double b2 = Btilde2[static_cast<std::size_t>(k) * Kprev + kp];
                    for (int l = 0; l < L_; ++l) {
                        C23[(static_cast<std::size_t>(gp) * Kt + k) * L_ + l] +=
                            b2 * C3[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + l];
                    }
                }
            }
        }

        std::vector<double> M_block(static_cast<std::size_t>(Kt) * Kt * L_, 0.0);
        for (int g = 0; g < Kt; ++g) {
            for (int gp = 0; gp < Kprev; ++gp) {
                const double b1 = Btilde1[static_cast<std::size_t>(g) * Kprev + gp];
                for (int k = 0; k < Kt; ++k) {
                    for (int l = 0; l < L_; ++l) {
                        M_block[(static_cast<std::size_t>(g) * Kt + k) * L_ + l] +=
                            b1 * C23[(static_cast<std::size_t>(gp) * Kt + k) * L_ + l];
                    }
                }
            }
        }
        return M_block;
    }

private:
    std::vector<double> aggregate_covariates_slice(
        int t_off, const partitions::GnedinPartition& pi_prev) const {
        const int Kprev = pi_prev.K();
        std::vector<double> X_bar(static_cast<std::size_t>(Kprev) * Kprev * L_, 0.0);
        for (int ip = 0; ip < N_; ++ip) {
            const int gp = pi_prev.assignment(ip);
            for (int jp = 0; jp < N_; ++jp) {
                if (ip == jp) {
                    continue;
                }
                const int kp = pi_prev.assignment(jp);
                for (int lp = 0; lp < L_; ++lp) {
                    X_bar[(static_cast<std::size_t>(gp) * Kprev + kp) * L_ + lp] +=
                        X(ip, jp, lp, t_off);
                }
            }
        }
        return X_bar;
    }

    void recompute_slice_M(int t_off,
                           const partitions::GnedinPartition& pi_t,
                           const partitions::GnedinPartition& pi_prev) {
        const int Kt = pi_t.K();
        const std::vector<double> M_block = compute_block_predictor_tensor(
            t_off, Kt, B1_slices_[t_off], B2_slices_[t_off], pi_prev);

        for (int i = 0; i < N_; ++i) {
            const int g = pi_t.assignment(i);
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                const int k = pi_t.assignment(j);
                for (int l = 0; l < L_; ++l) {
                    const std::size_t m_idx =
                        (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off;
                    cached_M_[m_idx] = M_block[(static_cast<std::size_t>(g) * Kt + k) * L_ + l];
                }
            }
        }
    }

    void update_slice_and_H(int t_off,
                            const partitions::GnedinPartition& pi_t,
                            const partitions::GnedinPartition& pi_prev,
                            inference::AugmentationState& state) {
        const int Kt = pi_t.K();
        const std::vector<double> M_block = compute_block_predictor_tensor(
            t_off, Kt, B1_slices_[t_off], B2_slices_[t_off], pi_prev);
        const int t = t_start_ + t_off;

        for (int i = 0; i < N_; ++i) {
            const int g = pi_t.assignment(i);
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                const int k = pi_t.assignment(j);
                for (int l = 0; l < L_; ++l) {
                    const std::size_t m_idx =
                        (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off;
                    const double new_m = M_block[(static_cast<std::size_t>(g) * Kt + k) * L_ + l];
                    state.H(i, j, l, t) += (new_m - cached_M_[m_idx]);
                    cached_M_[m_idx] = new_m;
                }
            }
        }
    }

    int N_;
    int L_;
    int T_;
    int t_start_;
    int T_eff_;
    std::vector<double> X_;
    double sigma_B1_;
    double sigma_B2_;
    double rho_B3_;
    double sigma_B3_;
    double inv_var_B1_;
    double inv_var_B2_;
    double inv_var_B3_;
    std::vector<std::vector<double>> B1_slices_;
    std::vector<std::vector<double>> B2_slices_;
    std::vector<int> K_curr_;
    std::vector<int> K_prev_;
    std::vector<double> B3_;
    std::vector<double> cached_M_;
};

}  // namespace cdbn::predictors