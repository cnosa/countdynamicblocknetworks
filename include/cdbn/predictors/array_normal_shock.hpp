#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/predictors/mltr_effect.hpp"

namespace cdbn::predictors {

namespace detail {

/**
 * @brief Inverts a D x D lower-triangular Cholesky factor L into L^{-1} (row-major).
 */
inline std::vector<double> invert_lower_triangular(int D, const std::vector<double>& L) {
    std::vector<double> Linv(static_cast<std::size_t>(D) * D, 0.0);
    for (int i = 0; i < D; ++i) {
        const double l_ii = L[static_cast<std::size_t>(i) * D + i];
        Linv[static_cast<std::size_t>(i) * D + i] = 1.0 / l_ii;
        for (int j = 0; j < i; ++j) {
            double sum = 0.0;
            for (int k = j; k < i; ++k) {
                sum += L[static_cast<std::size_t>(i) * D + k] *
                       Linv[static_cast<std::size_t>(k) * D + j];
            }
            Linv[static_cast<std::size_t>(i) * D + j] = -sum / l_ii;
        }
    }
    return Linv;
}

/**
 * @brief Computes S^{-1} and L_inv (where S = L L^T) for a D x D SPD matrix S.
 */
inline void spd_precision_and_cholesky_inv(int D,
                                           const std::vector<double>& S,
                                           std::vector<double>& S_inv,
                                           std::vector<double>& L_inv) {
    std::vector<double> L = S;
    spd_cholesky(D, L);
    L_inv = invert_lower_triangular(D, L);
    S_inv.assign(static_cast<std::size_t>(D) * D, 0.0);
    // S^{-1} = L^{-T} * L^{-1}
    for (int i = 0; i < D; ++i) {
        for (int j = i; j < D; ++j) {
            double sum = 0.0;
            for (int k = j; k < D; ++k) {
                sum += L_inv[static_cast<std::size_t>(k) * D + i] *
                       L_inv[static_cast<std::size_t>(k) * D + j];
            }
            S_inv[static_cast<std::size_t>(i) * D + j] = sum;
            S_inv[static_cast<std::size_t>(j) * D + i] = sum;
        }
    }
}

/**
 * @brief Draws Sigma ~ InvWishart(nu, Scale) in D x D using the Bartlett decomposition
 * of Wishart(nu, Scale^{-1}) followed by Cholesky inversion.
 */
template <typename RNG>
inline std::vector<double> sample_inv_wishart(int D,
                                              double nu,
                                              const std::vector<double>& Scale,
                                              RNG& rng) {
    if (nu <= static_cast<double>(D - 1)) {
        throw std::invalid_argument("Inverse-Wishart requires nu > D - 1");
    }
    std::vector<double> Scale_inv;
    std::vector<double> L_scale_inv;
    spd_precision_and_cholesky_inv(D, Scale, Scale_inv, L_scale_inv);

    // Cholesky factor C of Scale^{-1} = C C^T
    std::vector<double> C = Scale_inv;
    spd_cholesky(D, C);

    // Bartlett lower-triangular matrix A for Wishart(nu, I_D)
    std::normal_distribution<double> std_norm(0.0, 1.0);
    std::vector<double> A(static_cast<std::size_t>(D) * D, 0.0);
    for (int i = 0; i < D; ++i) {
        const double df = nu - static_cast<double>(i);
        std::gamma_distribution<double> gamma_dist(0.5 * df, 2.0);
        A[static_cast<std::size_t>(i) * D + i] = std::sqrt(std::max(1e-15, gamma_dist(rng)));
        for (int j = 0; j < i; ++j) {
            A[static_cast<std::size_t>(i) * D + j] = std_norm(rng);
        }
    }

    // Cholesky factor of W ~ Wishart(nu, Scale^{-1}) is L_W = C * A
    std::vector<double> L_W(static_cast<std::size_t>(D) * D, 0.0);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.0;
            for (int k = j; k <= i; ++k) {
                sum += C[static_cast<std::size_t>(i) * D + k] *
                       A[static_cast<std::size_t>(k) * D + j];
            }
            L_W[static_cast<std::size_t>(i) * D + j] = sum;
        }
    }

    // Sigma = W^{-1} = L_W^{-T} * L_W^{-1}
    const std::vector<double> L_W_inv = invert_lower_triangular(D, L_W);
    std::vector<double> Sigma(static_cast<std::size_t>(D) * D, 0.0);
    for (int i = 0; i < D; ++i) {
        for (int j = i; j < D; ++j) {
            double sum = 0.0;
            for (int k = j; k < D; ++k) {
                sum += L_W_inv[static_cast<std::size_t>(k) * D + i] *
                       L_W_inv[static_cast<std::size_t>(k) * D + j];
            }
            Sigma[static_cast<std::size_t>(i) * D + j] = sum;
            Sigma[static_cast<std::size_t>(j) * D + i] = sum;
        }
    }
    return Sigma;
}

/**
 * @brief Mode-product contraction V x_1 M1 x_2 M2 x_3 M3 for a 3D tensor V in R^{N x N x L}.
 */
inline std::vector<double> tucker_product_3d(int N,
                                             int L,
                                             const std::vector<double>& V,
                                             const std::vector<double>& M1,
                                             const std::vector<double>& M2,
                                             const std::vector<double>& M3) {
    // T1[i, j', l'] = sum_{i'} M1(i, i') * V(i', j', l')
    std::vector<double> T1(static_cast<std::size_t>(N) * N * L, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int ip = 0; ip < N; ++ip) {
            const double m1 = M1[static_cast<std::size_t>(i) * N + ip];
            for (int jp = 0; jp < N; ++jp) {
                for (int lp = 0; lp < L; ++lp) {
                    T1[(static_cast<std::size_t>(i) * N + jp) * L + lp] +=
                        m1 * V[(static_cast<std::size_t>(ip) * N + jp) * L + lp];
                }
            }
        }
    }

    // T2[i, j, l'] = sum_{j'} M2(j, j') * T1[i, j', l']
    std::vector<double> T2(static_cast<std::size_t>(N) * N * L, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int jp = 0; jp < N; ++jp) {
                const double m2 = M2[static_cast<std::size_t>(j) * N + jp];
                for (int lp = 0; lp < L; ++lp) {
                    T2[(static_cast<std::size_t>(i) * N + j) * L + lp] +=
                        m2 * T1[(static_cast<std::size_t>(i) * N + jp) * L + lp];
                }
            }
        }
    }

    // Out[i, j, l] = sum_{l'} M3(l, l') * T2[i, j, l']
    std::vector<double> Out(static_cast<std::size_t>(N) * N * L, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int l = 0; l < L; ++l) {
                double sum = 0.0;
                for (int lp = 0; lp < L; ++lp) {
                    sum += M3[static_cast<std::size_t>(l) * L + lp] *
                           T2[(static_cast<std::size_t>(i) * N + j) * L + lp];
                }
                Out[(static_cast<std::size_t>(i) * N + j) * L + l] = sum;
            }
        }
    }
    return Out;
}

}  // namespace detail

/**
 * @brief Separable Array-Normal random shock U_t ~ ArrayNormal(0, Sigma_1, Sigma_2, Sigma_3)
 * (Chapter 5, Eq. 5.2 & Section 5.4), sampled via Perturb-and-MAP Preconditioned Conjugate
 * Gradient (PCG) with conjugate Inverse-Wishart updates for (Sigma_1, Sigma_2, Sigma_3)
 * subject to trace normalization tr(Sigma_1) = tr(Sigma_2) = N.
 */
class ArrayNormalShock {
public:
    ArrayNormalShock(int n_nodes,
                     int n_layers,
                     int n_time,
                     int t_start = 1,
                     double nu1 = -1.0,
                     double nu2 = -1.0,
                     double nu3 = -1.0,
                     double scale_init = 0.1,
                     double pcg_tol = 1e-6,
                     int pcg_max_iter = 200)
        : N_(n_nodes),
          L_(n_layers),
          T_(n_time),
          t_start_(t_start),
          T_eff_(n_time - t_start),
          nu1_(nu1 > static_cast<double>(n_nodes - 1) ? nu1 : static_cast<double>(n_nodes + 2)),
          nu2_(nu2 > static_cast<double>(n_nodes - 1) ? nu2 : static_cast<double>(n_nodes + 2)),
          nu3_(nu3 > static_cast<double>(n_layers - 1) ? nu3 : static_cast<double>(n_layers + 2)),
          pcg_tol_(pcg_tol),
          pcg_max_iter_(pcg_max_iter),
          S1_(static_cast<std::size_t>(n_nodes) * n_nodes, 0.0),
          S2_(static_cast<std::size_t>(n_nodes) * n_nodes, 0.0),
          S3_(static_cast<std::size_t>(n_layers) * n_layers, 0.0),
          Sigma1_(static_cast<std::size_t>(n_nodes) * n_nodes, 0.0),
          Sigma2_(static_cast<std::size_t>(n_nodes) * n_nodes, 0.0),
          Sigma3_(static_cast<std::size_t>(n_layers) * n_layers, 0.0),
          U_(static_cast<std::size_t>(n_nodes) * n_nodes * n_layers * (n_time - t_start), 0.0) {
        if (N_ < 2 || L_ < 1 || T_ < 1 || t_start_ < 0 || t_start_ >= T_) {
            throw std::invalid_argument("Invalid dimensions in ArrayNormalShock");
        }
        if (scale_init <= 0.0 || !std::isfinite(scale_init)) {
            throw std::invalid_argument("ArrayNormalShock requires positive scale_init");
        }

        // Prior scale matrices S1 = I_N, S2 = I_N, S3 = scale_init * I_L
        for (int i = 0; i < N_; ++i) {
            S1_[static_cast<std::size_t>(i) * N_ + i] = 1.0;
            S2_[static_cast<std::size_t>(i) * N_ + i] = 1.0;
            Sigma1_[static_cast<std::size_t>(i) * N_ + i] = 1.0;
            Sigma2_[static_cast<std::size_t>(i) * N_ + i] = 1.0;
        }
        for (int l = 0; l < L_; ++l) {
            S3_[static_cast<std::size_t>(l) * L_ + l] = scale_init;
            Sigma3_[static_cast<std::size_t>(l) * L_ + l] = scale_init;
        }
        refresh_precisions();
    }

    int N() const noexcept { return N_; }
    int L() const noexcept { return L_; }
    int T() const noexcept { return T_; }
    int t_start() const noexcept { return t_start_; }
    int T_eff() const noexcept { return T_eff_; }

    const std::vector<double>& Sigma1() const noexcept { return Sigma1_; }
    const std::vector<double>& Sigma2() const noexcept { return Sigma2_; }
    const std::vector<double>& Sigma3() const noexcept { return Sigma3_; }
    const std::vector<double>& raw_U() const noexcept { return U_; }

    double U(int i, int j, int l, int t_off) const noexcept {
        return U_[(((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off];
    }

    double& U(int i, int j, int l, int t_off) noexcept {
        return U_[(((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff_) + t_off];
    }

    void add_to_predictor(inference::AugmentationState& state) const {
        validate_state(state);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_off = 0; t_off < T_eff_; ++t_off) {
                        state.H(i, j, l, t_start_ + t_off) += U(i, j, l, t_off);
                    }
                }
            }
        }
    }

    /**
     * @brief Exact Gibbs step for (U_{t_start:T-1}, Sigma_1, Sigma_2, Sigma_3) (Section 5.4):
     * 1) Samples each slice U_t via Perturb-and-MAP PCG and updates state.H incrementally.
     * 2) Samples Sigma_1, Sigma_2, Sigma_3 from their Inverse-Wishart full conditionals
     *    with trace normalization tr(Sigma_1) = tr(Sigma_2) = N.
     */
    template <typename RNG>
    void update(const data::NetworkTensor& Y, inference::AugmentationState& state, RNG& rng) {
        validate_state(state);
        sample_U_slices_pcg(Y, state, rng);
        sample_covariances_inv_wishart(rng);
    }

private:
    void validate_state(const inference::AugmentationState& state) const {
        if (state.N() != N_ || state.L() != L_ || state.T() != T_ || state.t_start() != t_start_) {
            throw std::invalid_argument("ArrayNormalShock dimensions do not match AugmentationState");
        }
    }

    void refresh_precisions() {
        detail::spd_precision_and_cholesky_inv(N_, Sigma1_, Sigma1_inv_, L1_inv_);
        detail::spd_precision_and_cholesky_inv(N_, Sigma2_, Sigma2_inv_, L2_inv_);
        detail::spd_precision_and_cholesky_inv(L_, Sigma3_, Sigma3_inv_, L3_inv_);
    }

    template <typename RNG>
    void sample_U_slices_pcg(const data::NetworkTensor& Y,
                             inference::AugmentationState& state,
                             RNG& rng) {
        const std::size_t slice_size = static_cast<std::size_t>(N_) * N_ * L_;
        std::normal_distribution<double> std_norm(0.0, 1.0);

        // Transpose L_m^{-1} so Tucker product applies L_m^{-T}
        auto transpose_sq = [](int D, const std::vector<double>& M) {
            std::vector<double> MT(static_cast<std::size_t>(D) * D, 0.0);
            for (int r = 0; r < D; ++r) {
                for (int c = 0; c < D; ++c) {
                    MT[static_cast<std::size_t>(c) * D + r] = M[static_cast<std::size_t>(r) * D + c];
                }
            }
            return MT;
        };
        const std::vector<double> L1_inv_T = transpose_sq(N_, L1_inv_);
        const std::vector<double> L2_inv_T = transpose_sq(N_, L2_inv_);
        const std::vector<double> L3_inv_T = transpose_sq(L_, L3_inv_);

        std::vector<double> eps1(slice_size, 0.0);
        std::vector<double> w_slice(slice_size, 0.0);
        std::vector<double> rhs(slice_size, 0.0);
        std::vector<double> inv_diag(slice_size, 1.0);

        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            const int t = t_start_ + t_off;

            for (std::size_t idx = 0; idx < slice_size; ++idx) {
                eps1[idx] = std_norm(rng);
            }
            // Perturbation 1: (L3^{-T} (x) L2^{-T} (x) L1^{-T}) eps1
            const std::vector<double> pert1 =
                detail::tucker_product_3d(N_, L_, eps1, L1_inv_T, L2_inv_T, L3_inv_T);

            // Build canonical RHS + Perturbation 2 + Jacobi preconditioner
            for (int i = 0; i < N_; ++i) {
                const double p1_ii = Sigma1_inv_[static_cast<std::size_t>(i) * N_ + i];
                for (int j = 0; j < N_; ++j) {
                    const double p2_jj = Sigma2_inv_[static_cast<std::size_t>(j) * N_ + j];
                    for (int l = 0; l < L_; ++l) {
                        const double p3_ll = Sigma3_inv_[static_cast<std::size_t>(l) * L_ + l];
                        const std::size_t flat = (static_cast<std::size_t>(i) * N_ + j) * L_ + l;

                        if (i == j) {
                            w_slice[flat] = 0.0;
                            rhs[flat] = pert1[flat];
                            inv_diag[flat] = 1.0 / std::max(1e-12, p1_ii * p2_jj * p3_ll);
                        } else {
                            const double w = state.omega(i, j, l, t);
                            const double z = state.z(i, j, l, t, Y);
                            const double old_u = U(i, j, l, t_off);
                            const double b_lik = z - w * (state.H(i, j, l, t) - old_u);
                            w_slice[flat] = w;
                            rhs[flat] = b_lik + pert1[flat] + std::sqrt(std::max(0.0, w)) * std_norm(rng);
                            inv_diag[flat] = 1.0 / std::max(1e-12, p1_ii * p2_jj * p3_ll + w);
                        }
                    }
                }
            }

            // Matrix-vector product Q_t * v = (Sigma3^{-1} (x) Sigma2^{-1} (x) Sigma1^{-1}) v + w * v
            auto apply_Q = [&](const std::vector<double>& v) {
                std::vector<double> qv =
                    detail::tucker_product_3d(N_, L_, v, Sigma1_inv_, Sigma2_inv_, Sigma3_inv_);
                for (std::size_t idx = 0; idx < slice_size; ++idx) {
                    qv[idx] += w_slice[idx] * v[idx];
                }
                return qv;
            };

            // Warm-start PCG at current U_t
            std::vector<double> u_curr(slice_size, 0.0);
            for (int i = 0; i < N_; ++i) {
                for (int j = 0; j < N_; ++j) {
                    for (int l = 0; l < L_; ++l) {
                        u_curr[(static_cast<std::size_t>(i) * N_ + j) * L_ + l] =
                            U(i, j, l, t_off);
                    }
                }
            }

            std::vector<double> Qu = apply_Q(u_curr);
            std::vector<double> r_vec(slice_size, 0.0);
            std::vector<double> z_vec(slice_size, 0.0);
            double rz_old = 0.0;
            double rhs_norm_sq = 0.0;

            for (std::size_t idx = 0; idx < slice_size; ++idx) {
                r_vec[idx] = rhs[idx] - Qu[idx];
                z_vec[idx] = inv_diag[idx] * r_vec[idx];
                rz_old += r_vec[idx] * z_vec[idx];
                rhs_norm_sq += rhs[idx] * rhs[idx];
            }

            std::vector<double> p_vec = z_vec;
            const double tol_sq = pcg_tol_ * pcg_tol_ * std::max(1.0, rhs_norm_sq);

            for (int iter = 0; iter < pcg_max_iter_; ++iter) {
                double r_norm_sq = 0.0;
                for (double rv : r_vec) {
                    r_norm_sq += rv * rv;
                }
                if (r_norm_sq <= tol_sq) {
                    break;
                }

                const std::vector<double> Ap = apply_Q(p_vec);
                double pAp = 0.0;
                for (std::size_t idx = 0; idx < slice_size; ++idx) {
                    pAp += p_vec[idx] * Ap[idx];
                }
                if (pAp <= 1e-30) {
                    break;
                }

                const double alpha = rz_old / pAp;
                double rz_new = 0.0;
                for (std::size_t idx = 0; idx < slice_size; ++idx) {
                    u_curr[idx] += alpha * p_vec[idx];
                    r_vec[idx] -= alpha * Ap[idx];
                    z_vec[idx] = inv_diag[idx] * r_vec[idx];
                    rz_new += r_vec[idx] * z_vec[idx];
                }
                const double beta = rz_new / std::max(1e-30, rz_old);
                for (std::size_t idx = 0; idx < slice_size; ++idx) {
                    p_vec[idx] = z_vec[idx] + beta * p_vec[idx];
                }
                rz_old = rz_new;
            }

            // Store updated U_t and propagate off-diagonal changes to state.H
            for (int i = 0; i < N_; ++i) {
                for (int j = 0; j < N_; ++j) {
                    for (int l = 0; l < L_; ++l) {
                        const double new_u = u_curr[(static_cast<std::size_t>(i) * N_ + j) * L_ + l];
                        const double old_u = U(i, j, l, t_off);
                        U(i, j, l, t_off) = new_u;
                        if (i != j) {
                            state.H(i, j, l, t) += (new_u - old_u);
                        }
                    }
                }
            }
        }
    }

    template <typename RNG>
    void sample_covariances_inv_wishart(RNG& rng) {
        // 1. Update Sigma_1 ~ InvWishart(nu1 + T_eff * N * L, S1 + W1)
        std::vector<double> Scale1 = S1_;
        std::vector<double> tmp_NL(static_cast<std::size_t>(N_) * L_, 0.0);
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            // Compute V_t[i, j, l] = sum_{j', l'} Sigma2_inv(j, j') * Sigma3_inv(l, l') * U(i, j', l', t_off)
            for (int i = 0; i < N_; ++i) {
                std::fill(tmp_NL.begin(), tmp_NL.end(), 0.0);
                for (int j = 0; j < N_; ++j) {
                    for (int jp = 0; jp < N_; ++jp) {
                        const double s2 = Sigma2_inv_[static_cast<std::size_t>(j) * N_ + jp];
                        for (int l = 0; l < L_; ++l) {
                            for (int lp = 0; lp < L_; ++lp) {
                                tmp_NL[static_cast<std::size_t>(j) * L_ + l] +=
                                    s2 * Sigma3_inv_[static_cast<std::size_t>(l) * L_ + lp] *
                                    U(i, jp, lp, t_off);
                            }
                        }
                    }
                }
                for (int ip = i; ip < N_; ++ip) {
                    double dot = 0.0;
                    for (int j = 0; j < N_; ++j) {
                        for (int l = 0; l < L_; ++l) {
                            dot += tmp_NL[static_cast<std::size_t>(j) * L_ + l] *
                                   U(ip, j, l, t_off);
                        }
                    }
                    Scale1[static_cast<std::size_t>(i) * N_ + ip] += dot;
                    Scale1[static_cast<std::size_t>(ip) * N_ + i] =
                        Scale1[static_cast<std::size_t>(i) * N_ + ip];
                }
            }
        }
        Sigma1_ = detail::sample_inv_wishart(
            N_, nu1_ + static_cast<double>(T_eff_ * N_ * L_), Scale1, rng);

        // Enforce trace normalization tr(Sigma_1) = N, absorbing scale into Sigma_3
        double tr1 = 0.0;
        for (int i = 0; i < N_; ++i) {
            tr1 += Sigma1_[static_cast<std::size_t>(i) * N_ + i];
        }
        if (tr1 > 1e-15) {
            const double c1 = static_cast<double>(N_) / tr1;
            const double inv_c1 = 1.0 / c1;
            for (double& v : Sigma1_) {
                v *= c1;
            }
            for (double& v : Sigma3_) {
                v *= inv_c1;
            }
        }
        refresh_precisions();

        // 2. Update Sigma_2 ~ InvWishart(nu2 + T_eff * N * L, S2 + W2)
        std::vector<double> Scale2 = S2_;
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            for (int j = 0; j < N_; ++j) {
                std::fill(tmp_NL.begin(), tmp_NL.end(), 0.0);
                for (int i = 0; i < N_; ++i) {
                    for (int ip = 0; ip < N_; ++ip) {
                        const double s1 = Sigma1_inv_[static_cast<std::size_t>(i) * N_ + ip];
                        for (int l = 0; l < L_; ++l) {
                            for (int lp = 0; lp < L_; ++lp) {
                                tmp_NL[static_cast<std::size_t>(i) * L_ + l] +=
                                    s1 * Sigma3_inv_[static_cast<std::size_t>(l) * L_ + lp] *
                                    U(ip, j, lp, t_off);
                            }
                        }
                    }
                }
                for (int jp = j; jp < N_; ++jp) {
                    double dot = 0.0;
                    for (int i = 0; i < N_; ++i) {
                        for (int l = 0; l < L_; ++l) {
                            dot += tmp_NL[static_cast<std::size_t>(i) * L_ + l] *
                                   U(i, jp, l, t_off);
                        }
                    }
                    Scale2[static_cast<std::size_t>(j) * N_ + jp] += dot;
                    Scale2[static_cast<std::size_t>(jp) * N_ + j] =
                        Scale2[static_cast<std::size_t>(j) * N_ + jp];
                }
            }
        }
        Sigma2_ = detail::sample_inv_wishart(
            N_, nu2_ + static_cast<double>(T_eff_ * N_ * L_), Scale2, rng);

        // Enforce trace normalization tr(Sigma_2) = N, absorbing scale into Sigma_3
        double tr2 = 0.0;
        for (int j = 0; j < N_; ++j) {
            tr2 += Sigma2_[static_cast<std::size_t>(j) * N_ + j];
        }
        if (tr2 > 1e-15) {
            const double c2 = static_cast<double>(N_) / tr2;
            const double inv_c2 = 1.0 / c2;
            for (double& v : Sigma2_) {
                v *= c2;
            }
            for (double& v : Sigma3_) {
                v *= inv_c2;
            }
        }
        refresh_precisions();

        // 3. Update Sigma_3 ~ InvWishart(nu3 + T_eff * N^2, S3 + W3)
        std::vector<double> Scale3 = S3_;
        std::vector<double> tmp_NN(static_cast<std::size_t>(N_) * N_, 0.0);
        for (int t_off = 0; t_off < T_eff_; ++t_off) {
            for (int l = 0; l < L_; ++l) {
                std::fill(tmp_NN.begin(), tmp_NN.end(), 0.0);
                for (int i = 0; i < N_; ++i) {
                    for (int ip = 0; ip < N_; ++ip) {
                        const double s1 = Sigma1_inv_[static_cast<std::size_t>(i) * N_ + ip];
                        for (int j = 0; j < N_; ++j) {
                            for (int jp = 0; jp < N_; ++jp) {
                                tmp_NN[static_cast<std::size_t>(i) * N_ + j] +=
                                    s1 * Sigma2_inv_[static_cast<std::size_t>(j) * N_ + jp] *
                                    U(ip, jp, l, t_off);
                            }
                        }
                    }
                }
                for (int lp = l; lp < L_; ++lp) {
                    double dot = 0.0;
                    for (int i = 0; i < N_; ++i) {
                        for (int j = 0; j < N_; ++j) {
                            dot += tmp_NN[static_cast<std::size_t>(i) * N_ + j] *
                                   U(i, j, lp, t_off);
                        }
                    }
                    Scale3[static_cast<std::size_t>(l) * L_ + lp] += dot;
                    Scale3[static_cast<std::size_t>(lp) * L_ + l] =
                        Scale3[static_cast<std::size_t>(l) * L_ + lp];
                }
            }
        }
        Sigma3_ = detail::sample_inv_wishart(
            L_, nu3_ + static_cast<double>(T_eff_ * N_ * N_), Scale3, rng);
        refresh_precisions();
    }

    int N_;
    int L_;
    int T_;
    int t_start_;
    int T_eff_;
    double nu1_;
    double nu2_;
    double nu3_;
    double pcg_tol_;
    int pcg_max_iter_;
    std::vector<double> S1_;
    std::vector<double> S2_;
    std::vector<double> S3_;
    std::vector<double> Sigma1_;
    std::vector<double> Sigma2_;
    std::vector<double> Sigma3_;
    std::vector<double> Sigma1_inv_;
    std::vector<double> Sigma2_inv_;
    std::vector<double> Sigma3_inv_;
    std::vector<double> L1_inv_;
    std::vector<double> L2_inv_;
    std::vector<double> L3_inv_;
    std::vector<double> U_;
};

}  // namespace cdbn::predictors