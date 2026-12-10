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
#include "cdbn/predictors/degree_effect.hpp"
#include "cdbn/predictors/grid_block_effect.hpp"
#include "cdbn/predictors/intercept_effect.hpp"

namespace cdbn::predictors {

namespace detail {

// Dense Cholesky factorization Q = L * L^T (row-major d x d, lower triangle populated)
inline void dense_cholesky(int d, std::vector<double>& Q) {
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = Q[static_cast<std::size_t>(i) * d + j];
            for (int k = 0; k < j; ++k) {
                sum -= Q[static_cast<std::size_t>(i) * d + k] *
                       Q[static_cast<std::size_t>(j) * d + k];
            }
            if (i == j) {
                if (sum <= 1e-14 || !std::isfinite(sum)) {
                    sum = 1e-12;  // Safeguard against near-singular precision
                }
                Q[static_cast<std::size_t>(i) * d + j] = std::sqrt(sum);
            } else {
                Q[static_cast<std::size_t>(i) * d + j] =
                    sum / Q[static_cast<std::size_t>(j) * d + j];
            }
        }
    }
}

// Solve L * y = rhs (forward substitution, L lower triangular)
inline void solve_lower(int d, const std::vector<double>& L, std::vector<double>& x) {
    for (int i = 0; i < d; ++i) {
        double sum = x[i];
        for (int k = 0; k < i; ++k) {
            sum -= L[static_cast<std::size_t>(i) * d + k] * x[k];
        }
        x[i] = sum / L[static_cast<std::size_t>(i) * d + i];
    }
}

// Solve L^T * x = y (backward substitution, L lower triangular)
inline void solve_upper_transpose(int d, const std::vector<double>& L, std::vector<double>& x) {
    for (int i = d - 1; i >= 0; --i) {
        double sum = x[i];
        for (int k = i + 1; k < d; ++k) {
            sum -= L[static_cast<std::size_t>(k) * d + i] * x[k];
        }
        x[i] = sum / L[static_cast<std::size_t>(i) * d + i];
    }
}

// Solve M * x = b for small dense m x m SPD system via Gaussian elimination with partial pivoting
inline std::vector<double> solve_small_linear_system(int m,
                                                     std::vector<double> M,
                                                     std::vector<double> b) {
    for (int col = 0; col < m; ++col) {
        int pivot = col;
        double max_val = std::abs(M[static_cast<std::size_t>(col) * m + col]);
        for (int row = col + 1; row < m; ++row) {
            const double val = std::abs(M[static_cast<std::size_t>(row) * m + col]);
            if (val > max_val) {
                max_val = val;
                pivot = row;
            }
        }
        if (pivot != col) {
            for (int k = col; k < m; ++k) {
                std::swap(M[static_cast<std::size_t>(col) * m + k],
                          M[static_cast<std::size_t>(pivot) * m + k]);
            }
            std::swap(b[col], b[pivot]);
        }
        const double diag = M[static_cast<std::size_t>(col) * m + col];
        if (std::abs(diag) < 1e-15) {
            continue;
        }
        for (int row = col + 1; row < m; ++row) {
            const double factor = M[static_cast<std::size_t>(row) * m + col] / diag;
            for (int k = col; k < m; ++k) {
                M[static_cast<std::size_t>(row) * m + k] -=
                    factor * M[static_cast<std::size_t>(col) * m + k];
            }
            b[row] -= factor * b[col];
        }
    }
    std::vector<double> x(m, 0.0);
    for (int row = m - 1; row >= 0; --row) {
        double sum = b[row];
        for (int k = row + 1; k < m; ++k) {
            sum -= M[static_cast<std::size_t>(row) * m + k] * x[k];
        }
        const double diag = M[static_cast<std::size_t>(row) * m + row];
        x[row] = (std::abs(diag) > 1e-15) ? (sum / diag) : 0.0;
    }
    return x;
}

}  // namespace detail

/**
 * @brief Joint exact Gaussian Gibbs update for the entire additive structural block
 * theta_struct = (mu_0, alpha, delta, a^{out}, a^{in}, A) conditioned on (Pi, omega, r, MLTR, U),
 * with exact precision-weighted hyperplane projection onto all zero-sum identifiability
 * constraints C * theta_struct = 0.
 *
 * Eliminates posterior ridge zig-zag between mu_0, degrees, and block contrasts across all
 * models M3.1 through M5.5.
 */
template <typename RNG>
inline void update_joint_structural_block(
    const data::NetworkTensor& Y,
    inference::AugmentationState& state,
    RNG& rng,
    InterceptEffect* intercept = nullptr,
    DegreeEffect* degrees = nullptr,
    const partitions::GnedinPartition* single_pi = nullptr,
    BlockEffect* single_blocks = nullptr,
    GridBlockEffect* grid_blocks = nullptr) {
    const int N = state.N();
    const int L = state.L();
    const int T = state.T();
    const int t_start = state.t_start();
    const int T_eff = T - t_start;

    std::vector<double> prior_mean;
    std::vector<double> prior_prec;
    std::vector<std::vector<int>> constraint_rows;  // Each row lists indices summing to 0

    auto add_param = [&](double mean, double prec) -> int {
        const int idx = static_cast<int>(prior_mean.size());
        prior_mean.push_back(mean);
        prior_prec.push_back(prec);
        return idx;
    };

    // 1. Register parameter layout and zero-sum constraints
    int idx_mu0 = -1;
    std::vector<int> idx_alpha;
    std::vector<int> idx_delta;

    if (intercept != nullptr) {
        idx_mu0 = add_param(intercept->m0(), intercept->inv_var_mu0());
        if (L > 1) {
            const double prec_alpha = intercept->inv_var_alpha();
            idx_alpha.resize(L);
            for (int l = 0; l < L; ++l) {
                idx_alpha[l] = add_param(0.0, prec_alpha);
            }
            constraint_rows.push_back(idx_alpha);
        }
        if (T_eff > 1) {
            const double prec_delta = intercept->inv_var_delta();
            idx_delta.resize(T_eff);
            for (int t_off = 0; t_off < T_eff; ++t_off) {
                idx_delta[t_off] = add_param(0.0, prec_delta);
            }
            constraint_rows.push_back(idx_delta);
        }
    }

    std::vector<int> idx_a_out;
    std::vector<int> idx_a_in;
    if (degrees != nullptr) {
        const double prec_a = 1.0 / (degrees->sigma_a() * degrees->sigma_a());
        const int L_deg = degrees->L_eff();
        idx_a_out.resize(static_cast<std::size_t>(L_deg) * N);
        idx_a_in.resize(static_cast<std::size_t>(L_deg) * N);
        for (int s = 0; s < L_deg; ++s) {
            std::vector<int> row_out(N), row_in(N);
            for (int i = 0; i < N; ++i) {
                const int id_o = add_param(0.0, prec_a);
                const int id_i = add_param(0.0, prec_a);
                idx_a_out[static_cast<std::size_t>(s) * N + i] = id_o;
                idx_a_in[static_cast<std::size_t>(s) * N + i] = id_i;
                row_out[i] = id_o;
                row_in[i] = id_i;
            }
            constraint_rows.push_back(std::move(row_out));
            constraint_rows.push_back(std::move(row_in));
        }
    }

    // Single BlockEffect (Chapter 3: M3.1)
    int idx_single_A_start = -1;
    int K_single = 0;
    if (single_pi != nullptr && single_blocks != nullptr) {
        K_single = single_blocks->K();
        if (K_single > 1) {
            const double prec_A = single_blocks->inv_sigma_A_sq();
            const int K_sq = K_single * K_single;
            idx_single_A_start = static_cast<int>(prior_mean.size());
            std::vector<int> row_A(K_sq);
            for (int gk = 0; gk < K_sq; ++gk) {
                row_A[gk] = add_param(0.0, prec_A);
            }
            constraint_rows.push_back(std::move(row_A));
        }
    }

    // GridBlockEffect (Chapters 4 & 5: M4.1-M4.6, M5.2-M5.5)
    std::vector<int> idx_grid_A_start;
    if (grid_blocks != nullptr) {
        idx_grid_A_start.assign(static_cast<std::size_t>(L) * T, -1);
        for (int l = 0; l < L; ++l) {
            for (int t = t_start; t < T; ++t) {
                const int K_lt = grid_blocks->partition_at(l, t).K();
                if (K_lt > 1) {
                    const auto& A_lt = grid_blocks->slice_block(l, t);
                    const double prec_A = A_lt.inv_sigma_A_sq();
                    const int K_sq = K_lt * K_lt;
                    idx_grid_A_start[static_cast<std::size_t>(l) * T + t] =
                        static_cast<int>(prior_mean.size());
                    std::vector<int> row_A(K_sq);
                    for (int gk = 0; gk < K_sq; ++gk) {
                        row_A[gk] = add_param(0.0, prec_A);
                    }
                    constraint_rows.push_back(std::move(row_A));
                }
            }
        }
    }

    const int d = static_cast<int>(prior_mean.size());
    if (d == 0) {
        return;
    }

    // 2. Assemble dense precision matrix Q = X^T Omega X + Q_0 and RHS b = X^T tilde_kappa + Q_0 mu_0
    std::vector<double> Q(static_cast<std::size_t>(d) * d, 0.0);
    std::vector<double> b(d, 0.0);
    for (int p = 0; p < d; ++p) {
        Q[static_cast<std::size_t>(p) * d + p] = prior_prec[p];
        b[p] = prior_prec[p] * prior_mean[p];
    }

    int active_idx[6];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            for (int l = 0; l < L; ++l) {
                for (int t = t_start; t < T; ++t) {
                    int n_act = 0;
                    double h_struct_old = 0.0;

                    if (intercept != nullptr) {
                        active_idx[n_act++] = idx_mu0;
                        h_struct_old += intercept->mu0();
                        if (L > 1) {
                            active_idx[n_act++] = idx_alpha[l];
                            h_struct_old += intercept->alpha()[l];
                        }
                        if (T_eff > 1) {
                            active_idx[n_act++] = idx_delta[t - t_start];
                            h_struct_old += intercept->delta()[t - t_start];
                        }
                    }

                    if (degrees != nullptr) {
                        const int s_deg = degrees->per_layer() ? l : 0;
                        active_idx[n_act++] = idx_a_out[static_cast<std::size_t>(s_deg) * N + i];
                        active_idx[n_act++] = idx_a_in[static_cast<std::size_t>(s_deg) * N + j];
                        h_struct_old += degrees->out(i, l) + degrees->in(j, l);
                    }

                    if (single_pi != nullptr && single_blocks != nullptr && K_single > 1) {
                        const int g = single_pi->assignment(i);
                        const int k = single_pi->assignment(j);
                        active_idx[n_act++] = idx_single_A_start + g * K_single + k;
                        h_struct_old += (*single_blocks)(g, k);
                    } else if (grid_blocks != nullptr) {
                        const int start_lt = idx_grid_A_start[static_cast<std::size_t>(l) * T + t];
                        if (start_lt >= 0) {
                            const auto& pi_lt = grid_blocks->partition_at(l, t);
                            const int K_lt = pi_lt.K();
                            const int g = pi_lt.assignment(i);
                            const int k = pi_lt.assignment(j);
                            active_idx[n_act++] = start_lt + g * K_lt + k;
                            h_struct_old += grid_blocks->slice_block(l, t)(g, k);
                        }
                    }

                    const double w = state.omega(i, j, l, t);
                    const double z = state.z(i, j, l, t, Y);
                    const double h_non_struct = state.H(i, j, l, t) - h_struct_old;
                    const double rhs = z - w * h_non_struct;

                    for (int r_a = 0; r_a < n_act; ++r_a) {
                        const int p1 = active_idx[r_a];
                        b[p1] += rhs;
                        for (int c_a = 0; c_a < n_act; ++c_a) {
                            const int p2 = active_idx[c_a];
                            Q[static_cast<std::size_t>(p1) * d + p2] += w;
                        }
                    }
                }
            }
        }
    }

    // 3. Cholesky factorization and unconstrained Gaussian draw theta* ~ N(Q^{-1} b, Q^{-1})
    detail::dense_cholesky(d, Q);  // Q now stores lower-triangular L

    std::vector<double> mean_vec = b;
    detail::solve_lower(d, Q, mean_vec);
    detail::solve_upper_transpose(d, Q, mean_vec);

    std::normal_distribution<double> std_norm(0.0, 1.0);
    std::vector<double> eps(d);
    for (int p = 0; p < d; ++p) {
        eps[p] = std_norm(rng);
    }
    detail::solve_upper_transpose(d, Q, eps);

    std::vector<double> theta(d);
    for (int p = 0; p < d; ++p) {
        theta[p] = mean_vec[p] + eps[p];
    }

    // 4. Exact conditioning onto C * theta = 0:
    // theta_proj = theta - Q^{-1} C^T (C Q^{-1} C^T)^{-1} (C theta)
    const int m = static_cast<int>(constraint_rows.size());
    if (m > 0) {
        // W = Q^{-1} C^T (d x m stored column-major as m vectors of length d)
        std::vector<std::vector<double>> W(m, std::vector<double>(d, 0.0));
        std::vector<double> c_theta(m, 0.0);

        for (int c = 0; c < m; ++c) {
            double s_val = 0.0;
            for (int idx : constraint_rows[c]) {
                W[c][idx] = 1.0;
                s_val += theta[idx];
            }
            c_theta[c] = s_val;
            detail::solve_lower(d, Q, W[c]);
            detail::solve_upper_transpose(d, Q, W[c]);
        }

        // M = C * W (m x m)
        std::vector<double> M(static_cast<std::size_t>(m) * m, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < m; ++c) {
                double dot = 0.0;
                for (int idx : constraint_rows[r]) {
                    dot += W[c][idx];
                }
                M[static_cast<std::size_t>(r) * m + c] = dot;
            }
        }

        const std::vector<double> lambda = detail::solve_small_linear_system(m, std::move(M), c_theta);
        for (int c = 0; c < m; ++c) {
            for (int p = 0; p < d; ++p) {
                theta[p] -= W[c][p] * lambda[c];
            }
        }
    }

    // 5. Write back updated parameters and update state.H incrementally
    double new_mu0 = 0.0;
    std::vector<double> new_alpha(L, 0.0);
    std::vector<double> new_delta(T_eff, 0.0);
    if (intercept != nullptr) {
        new_mu0 = theta[idx_mu0];
        if (L > 1) {
            for (int l = 0; l < L; ++l) new_alpha[l] = theta[idx_alpha[l]];
        }
        if (T_eff > 1) {
            for (int t_off = 0; t_off < T_eff; ++t_off) new_delta[t_off] = theta[idx_delta[t_off]];
        }
    }

    std::vector<double> new_a_out, new_a_in;
    if (degrees != nullptr) {
        const int L_deg = degrees->L_eff();
        new_a_out.resize(static_cast<std::size_t>(L_deg) * N);
        new_a_in.resize(static_cast<std::size_t>(L_deg) * N);
        for (int s = 0; s < L_deg; ++s) {
            for (int i = 0; i < N; ++i) {
                new_a_out[static_cast<std::size_t>(s) * N + i] =
                    theta[idx_a_out[static_cast<std::size_t>(s) * N + i]];
                new_a_in[static_cast<std::size_t>(s) * N + i] =
                    theta[idx_a_in[static_cast<std::size_t>(s) * N + i]];
            }
        }
    }

    std::vector<double> new_single_A;
    if (single_pi != nullptr && single_blocks != nullptr) {
        if (K_single > 1) {
            const int K_sq = K_single * K_single;
            new_single_A.resize(K_sq);
            for (int gk = 0; gk < K_sq; ++gk) {
                new_single_A[gk] = theta[idx_single_A_start + gk];
            }
        } else {
            new_single_A = {0.0};
        }
    }

    // Update state.H before mutating parameter objects so old values are known
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                continue;
            }
            for (int l = 0; l < L; ++l) {
                for (int t = t_start; t < T; ++t) {
                    double old_contrib = 0.0;
                    double new_contrib = 0.0;

                    if (intercept != nullptr) {
                        old_contrib += (*intercept)(l, t);
                        new_contrib += new_mu0 + new_alpha[l] + new_delta[t - t_start];
                    }
                    if (degrees != nullptr) {
                        const int s_deg = degrees->per_layer() ? l : 0;
                        old_contrib += degrees->out(i, l) + degrees->in(j, l);
                        new_contrib += new_a_out[static_cast<std::size_t>(s_deg) * N + i] +
                                       new_a_in[static_cast<std::size_t>(s_deg) * N + j];
                    }
                    if (single_pi != nullptr && single_blocks != nullptr && K_single > 1) {
                        const int g = single_pi->assignment(i);
                        const int k = single_pi->assignment(j);
                        old_contrib += (*single_blocks)(g, k);
                        new_contrib += new_single_A[g * K_single + k];
                    } else if (grid_blocks != nullptr) {
                        const int start_lt = idx_grid_A_start[static_cast<std::size_t>(l) * T + t];
                        if (start_lt >= 0) {
                            const auto& pi_lt = grid_blocks->partition_at(l, t);
                            const int K_lt = pi_lt.K();
                            const int g = pi_lt.assignment(i);
                            const int k = pi_lt.assignment(j);
                            old_contrib += grid_blocks->slice_block(l, t)(g, k);
                            new_contrib += theta[start_lt + g * K_lt + k];
                        }
                    }

                    state.H(i, j, l, t) += (new_contrib - old_contrib);
                }
            }
        }
    }

    if (intercept != nullptr) {
        intercept->set_parameters(new_mu0, new_alpha, new_delta);
    }
    if (degrees != nullptr) {
        degrees->set_parameters(new_a_out, new_a_in);
    }
    if (single_pi != nullptr && single_blocks != nullptr) {
        single_blocks->set_matrix(K_single, std::move(new_single_A));
    } else if (grid_blocks != nullptr) {
        for (int l = 0; l < L; ++l) {
            for (int t = t_start; t < T; ++t) {
                const int start_lt = idx_grid_A_start[static_cast<std::size_t>(l) * T + t];
                const int K_lt = grid_blocks->partition_at(l, t).K();
                if (start_lt >= 0) {
                    std::vector<double> mat_lt(theta.begin() + start_lt,
                                               theta.begin() + start_lt + K_lt * K_lt);
                    grid_blocks->slice_block(l, t).set_matrix(K_lt, std::move(mat_lt));
                } else {
                    grid_blocks->slice_block(l, t).set_matrix(1, {0.0});
                }
            }
        }
    }
}

}  // namespace cdbn::predictors