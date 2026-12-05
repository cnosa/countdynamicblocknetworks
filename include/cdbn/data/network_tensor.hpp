#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cdbn::data {

/**
 * @brief Fourth-order directed relational count tensor Y = (y_{i,j,l,t}) in N_0^{N x N x L x T}
 * with zero self-loops (y_{i,i,l,t} = 0), supporting static (L=1, T=1), multilayer (T=1),
 * dynamic (L=1), and full dynamic multilayer representations (Sections 2.1, 3.1, 4.1-4.2, 5.1).
 *
 * Memory layout is contiguous row-major (i, j, l, t) for zero-copy Python/NumPy interoperability.
 */
class NetworkTensor {
public:
    NetworkTensor(int n_nodes, int n_layers, int n_time)
        : N_(n_nodes),
          L_(n_layers),
          T_(n_time),
          data_(static_cast<std::size_t>(n_nodes) * n_nodes * n_layers * n_time, 0) {
        if (N_ < 2 || L_ < 1 || T_ < 1) {
            throw std::invalid_argument("NetworkTensor requires N >= 2, L >= 1, and T >= 1");
        }
    }

    NetworkTensor(int n_nodes, int n_layers, int n_time, std::vector<int64_t> counts)
        : N_(n_nodes), L_(n_layers), T_(n_time), data_(std::move(counts)) {
        if (N_ < 2 || L_ < 1 || T_ < 1) {
            throw std::invalid_argument("NetworkTensor requires N >= 2, L >= 1, and T >= 1");
        }
        const std::size_t expected = static_cast<std::size_t>(N_) * N_ * L_ * T_;
        if (data_.size() != expected) {
            throw std::invalid_argument("NetworkTensor data buffer size mismatch");
        }
        zero_diagonal();
    }

    // Convenience constructors matching the thesis chapters
    static NetworkTensor from_2d_static(int n_nodes, std::vector<int64_t> counts) {
        return NetworkTensor(n_nodes, 1, 1, std::move(counts));
    }

    static NetworkTensor from_3d_multilayer(int n_nodes, int n_layers, std::vector<int64_t> counts) {
        return NetworkTensor(n_nodes, n_layers, 1, std::move(counts));
    }

    static NetworkTensor from_3d_dynamic(int n_nodes, int n_time, std::vector<int64_t> counts) {
        return NetworkTensor(n_nodes, 1, n_time, std::move(counts));
    }

    int N() const noexcept { return N_; }
    int L() const noexcept { return L_; }
    int T() const noexcept { return T_; }
    std::size_t size() const noexcept { return data_.size(); }

    std::size_t index(int i, int j, int l, int t) const noexcept {
        return (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_) + t;
    }

    int64_t operator()(int i, int j, int l = 0, int t = 0) const noexcept {
        return data_[index(i, j, l, t)];
    }

    int64_t& operator()(int i, int j, int l = 0, int t = 0) noexcept {
        return data_[index(i, j, l, t)];
    }

    const std::vector<int64_t>& raw_data() const noexcept { return data_; }
    std::vector<int64_t>& raw_data() noexcept { return data_; }

    /**
     * @brief Enforces y_{i,i,l,t} = 0 across all layers and time steps.
     */
    void zero_diagonal() noexcept {
        for (int i = 0; i < N_; ++i) {
            for (int l = 0; l < L_; ++l) {
                for (int t = 0; t < T_; ++t) {
                    (*this)(i, i, l, t) = 0;
                }
            }
        }
    }

    /**
     * @brief Time- and layer-aggregated dyadic matrix Y^{{I,J}} in N_0^{N x N x 1 x 1}
     * (Chapter 3, Eq. 3.1).
     */
    NetworkTensor project_IJ() const {
        NetworkTensor proj(N_, 1, 1);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                int64_t sum = 0;
                for (int l = 0; l < L_; ++l) {
                    for (int t = 0; t < T_; ++t) {
                        sum += (*this)(i, j, l, t);
                    }
                }
                proj(i, j, 0, 0) = sum;
            }
        }
        return proj;
    }

    /**
     * @brief Time-aggregated multilayer tensor Y^{{I,J,L}} in N_0^{N x N x L x 1}
     * (Chapter 4, Section 4.1).
     */
    NetworkTensor project_IJL() const {
        NetworkTensor proj(N_, L_, 1);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    int64_t sum = 0;
                    for (int t = 0; t < T_; ++t) {
                        sum += (*this)(i, j, l, t);
                    }
                    proj(i, j, l, 0) = sum;
                }
            }
        }
        return proj;
    }

    /**
     * @brief Layer-aggregated longitudinal tensor Y^{{I,J,T}} in N_0^{N x N x 1 x T}
     * (Chapter 4, Section 4.2).
     */
    NetworkTensor project_IJT() const {
        NetworkTensor proj(N_, 1, T_);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int t = 0; t < T_; ++t) {
                    int64_t sum = 0;
                    for (int l = 0; l < L_; ++l) {
                        sum += (*this)(i, j, l, t);
                    }
                    proj(i, j, 0, t) = sum;
                }
            }
        }
        return proj;
    }

    /**
     * @brief Computes the log-transformed lagged relational tensor X_t = log(Y_{t-1} + 1)
     * in R^{N x N x L x (T - 1)} for t = 1, ..., T - 1 (0-indexed; thesis t = 2, ..., T)
     * used in NB-MLTR (Chapter 5, Section 5.1, Eq. 5.1).
     */
    std::vector<double> compute_lagged_log_covariates() const {
        if (T_ < 2) {
            throw std::logic_error("compute_lagged_log_covariates requires T >= 2");
        }
        const int T_eff = T_ - 1;
        std::vector<double> X(static_cast<std::size_t>(N_) * N_ * L_ * T_eff, 0.0);
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t_idx = 0; t_idx < T_eff; ++t_idx) {
                        const double y_lag = static_cast<double>((*this)(i, j, l, t_idx));
                        const std::size_t flat_idx =
                            (((static_cast<std::size_t>(i) * N_ + j) * L_ + l) * T_eff) + t_idx;
                        X[flat_idx] = std::log1p(y_lag);
                    }
                }
            }
        }
        return X;
    }

    int64_t total_events() const noexcept {
        int64_t total = 0;
        for (int i = 0; i < N_; ++i) {
            for (int j = 0; j < N_; ++j) {
                if (i == j) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = 0; t < T_; ++t) {
                        total += (*this)(i, j, l, t);
                    }
                }
            }
        }
        return total;
    }

    /**
     * @brief Directional asymmetry D_{l,t} defined in Section 2.1.
     */
    double directional_asymmetry(int l, int t) const noexcept {
        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < N_; ++i) {
            for (int j = i + 1; j < N_; ++j) {
                const double y_ij = static_cast<double>((*this)(i, j, l, t));
                const double y_ji = static_cast<double>((*this)(j, i, l, t));
                num += std::abs(y_ij - y_ji);
                den += (y_ij + y_ji);
            }
        }
        return (den > 0.0) ? (num / den) : 0.0;
    }

private:
    int N_;
    int L_;
    int T_;
    std::vector<int64_t> data_;
};

}  // namespace cdbn::data