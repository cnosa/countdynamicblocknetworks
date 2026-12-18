#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/inference/augmentation.hpp"

namespace cdbn::inference {

struct ModelEvaluationSummary {
    double lppd = 0.0;
    double p_waic = 0.0;
    double waic = 0.0;
    double test_lpd = 0.0;
    double test_rmse = 0.0;
    double test_mae = 0.0;
    std::size_t n_obs = 0;
    std::size_t n_test = 0;
    std::size_t n_samples = 0;
};

/**
 * @brief Streaming evaluator for Chapter 5 NB-DC-SBM / MLTR models.
 * Accumulates WAIC (lppd, p_waic), optional hold-out predictive metrics
 * (LPD, RMSE, MAE), and Posterior Similarity Matrices (PSM) without storing
 * full 4D tensors in memory.
 */
class StreamingModelEvaluator {
public:
    StreamingModelEvaluator(int N,
                            int L,
                            int T,
                            int t_start = 1,
                            int num_partitions = 1,
                            std::vector<std::uint8_t> test_mask = {})
        : N_(N),
          L_(L),
          T_(T),
          t_start_(t_start),
          P_(std::max(0, num_partitions)),
          T_eff_(T - t_start),
          test_mask_(std::move(test_mask)) {
        if (N_ < 2 || L_ < 1 || T_eff_ < 1) {
            throw std::invalid_argument("Invalid dimensions in StreamingModelEvaluator");
        }
        const std::size_t total_cells =
            static_cast<std::size_t>(N_) * N_ * L_ * T_eff_;

        if (!test_mask_.empty() && test_mask_.size() != static_cast<std::size_t>(N_) * N_ * L_ * T_) {
            throw std::invalid_argument("test_mask must have size N * N * L * T");
        }

        // Streaming WAIC accumulators using log-sum-exp for numerical stability
        max_log_p_.assign(total_cells, -std::numeric_limits<double>::infinity());
        sum_exp_log_p_.assign(total_cells, 0.0);
        sum_log_p_.assign(total_cells, 0.0);
        sum_log_p_sq_.assign(total_cells, 0.0);
        sum_mu_.assign(total_cells, 0.0);

        if (P_ > 0) {
            psm_.assign(static_cast<std::size_t>(P_) * N_ * N_, 0.0);
        }
    }

    /**
     * @brief Exact Negative Binomial log-pmf with logit(p) = h and dispersion r:
     *   log p(y | r, h) = lgamma(y + r) - lgamma(r) - lgamma(y + 1)
     *                     + y * log(p) + r * log(1 - p)
     */
    static double nb_log_pmf(double y, double r, double h) noexcept {
        // Stable log(p) = -log(1 + exp(-h)) and log(1 - p) = -log(1 + exp(h))
        const double log_p = (h >= 0.0)
            ? -std::log1p(std::exp(-h))
            : (h - std::log1p(std::exp(h)));
        const double log_1mp = (h >= 0.0)
            ? (-h - std::log1p(std::exp(-h)))
            : -std::log1p(std::exp(h));
        return std::lgamma(y + r) - std::lgamma(r) - std::lgamma(y + 1.0)
               + y * log_p + r * log_1mp;
    }

    /**
     * @brief Mean of NB(r, p) with logit(p) = h: mu = r * p / (1 - p) = r * exp(h).
     */
    static double nb_mean(double r, double h) noexcept {
        return r * std::exp(std::clamp(h, -30.0, 30.0));
    }

    /**
     * @brief Updates WAIC, predictive accumulators, and (optionally) PSM for one posterior draw.
     */
    void update(const data::NetworkTensor& Y,
                const AugmentationState& state,
                const std::vector<std::vector<int>>& partitions = {}) {
        const double r = state.r();
        ++n_samples_;

        for (int u = 0; u < N_; ++u) {
            for (int v = 0; v < N_; ++v) {
                if (u == v) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        const int t_off = t - t_start_;
                        const std::size_t idx = flat_eff_index(u, v, l, t_off);
                        const double y = static_cast<double>(Y(u, v, l, t));
                        const double h = state.H(u, v, l, t);
                        const double lp = nb_log_pmf(y, r, h);

                        // Online log-sum-exp update
                        if (lp > max_log_p_[idx]) {
                            sum_exp_log_p_[idx] =
                                sum_exp_log_p_[idx] * std::exp(max_log_p_[idx] - lp) + 1.0;
                            max_log_p_[idx] = lp;
                        } else {
                            sum_exp_log_p_[idx] += std::exp(lp - max_log_p_[idx]);
                        }

                        sum_log_p_[idx] += lp;
                        sum_log_p_sq_[idx] += lp * lp;
                        sum_mu_[idx] += nb_mean(r, h);
                    }
                }
            }
        }

        if (P_ > 0 && !partitions.empty()) {
            const int p_lim = std::min(P_, static_cast<int>(partitions.size()));
            for (int p = 0; p < p_lim; ++p) {
                const auto& z = partitions[p];
                if (static_cast<int>(z.size()) != N_) {
                    continue;
                }
                const std::size_t p_off = static_cast<std::size_t>(p) * N_ * N_;
                for (int i = 0; i < N_; ++i) {
                    for (int j = i; j < N_; ++j) {
                        if (z[i] == z[j]) {
                            psm_[p_off + static_cast<std::size_t>(i) * N_ + j] += 1.0;
                            if (i != j) {
                                psm_[p_off + static_cast<std::size_t>(j) * N_ + i] += 1.0;
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * @brief Finalizes and returns WAIC and hold-out predictive metrics.
     */
    ModelEvaluationSummary finalize(const data::NetworkTensor& Y) const {
        ModelEvaluationSummary out;
        out.n_samples = n_samples_;
        if (n_samples_ == 0) {
            return out;
        }

        const double inv_S = 1.0 / static_cast<double>(n_samples_);
        const double log_S = std::log(static_cast<double>(n_samples_));
        double sq_err_sum = 0.0;
        double abs_err_sum = 0.0;

        for (int u = 0; u < N_; ++u) {
            for (int v = 0; v < N_; ++v) {
                if (u == v) {
                    continue;
                }
                for (int l = 0; l < L_; ++l) {
                    for (int t = t_start_; t < T_; ++t) {
                        const int t_off = t - t_start_;
                        const std::size_t idx = flat_eff_index(u, v, l, t_off);
                        const double lppd_i =
                            max_log_p_[idx] + std::log(sum_exp_log_p_[idx]) - log_S;
                        const double mean_lp = sum_log_p_[idx] * inv_S;
                        const double var_lp = (n_samples_ > 1)
                            ? std::max(0.0, (sum_log_p_sq_[idx] - n_samples_ * mean_lp * mean_lp) /
                                                static_cast<double>(n_samples_ - 1))
                            : 0.0;

                        const bool is_test = !test_mask_.empty() &&
                                             test_mask_[flat_full_index(u, v, l, t)] != 0;
                        if (is_test) {
                            const double y = static_cast<double>(Y(u, v, l, t));
                            const double y_hat = sum_mu_[idx] * inv_S;
                            const double err = y - y_hat;
                            out.test_lpd += lppd_i;
                            sq_err_sum += err * err;
                            abs_err_sum += std::abs(err);
                            ++out.n_test;
                        } else {
                            out.lppd += lppd_i;
                            out.p_waic += var_lp;
                            ++out.n_obs;
                        }
                    }
                }
            }
        }

        out.waic = -2.0 * (out.lppd - out.p_waic);
        if (out.n_test > 0) {
            out.test_rmse = std::sqrt(sq_err_sum / static_cast<double>(out.n_test));
            out.test_mae = abs_err_sum / static_cast<double>(out.n_test);
        }
        return out;
    }

    /**
     * @brief Returns normalized Posterior Similarity Matrix (N x N flat) for partition index p.
     */
    std::vector<double> posterior_similarity_matrix(int p) const {
        if (p < 0 || p >= P_) {
            throw std::out_of_range("Partition index p out of range in posterior_similarity_matrix");
        }
        std::vector<double> out(static_cast<std::size_t>(N_) * N_, 0.0);
        if (n_samples_ == 0) {
            return out;
        }
        const double inv_S = 1.0 / static_cast<double>(n_samples_);
        const std::size_t p_off = static_cast<std::size_t>(p) * N_ * N_;
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = psm_[p_off + i] * inv_S;
        }
        return out;
    }

    /**
     * @brief Simple autocorrelation-based Effective Sample Size (Geyer's initial positive sequence).
     */
    static double compute_ess(const std::vector<double>& x) noexcept {
        const std::size_t n = x.size();
        if (n < 4) {
            return static_cast<double>(n);
        }
        double mean = 0.0;
        for (double v : x) {
            mean += v;
        }
        mean /= static_cast<double>(n);

        double var = 0.0;
        for (double v : x) {
            const double d = v - mean;
            var += d * d;
        }
        if (var <= 1e-15) {
            return static_cast<double>(n);
        }

        double tau = 1.0;
        const std::size_t max_lag = n / 2;
        for (std::size_t lag = 1; lag < max_lag; ++lag) {
            double cov = 0.0;
            for (std::size_t i = 0; i < n - lag; ++i) {
                cov += (x[i] - mean) * (x[i + lag] - mean);
            }
            const double acf = cov / var;
            if (acf <= 0.0) {
                break;
            }
            tau += 2.0 * acf;
        }
        return std::max(1.0, static_cast<double>(n) / tau);
    }

private:
    std::size_t flat_eff_index(int u, int v, int l, int t_off) const noexcept {
        return ((static_cast<std::size_t>(u) * N_ + v) * L_ + l) * T_eff_ + t_off;
    }

    std::size_t flat_full_index(int u, int v, int l, int t) const noexcept {
        return ((static_cast<std::size_t>(u) * N_ + v) * L_ + l) * T_ + t;
    }

    int N_;
    int L_;
    int T_;
    int t_start_;
    int P_;
    int T_eff_;
    std::size_t n_samples_ = 0;
    std::vector<std::uint8_t> test_mask_;

    std::vector<double> max_log_p_;
    std::vector<double> sum_exp_log_p_;
    std::vector<double> sum_log_p_;
    std::vector<double> sum_log_p_sq_;
    std::vector<double> sum_mu_;
    std::vector<double> psm_;
};

}  // namespace cdbn::inference