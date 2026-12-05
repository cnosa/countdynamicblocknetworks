#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace cdbn::math {

constexpr double PI = 3.14159265358979323846;
constexpr double HALF_PI = 0.5 * PI;
constexpr double TWO_PI_SQ = 2.0 * PI * PI;
constexpr double INV_SQRT_2 = 0.70710678118654752440;
constexpr double LOG_TWO_PI = 1.83787706640934548356;
constexpr double EPS = 1e-12;

/**
 * @brief Numerically stable evaluation of log(1 + exp(x)).
 * Used in the Gibbs full conditional for the Negative Binomial dispersion r (Eq. 3.14).
 */
inline double log1pexp(double x) noexcept {
    if (x > 35.0) {
        return x;
    }
    if (x < -35.0) {
        return std::exp(x);
    }
    return std::log1p(std::exp(x));
}

/**
 * @brief Standard normal cumulative distribution function Phi(x).
 */
inline double normal_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * INV_SQRT_2);
}

/**
 * @brief Scaled complementary error function erfcx(x) = exp(x^2) * erfc(x) for x >= 0.
 * Prevents overflow/underflow in truncated Inverse Gaussian mass calculations.
 */
inline double erfcx_pos(double x) noexcept {
    if (x < 25.0) {
        return std::exp(x * x) * std::erfc(x);
    }
    // Asymptotic expansion for large x
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    const double series = 1.0 - 0.5 * inv_x2 + 0.75 * inv_x2 * inv_x2 - 1.875 * inv_x2 * inv_x2 * inv_x2;
    return (inv_x / std::sqrt(PI)) * series;
}

/**
 * @brief Convention 0 * log(0) = 0 for Shannon entropy and mutual information (Eq. 2.12).
 */
inline double xlogx(double p) noexcept {
    return (p <= 0.0) ? 0.0 : p * std::log(p);
}

/**
 * @brief Log-factorial log(n!) = lgamma(n + 1).
 */
inline double log_factorial(int n) {
    if (n < 0) {
        throw std::invalid_argument("log_factorial requires n >= 0");
    }
    return std::lgamma(static_cast<double>(n) + 1.0);
}

/**
 * @brief Log of the rising factorial (x)_m = x(x+1)...(x+m-1) = Gamma(x+m)/Gamma(x).
 * Used in the Gnedin process EPPF (Eq. 2.8).
 */
inline double log_rising_factorial(double x, int m) {
    if (m < 0) {
        throw std::invalid_argument("log_rising_factorial requires m >= 0");
    }
    if (m == 0) {
        return 0.0;
    }
    if (x <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    return std::lgamma(x + static_cast<double>(m)) - std::lgamma(x);
}

/**
 * @brief Digamma function psi(x) = d/dx log Gamma(x) for x > 0.
 */
inline double digamma(double x) {
    if (x <= 0.0) {
        throw std::invalid_argument("digamma requires x > 0");
    }
    double result = 0.0;
    while (x < 6.0) {
        result -= 1.0 / x;
        x += 1.0;
    }
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    result += std::log(x) - 0.5 * inv_x
              - inv_x2 * (1.0 / 12.0 - inv_x2 * (1.0 / 120.0 - inv_x2 / 252.0));
    return result;
}

/**
 * @brief Trigamma function psi_1(x) = d^2/dx^2 log Gamma(x) for x > 0.
 */
inline double trigamma(double x) {
    if (x <= 0.0) {
        throw std::invalid_argument("trigamma requires x > 0");
    }
    double result = 0.0;
    while (x < 6.0) {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    result += inv_x + 0.5 * inv_x2
              + inv_x * inv_x2 * (1.0 / 6.0 - inv_x2 * (1.0 / 30.0 - inv_x2 / 42.0));
    return result;
}

/**
 * @brief Numerically stable log-sum-exp over a vector of log-weights.
 */
inline double log_sum_exp(const std::vector<double>& log_weights) {
    if (log_weights.empty()) {
        return -std::numeric_limits<double>::infinity();
    }
    const double max_val = *std::max_element(log_weights.begin(), log_weights.end());
    if (!std::isfinite(max_val)) {
        return max_val;
    }
    double sum_exp = 0.0;
    for (double lw : log_weights) {
        sum_exp += std::exp(lw - max_val);
    }
    return max_val + std::log(sum_exp);
}

/**
 * @brief Draws a categorical index in {0, ..., K-1} from unnormalized log-probabilities.
 * Used in Neal's Algorithm 8 node reallocation (Eq. 3.15).
 */
template <typename RNG>
inline int categorical_sample_from_log_weights(const std::vector<double>& log_weights, RNG& rng) {
    if (log_weights.empty()) {
        throw std::invalid_argument("categorical_sample_from_log_weights requires non-empty weights");
    }
    const double max_val = *std::max_element(log_weights.begin(), log_weights.end());
    if (!std::isfinite(max_val)) {
        std::uniform_int_distribution<int> unif_idx(0, static_cast<int>(log_weights.size()) - 1);
        return unif_idx(rng);
    }

    double sum_probs = 0.0;
    for (double lw : log_weights) {
        sum_probs += std::exp(lw - max_val);
    }

    std::uniform_real_distribution<double> unif(0.0, sum_probs);
    const double target = unif(rng);
    double cumulative = 0.0;
    const int k_max = static_cast<int>(log_weights.size());
    for (int k = 0; k < k_max - 1; ++k) {
        cumulative += std::exp(log_weights[k] - max_val);
        if (target <= cumulative) {
            return k;
        }
    }
    return k_max - 1;
}

}  // namespace cdbn::math