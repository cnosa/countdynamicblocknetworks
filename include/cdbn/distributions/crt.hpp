#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

#include "cdbn/math/numerics.hpp"

namespace cdbn::distributions {

/**
 * @brief Samples from the Chinese Restaurant Table distribution L ~ CRT(m, r)
 * (Zhou & Carin, 2015; Definition A.16; Eq. 3.13).
 *
 * Represents L = sum_{j=1}^m Bernoulli(r / (r + j - 1)) with L = 0 when m = 0.
 * Uses exact Bernoulli simulation up to m_exact = 2000 and exact digamma/trigamma
 * moment matching for large aggregated counts (e.g. Chapter 3 static projection).
 */
template <typename RNG>
inline int64_t sample_crt(int64_t m, double r, RNG& rng) {
    if (m < 0) {
        throw std::invalid_argument("sample_crt requires m >= 0");
    }
    if (r <= 0.0 || !std::isfinite(r)) {
        throw std::invalid_argument("sample_crt requires finite r > 0");
    }
    if (m == 0) {
        return 0;
    }

    constexpr int64_t EXACT_CUTOFF = 2000;
    const int64_t exact_steps = std::min(m, EXACT_CUTOFF);

    std::uniform_real_distribution<double> unif(0.0, 1.0);
    int64_t tables = 0;
    for (int64_t j = 1; j <= exact_steps; ++j) {
        const double prob = r / (r + static_cast<double>(j - 1));
        if (unif(rng) < prob) {
            ++tables;
        }
    }

    if (m > EXACT_CUTOFF) {
        // Tail sum from j = EXACT_CUTOFF + 1 to m
        const double a = r + static_cast<double>(EXACT_CUTOFF);
        const double b = r + static_cast<double>(m);
        const double tail_mean = r * (math::digamma(b) - math::digamma(a));
        const double tail_var = std::max(1e-12, tail_mean - r * r * (math::trigamma(a) - math::trigamma(b)));

        std::normal_distribution<double> norm(tail_mean, std::sqrt(tail_var));
        const int64_t max_tail = m - EXACT_CUTOFF;
        const int64_t tail_draw = std::clamp<int64_t>(std::llround(norm(rng)), 0, max_tail);
        tables += tail_draw;
    }

    return tables;
}

/**
 * @brief Exact mean E[L] = r * (psi(r + m) - psi(r)) of CRT(m, r).
 */
inline double crt_mean(int64_t m, double r) {
    if (m <= 0) {
        return 0.0;
    }
    return r * (math::digamma(r + static_cast<double>(m)) - math::digamma(r));
}

}  // namespace cdbn::distributions