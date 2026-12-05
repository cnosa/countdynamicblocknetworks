#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>

#include "cdbn/math/numerics.hpp"

namespace cdbn::distributions {

namespace detail {

constexpr double PG_TRUNCATION = 0.64;

template <typename RNG>
inline double next_uniform_open(RNG& rng) noexcept {
    constexpr std::uint64_t range = static_cast<std::uint64_t>(RNG::max() - RNG::min());
    if constexpr (range == 0xFFFFFFFFFFFFFFFFULL) {
        const std::uint64_t u = static_cast<std::uint64_t>(rng() - RNG::min());
        return (static_cast<double>(u >> 11) + 0.5) * 0x1.0p-53;
    } else {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        const double u = unif(rng);
        return (u > 0.0) ? u : 0x1.0p-54;
    }
}

/**
 * @brief Stack-local Box-Muller normal stream (caches spare variate, OpenMP-safe).
 */
template <typename RNG>
struct NormalStream {
    RNG& rng;
    double spare = 0.0;
    bool has_spare = false;

    explicit NormalStream(RNG& r) noexcept : rng(r) {}

    double next() noexcept {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        while (true) {
            const double u1 = 2.0 * next_uniform_open(rng) - 1.0;
            const double u2 = 2.0 * next_uniform_open(rng) - 1.0;
            const double s = u1 * u1 + u2 * u2;
            if (s > 0.0 && s < 1.0) {
                const double mul = std::sqrt(-2.0 * std::log(s) / s);
                spare = u2 * mul;
                has_spare = true;
                return u1 * mul;
            }
        }
    }
};

struct GammaParams {
    double d;
    double c;
    double inv_shape;
    bool is_fractional;

    explicit GammaParams(double shape) noexcept
        : d(0.0), c(0.0), inv_shape(1.0 / shape), is_fractional(shape < 1.0) {
        const double boosted = is_fractional ? (shape + 1.0) : shape;
        d = boosted - (1.0 / 3.0);
        c = 1.0 / std::sqrt(9.0 * d);
    }
};

template <typename RNG>
inline double sample_unit_gamma(const GammaParams& gp, NormalStream<RNG>& norm) noexcept {
    while (true) {
        double x = 0.0;
        double v = 0.0;
        do {
            x = norm.next();
            v = 1.0 + gp.c * x;
        } while (v <= 0.0);

        v = v * v * v;
        const double u = next_uniform_open(norm.rng);
        const double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2 ||
            std::log(u) < 0.5 * x2 + gp.d * (1.0 - v + std::log(v))) {
            double g = gp.d * v;
            if (gp.is_fractional) {
                // Exact u^(1/shape) = exp(log(u) / shape), ~5x faster than std::pow on MSVC
                g *= std::exp(std::log(next_uniform_open(norm.rng)) * gp.inv_shape);
            }
            return g;
        }
    }
}

inline double pg_series_ratio(int n, double x) noexcept {
    const double coeff = static_cast<double>(2 * n + 1);
    const double nn1 = static_cast<double>(n) * static_cast<double>(n + 1);
    if (x <= PG_TRUNCATION) {
        return coeff * std::exp(-2.0 * nn1 / x);
    }
    return coeff * std::exp(-0.5 * math::PI * math::PI * nn1 * x);
}

inline double pg_left_mass_scaled(double z) noexcept {
    constexpr double t = PG_TRUNCATION;
    const double sqrt_t = std::sqrt(t);
    if (z < 1e-8) {
        return 2.0 * std::erfc(1.0 / (std::sqrt(2.0) * sqrt_t));
    }
    const double a = (z * t - 1.0) / sqrt_t;
    const double b = (z * t + 1.0) / sqrt_t;
    const double term1 = 2.0 * math::normal_cdf(a);
    const double term2 = std::exp(z - 0.5 * (z * z * t + 1.0 / t)) * math::erfcx_pos(b * math::INV_SQRT_2);
    return term1 + term2;
}

struct Pg1Params {
    double z;
    double inv_k_rate;
    double p_over_pq;
    double neg_half_z_sq;
    double mu;
    double half_mu;
    double mu_sq;
    bool use_devroye_ig;
    bool extreme_z;

    explicit Pg1Params(double c) noexcept
        : z(0.5 * std::abs(c)),
          inv_k_rate(0.0),
          p_over_pq(0.0),
          neg_half_z_sq(-0.5 * z * z),
          mu(0.0),
          half_mu(0.0),
          mu_sq(0.0),
          use_devroye_ig(z < 1.0 / PG_TRUNCATION),
          extreme_z(z > 1e150) {
        if (extreme_z) {
            return;
        }
        constexpr double t = PG_TRUNCATION;
        const double k_rate = 0.125 * math::PI * math::PI + 0.5 * z * z;
        inv_k_rate = 1.0 / k_rate;
        const double p_scaled = (z > 40.0) ? 0.0 : (math::HALF_PI * inv_k_rate) * std::exp(z - k_rate * t);
        const double q_scaled = pg_left_mass_scaled(z);
        p_over_pq = p_scaled / (p_scaled + q_scaled);

        if (!use_devroye_ig) {
            mu = 1.0 / z;
            half_mu = 0.5 * mu;
            mu_sq = mu * mu;
        }
    }
};

template <typename RNG>
inline double sample_truncated_ig_cached(const Pg1Params& p, NormalStream<RNG>& norm) noexcept {
    constexpr double t = PG_TRUNCATION;
    constexpr double two_over_t = 2.0 / t;

    if (p.use_devroye_ig) {
        while (true) {
            const double e1 = -std::log(next_uniform_open(norm.rng));
            const double e2 = -std::log(next_uniform_open(norm.rng));
            if (e1 * e1 <= two_over_t * e2) {
                const double denom = 1.0 + t * e1;
                const double x = t / (denom * denom);
                if (std::log(next_uniform_open(norm.rng)) <= p.neg_half_z_sq * x) {
                    return x;
                }
            }
        }
    }

    while (true) {
        const double y = norm.next();
        const double v = y * y;
        const double mu_v = p.mu * v;
        double x = p.mu + p.half_mu * mu_v - p.half_mu * std::sqrt(4.0 * mu_v + mu_v * mu_v);
        if (next_uniform_open(norm.rng) > p.mu / (p.mu + x)) {
            x = p.mu_sq / x;
        }
        if (x <= t) {
            return x;
        }
    }
}

template <typename RNG>
inline double sample_pg1_cached(const Pg1Params& p, NormalStream<RNG>& norm) noexcept {
    if (p.extreme_z) {
        return 0.25 / p.z;
    }

    constexpr double t = PG_TRUNCATION;
    while (true) {
        double x = 0.0;
        if (next_uniform_open(norm.rng) < p.p_over_pq) {
            x = t - std::log(next_uniform_open(norm.rng)) * p.inv_k_rate;
        } else {
            x = sample_truncated_ig_cached(p, norm);
        }

        double s = 1.0;
        const double u = next_uniform_open(norm.rng);
        int n = 1;
        while (true) {
            if (n % 2 == 1) {
                s -= pg_series_ratio(n, x);
                if (u <= s) {
                    return 0.25 * x;
                }
            } else {
                s += pg_series_ratio(n, x);
                if (u > s) {
                    break;
                }
            }
            ++n;
        }
    }
}

template <typename RNG>
inline double sample_pg_fractional(double delta, double c, NormalStream<RNG>& norm) {
    constexpr int TRUNC_TERMS = 20;
    const double a = std::abs(c) / (2.0 * math::PI);
    const double a2 = a * a;

    const GammaParams gp(delta);
    double sum = 0.0;
    for (int k = 1; k <= TRUNC_TERMS; ++k) {
        const double shift = static_cast<double>(k) - 0.5;
        sum += sample_unit_gamma(gp, norm) / (shift * shift + a2);
    }

    const double k0 = static_cast<double>(TRUNC_TERMS);
    const double ratio = a / k0;
    double tail_inv1 = 0.0;
    double tail_inv2 = 0.0;
    if (ratio < 1e-2) {
        const double u = ratio * ratio;
        tail_inv1 = (1.0 - u / 3.0 + (u * u) / 5.0 - (u * u * u) / 7.0) / k0;
        tail_inv2 = (1.0 / 3.0 - 0.4 * u + (3.0 / 7.0) * u * u - (4.0 / 9.0) * u * u * u)
                    / (k0 * k0 * k0);
    } else {
        const double atan_term = std::atan(ratio);
        tail_inv1 = atan_term / a;
        tail_inv2 = 0.5 * (atan_term / (a * a2) - k0 / (a2 * (k0 * k0 + a2)));
    }
    const double k0_sq_plus_a2 = k0 * k0 + a2;
    tail_inv1 -= k0 / (12.0 * k0_sq_plus_a2 * k0_sq_plus_a2);

    const double tail_mean = delta * tail_inv1;
    const double tail_var = delta * tail_inv2;
    if (tail_mean > 0.0 && tail_var > 0.0) {
        const double shape = (tail_mean * tail_mean) / tail_var;
        const double scale = tail_var / tail_mean;
        const GammaParams tail_gp(shape);
        sum += scale * sample_unit_gamma(tail_gp, norm);
    }

    return sum / math::TWO_PI_SQ;
}

}  // namespace detail

inline double pg_mean(double b, double c) noexcept {
    if (b <= 0.0) {
        return 0.0;
    }
    const double z = 0.5 * std::abs(c);
    if (z < 1e-6) {
        const double z2 = z * z;
        return 0.25 * b * (1.0 - z2 / 3.0 + (2.0 / 15.0) * z2 * z2);
    }
    return (b * std::tanh(z)) / (4.0 * z);
}

inline double pg_variance(double b, double c) noexcept {
    if (b <= 0.0) {
        return 0.0;
    }
    const double z = 0.5 * std::abs(c);
    if (z < 1e-5) {
        const double z2 = z * z;
        return (b / 24.0) * (1.0 - 0.8 * z2 + (17.0 / 35.0) * z2 * z2);
    }
    if (z > 40.0) {
        return (b / (16.0 * z)) / (z * z);
    }
    const double th = std::tanh(z);
    const double sech = 1.0 / std::cosh(z);
    return (b * (th - z * sech * sech)) / (16.0 * z * z * z);
}

template <typename RNG>
inline double sample_pg(double b, double c, RNG& rng) {
    if (b < 0.0 || !std::isfinite(b) || !std::isfinite(c)) {
        throw std::invalid_argument("sample_pg requires finite b >= 0 and c");
    }
    if (b == 0.0) {
        return 0.0;
    }

    detail::NormalStream<RNG> norm(rng);

    if (b >= 170.0) {
        const double mean = pg_mean(b, c);
        const double var = pg_variance(b, c);
        if (!(var > 0.0) || !std::isfinite(var)) {
            return mean;
        }
        const double sd = std::sqrt(var);
        while (true) {
            const double x = mean + sd * norm.next();
            if (x > 0.0) {
                return x;
            }
        }
    }

    if (b >= 25.0) {
        const double mean = pg_mean(b, c);
        const double var = pg_variance(b, c);
        if (!(var > 0.0) || !std::isfinite(var)) {
            return mean;
        }
        const detail::GammaParams gp((mean * mean) / var);
        const double scale = var / mean;
        return scale * detail::sample_unit_gamma(gp, norm);
    }

    const int m = static_cast<int>(std::floor(b));
    const double delta = b - static_cast<double>(m);

    double omega = 0.0;
    if (m > 0) {
        const detail::Pg1Params p1(c);
        for (int s = 0; s < m; ++s) {
            omega += detail::sample_pg1_cached(p1, norm);
        }
    }
    if (delta > 1e-12) {
        omega += detail::sample_pg_fractional(delta, c, norm);
    }
    return omega;
}

template <typename RNG>
inline void sample_pg_batch(double b, double c, double* out, std::size_t n, RNG& rng) {
    if (b < 0.0 || !std::isfinite(b) || !std::isfinite(c)) {
        throw std::invalid_argument("sample_pg_batch requires finite b >= 0 and c");
    }
    if (n == 0) {
        return;
    }
    if (b == 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = 0.0;
        }
        return;
    }

    detail::NormalStream<RNG> norm(rng);

    if (b >= 170.0) {
        const double mean = pg_mean(b, c);
        const double var = pg_variance(b, c);
        if (!(var > 0.0) || !std::isfinite(var)) {
            for (std::size_t i = 0; i < n; ++i) {
                out[i] = mean;
            }
            return;
        }
        const double sd = std::sqrt(var);
        for (std::size_t i = 0; i < n; ++i) {
            double x = 0.0;
            do {
                x = mean + sd * norm.next();
            } while (x <= 0.0);
            out[i] = x;
        }
        return;
    }

    if (b >= 25.0) {
        const double mean = pg_mean(b, c);
        const double var = pg_variance(b, c);
        if (!(var > 0.0) || !std::isfinite(var)) {
            for (std::size_t i = 0; i < n; ++i) {
                out[i] = mean;
            }
            return;
        }
        const detail::GammaParams gp((mean * mean) / var);
        const double scale = var / mean;
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = scale * detail::sample_unit_gamma(gp, norm);
        }
        return;
    }

    const int m = static_cast<int>(std::floor(b));
    const double delta = b - static_cast<double>(m);
    const detail::Pg1Params p1(c);

    if (delta <= 1e-12) {
        for (std::size_t i = 0; i < n; ++i) {
            double omega = 0.0;
            for (int s = 0; s < m; ++s) {
                omega += detail::sample_pg1_cached(p1, norm);
            }
            out[i] = omega;
        }
        return;
    }

    constexpr int TRUNC_TERMS = 20;
    const double a = std::abs(c) / (2.0 * math::PI);
    const double a2 = a * a;
    double inv_denom[TRUNC_TERMS];
    for (int k = 1; k <= TRUNC_TERMS; ++k) {
        const double shift = static_cast<double>(k) - 0.5;
        inv_denom[k - 1] = 1.0 / (shift * shift + a2);
    }

    const double k0 = static_cast<double>(TRUNC_TERMS);
    const double ratio = a / k0;
    double tail_inv1 = 0.0;
    double tail_inv2 = 0.0;
    if (ratio < 1e-2) {
        const double u = ratio * ratio;
        tail_inv1 = (1.0 - u / 3.0 + (u * u) / 5.0 - (u * u * u) / 7.0) / k0;
        tail_inv2 = (1.0 / 3.0 - 0.4 * u + (3.0 / 7.0) * u * u - (4.0 / 9.0) * u * u * u)
                    / (k0 * k0 * k0);
    } else {
        const double atan_term = std::atan(ratio);
        tail_inv1 = atan_term / a;
        tail_inv2 = 0.5 * (atan_term / (a * a2) - k0 / (a2 * (k0 * k0 + a2)));
    }
    const double k0_sq_plus_a2 = k0 * k0 + a2;
    tail_inv1 -= k0 / (12.0 * k0_sq_plus_a2 * k0_sq_plus_a2);

    const double tail_mean = delta * tail_inv1;
    const double tail_var = delta * tail_inv2;
    const bool has_tail = (tail_mean > 0.0 && tail_var > 0.0);
    const detail::GammaParams frac_gp(delta);
    const detail::GammaParams tail_gp(has_tail ? ((tail_mean * tail_mean) / tail_var) : 1.0);
    const double tail_scale = has_tail ? (tail_var / tail_mean) : 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        double omega = 0.0;
        for (int s = 0; s < m; ++s) {
            omega += detail::sample_pg1_cached(p1, norm);
        }
        double frac_sum = 0.0;
        for (int k = 0; k < TRUNC_TERMS; ++k) {
            frac_sum += detail::sample_unit_gamma(frac_gp, norm) * inv_denom[k];
        }
        if (has_tail) {
            frac_sum += tail_scale * detail::sample_unit_gamma(tail_gp, norm);
        }
        out[i] = omega + frac_sum / math::TWO_PI_SQ;
    }
}

}  // namespace cdbn::distributions