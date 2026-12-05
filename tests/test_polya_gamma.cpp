#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "cdbn/distributions/polya_gamma.hpp"

namespace {

// Transformada de Laplace exacta E[exp(-t * omega)] estable para cualquier c y t > 0
double exact_pg_laplace(double b, double c, double t) {
    const double z = 0.5 * std::abs(c);
    const double u = std::sqrt(z * z + 0.5 * t);
    const double log_cosh_z = z + std::log1p(std::exp(-2.0 * z)) - std::log(2.0);
    const double log_cosh_u = u + std::log1p(std::exp(-2.0 * u)) - std::log(2.0);
    return std::exp(b * (log_cosh_z - log_cosh_u));
}

void test_moments_and_laplace(double b, double c, int n_samples, std::mt19937_64& rng) {
    double sum = 0.0;
    double sum_sq = 0.0;
    double sum_lap1 = 0.0;
    double sum_lap2 = 0.0;
    const double t1 = 0.5;
    const double t2 = 3.0;

    for (int i = 0; i < n_samples; ++i) {
        const double w = cdbn::distributions::sample_pg(b, c, rng);
        assert(std::isfinite(w) && w > 0.0);
        sum += w;
        sum_sq += w * w;
        sum_lap1 += std::exp(-t1 * w);
        sum_lap2 += std::exp(-t2 * w);
    }

    const double emp_mean = sum / n_samples;
    const double emp_var = (sum_sq - n_samples * emp_mean * emp_mean) / (n_samples - 1);
    const double th_mean = cdbn::distributions::pg_mean(b, c);
    const double th_var = cdbn::distributions::pg_variance(b, c);

    // Tolerancia de 4.5 errores estándar de Monte Carlo para la media
    const double mc_se = std::sqrt(th_var / n_samples);
    const double mean_err = std::abs(emp_mean - th_mean);
    const double var_rel_err = std::abs(emp_var - th_var) / th_var;

    const double lap1_err = std::abs(sum_lap1 / n_samples - exact_pg_laplace(b, c, t1));
    const double lap2_err = std::abs(sum_lap2 / n_samples - exact_pg_laplace(b, c, t2));

    std::cout << std::fixed << std::setprecision(5)
              << "PG(" << std::setw(6) << b << ", " << std::setw(6) << c << ") | "
              << "mean: " << emp_mean << " (th: " << th_mean << ") | "
              << "var_rel_err: " << var_rel_err << " | "
              << "lap_err: " << std::max(lap1_err, lap2_err) << "\n";

    assert(mean_err < 4.5 * mc_se);
    assert(var_rel_err < 0.025);
    assert(lap1_err < 0.005);
    assert(lap2_err < 0.005);
}

void test_edge_cases(std::mt19937_64& rng) {
    // b = 0 debe retornar exactamente 0
    assert(cdbn::distributions::sample_pg(0.0, 1.5, rng) == 0.0);

    // Valores extremos de |c| no deben producir NaN, Inf ni bloqueos
    for (double c_ext : {-2000.0, -50.0, 0.0, 1e-9, 50.0, 2000.0}) {
        const double w1 = cdbn::distributions::sample_pg(1.0, c_ext, rng);
        const double w2 = cdbn::distributions::sample_pg(2.4, c_ext, rng);
        const double w3 = cdbn::distributions::sample_pg(50.0, c_ext, rng);
        assert(std::isfinite(w1) && w1 >= 0.0);
        assert(std::isfinite(w2) && w2 >= 0.0);
        assert(std::isfinite(w3) && w3 >= 0.0);
    }

    // Entradas inválidas deben lanzar excepción
    bool threw = false;
    try {
        (void)cdbn::distributions::sample_pg(-1.0, 0.0, rng);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    std::mt19937_64 rng(2026);
    constexpr int N = 200000;

    test_edge_cases(rng);

    // Regímenes: exacto (b=1), fraccionario puro (b<1), mixto (m + delta),
    // frontera b=24.99 vs b=25.00, y asintótico (b=250)
    const std::vector<std::pair<double, double>> cases = {
        {1.0,   0.0},
        {1.0,   1e-7},
        {1.0,   2.5},
        {0.35,  0.0},
        {0.35,  1.8},
        {4.7,  -1.2},
        {24.99, 0.9},
        {25.00, 0.9},
        {250.0, 3.0}
    };

    for (const auto& [b, c] : cases) {
        test_moments_and_laplace(b, c, N, rng);
    }

    std::cout << "TODAS LAS PRUEBAS PASARON CORRECTAMENTE.\n";
    return 0;
}