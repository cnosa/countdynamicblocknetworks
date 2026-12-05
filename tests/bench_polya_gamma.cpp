#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include "cdbn/distributions/polya_gamma.hpp"

int main() {
    std::mt19937_64 rng(2026);
    constexpr int N = 1'000'000;

    // Warm-up para estabilizar caché y frecuencias de CPU
    volatile double sink = 0.0;
    for (int i = 0; i < 100'000; ++i) {
        sink += cdbn::distributions::sample_pg(1.0, 0.5, rng);
    }

    const std::vector<std::pair<double, double>> cases = {
        {0.4,   0.0},   // Fraccionario puro (200 Gammas + cola)
        {1.0,   1.5},   // Exacto Devroye (b = 1)
        {3.7,  -2.1},   // Mixto (3 Devroye + fraccionario)
        {24.9,  0.5},   // Peor caso exacto (24 Devroye + fraccionario)
        {25.1,  0.5},   // Aproximación Gamma O(1)
        {500.0, 2.0}    // Díada de alto conteo O(1)
    };

    std::cout << std::left
              << std::setw(8) << "b"
              << std::setw(8) << "c"
              << std::setw(14) << "Total (ms)"
              << std::setw(16) << "ns / muestra"
              << "M muestras/s\n";
    std::cout << std::string(60, '-') << "\n";

    for (const auto& [b, c] : cases) {
        double acc = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
            acc += cdbn::distributions::sample_pg(b, c, rng);
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink += acc;

        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ns_per_sample = (ms * 1e6) / N;
        const double m_per_sec = (N / 1e6) / (ms / 1e3);

        std::cout << std::fixed
                  << std::setw(8) << std::setprecision(1) << b
                  << std::setw(8) << std::setprecision(1) << c
                  << std::setw(14) << std::setprecision(2) << ms
                  << std::setw(16) << std::setprecision(1) << ns_per_sample
                  << std::setprecision(2) << m_per_sec << "\n";
    }

    return 0;
}