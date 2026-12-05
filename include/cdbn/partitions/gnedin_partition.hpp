#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "cdbn/math/numerics.hpp"

namespace cdbn::partitions {

/**
 * @brief Bookkeeping descriptor returned when removing a node from GnedinPartition.
 * If cluster_removed is true and swapped_from != old_cluster, the cluster formerly at
 * index swapped_from was moved into index old_cluster to preserve contiguous 0..K-1 labels.
 */
struct RemoveResult {
    int old_cluster = -1;
    bool cluster_removed = false;
    int swapped_from = -1;
};

/**
 * @brief Random partition Pi = {B_0, ..., B_{K-1}} of [N] = {0, ..., N-1} governed by
 * the Gnedin process prior (sigma = -1) with hyperparameter gamma in (0, 1)
 * (Section 2.4.2.2, Eqs. 2.8-2.10, and Section 3.1.2).
 *
 * Maintains active cluster labels contiguously in {0, ..., K-1} alongside cluster
 * membership lists for O(1) cluster lookups and fast Neal Algorithm 8 / RGSM updates.
 */
class GnedinPartition {
public:
    explicit GnedinPartition(int n_nodes, double gamma = 0.5)
        : N_(n_nodes), gamma_(gamma), z_(n_nodes, 0), clusters_(1) {
        if (N_ < 2) {
            throw std::invalid_argument("GnedinPartition requires N >= 2");
        }
        validate_gamma(gamma_);
        clusters_[0].resize(N_);
        std::iota(clusters_[0].begin(), clusters_[0].end(), 0);
    }

    GnedinPartition(int n_nodes, double gamma, const std::vector<int>& raw_assignments)
        : N_(n_nodes), gamma_(gamma), z_(n_nodes, 0) {
        if (N_ < 2) {
            throw std::invalid_argument("GnedinPartition requires N >= 2");
        }
        validate_gamma(gamma_);
        set_assignments(raw_assignments);
    }

    /**
     * @brief Draws an exact sample Pi ~ Gnedin(gamma) sequentially via the predictive
     * allocation rules in Eq. (2.9).
     */
    template <typename RNG>
    static GnedinPartition sample_prior(int n_nodes, double gamma, RNG& rng) {
        if (n_nodes < 2) {
            throw std::invalid_argument("sample_prior requires N >= 2");
        }
        validate_gamma(gamma);

        std::vector<int> assignments(n_nodes, 0);
        std::vector<int> sizes = {1};
        int k_curr = 1;
        std::uniform_real_distribution<double> unif(0.0, 1.0);

        for (int n = 1; n < n_nodes; ++n) {
            // Predictive weights for step n + 1 given n already seated nodes (Eq. 2.9)
            const double total_weight = static_cast<double>(n) * (static_cast<double>(n) + gamma);
            const double new_weight = static_cast<double>(k_curr) * (static_cast<double>(k_curr) - gamma);
            const double draw = unif(rng) * total_weight;

            if (draw < new_weight) {
                assignments[n] = k_curr;
                sizes.push_back(1);
                ++k_curr;
            } else {
                const double exist_factor = static_cast<double>(n - k_curr) + gamma;
                double cum = new_weight;
                int chosen = k_curr - 1;
                for (int g = 0; g < k_curr - 1; ++g) {
                    cum += static_cast<double>(sizes[g] + 1) * exist_factor;
                    if (draw <= cum) {
                        chosen = g;
                        break;
                    }
                }
                assignments[n] = chosen;
                sizes[chosen] += 1;
            }
        }
        return GnedinPartition(n_nodes, gamma, assignments);
    }

    int N() const noexcept { return N_; }
    int K() const noexcept { return static_cast<int>(clusters_.size()); }
    double gamma() const noexcept { return gamma_; }

    void set_gamma(double gamma) {
        validate_gamma(gamma);
        gamma_ = gamma;
    }

    int assignment(int i) const noexcept { return z_[i]; }
    const std::vector<int>& assignments() const noexcept { return z_; }

    int cluster_size(int g) const noexcept {
        return static_cast<int>(clusters_[g].size());
    }

    const std::vector<int>& cluster_members(int g) const noexcept {
        return clusters_[g];
    }

    std::vector<int> cluster_sizes() const {
        std::vector<int> sizes(clusters_.size());
        for (std::size_t g = 0; g < clusters_.size(); ++g) {
            sizes[g] = static_cast<int>(clusters_[g].size());
        }
        return sizes;
    }

    /**
     * @brief Canonicalizes arbitrary integer labels into contiguous cluster indices 0..K-1.
     */
    void set_assignments(const std::vector<int>& raw_assignments) {
        if (static_cast<int>(raw_assignments.size()) != N_) {
            throw std::invalid_argument("Assignment vector length must equal N");
        }
        std::unordered_map<int, int> label_map;
        clusters_.clear();
        for (int i = 0; i < N_; ++i) {
            const int raw = raw_assignments[i];
            auto it = label_map.find(raw);
            if (it == label_map.end()) {
                const int new_id = static_cast<int>(clusters_.size());
                label_map.emplace(raw, new_id);
                clusters_.emplace_back(1, i);
                z_[i] = new_id;
            } else {
                z_[i] = it->second;
                clusters_[it->second].push_back(i);
            }
        }
    }

    /**
     * @brief Temporarily removes node i from its current cluster (setting z_[i] = -1)
     * in preparation for Neal's Algorithm 8 reallocation.
     */
    RemoveResult remove_node(int i) {
        const int g_old = z_[i];
        if (g_old < 0 || g_old >= K()) {
            throw std::logic_error("Cannot remove node that is not currently assigned");
        }

        auto& members = clusters_[g_old];
        auto it = std::find(members.begin(), members.end(), i);
        if (it != members.end()) {
            *it = members.back();
            members.pop_back();
        }
        z_[i] = -1;

        RemoveResult res;
        res.old_cluster = g_old;

        if (members.empty()) {
            const int last_k = K() - 1;
            res.cluster_removed = true;
            res.swapped_from = last_k;
            if (g_old != last_k) {
                clusters_[g_old] = std::move(clusters_[last_k]);
                for (int m : clusters_[g_old]) {
                    z_[m] = g_old;
                }
            }
            clusters_.pop_back();
        }
        return res;
    }

    /**
     * @brief Assigns a previously removed node (z_[i] == -1) to existing cluster
     * target_k in {0, ..., K-1} or opens a new cluster at target_k == K.
     * @return true if a new cluster was created.
     */
    bool assign_node(int i, int target_k) {
        if (z_[i] != -1) {
            throw std::logic_error("Node must be removed before calling assign_node");
        }
        const int k_curr = K();
        if (target_k < 0 || target_k > k_curr) {
            throw std::out_of_range("target_k out of valid range [0, K]");
        }
        if (target_k == k_curr) {
            clusters_.emplace_back(1, i);
            z_[i] = k_curr;
            return true;
        }
        clusters_[target_k].push_back(i);
        z_[i] = target_k;
        return false;
    }

    /**
     * @brief Evaluates log p_GN(n_1, ..., n_K) for arbitrary cluster sizes (Eq. 2.8):
     * log[(K-1)! * (1-gamma)_{K-1} * (gamma)_{N-K} / ((N-1)! * (1+gamma)_{N-1}) * prod n_g!].
     */
    static double log_eppf_from_sizes(int N, const std::vector<int>& sizes, double gamma) {
        validate_gamma(gamma);
        const int K_val = static_cast<int>(sizes.size());
        if (K_val < 1 || K_val > N) {
            throw std::invalid_argument("Invalid number of clusters K for Gnedin EPPF");
        }

        double log_prob = math::log_factorial(K_val - 1)
                          + math::log_rising_factorial(1.0 - gamma, K_val - 1)
                          + math::log_rising_factorial(gamma, N - K_val)
                          - math::log_factorial(N - 1)
                          - math::log_rising_factorial(1.0 + gamma, N - 1);

        int total_nodes = 0;
        for (int n_g : sizes) {
            if (n_g <= 0) {
                throw std::invalid_argument("Cluster sizes must be strictly positive");
            }
            log_prob += math::log_factorial(n_g);
            total_nodes += n_g;
        }
        if (total_nodes != N) {
            throw std::invalid_argument("Sum of cluster sizes must equal N");
        }
        return log_prob;
    }

    /**
     * @brief Exact log-EPPF of the current partition under Gnedin(gamma) (Eq. 2.8).
     */
    double log_eppf() const {
        return log_eppf_from_sizes(N_, cluster_sizes(), gamma_);
    }

    /**
     * @brief Closed-form prior expected number of clusters E[K] = N! / (1 + gamma)_{N-1}
     * (Eq. 2.10).
     */
    double prior_expected_clusters() const {
        return std::exp(math::log_factorial(N_) - math::log_rising_factorial(1.0 + gamma_, N_ - 1));
    }

    /**
     * @brief Unnormalized log prior weights log w_k^{(-i)} for Neal's Algorithm 8
     * after node i has already been removed (Eqs. 2.9 and 3.15):
     *   - k in {0, ..., K^{(-i)} - 1}: log((n_k^{(-i)} + 1) * (N - 1 - K^{(-i)} + gamma))
     *   - k in {K^{(-i)}, ..., K^{(-i)} + m_aux - 1}: log(K^{(-i)} * (K^{(-i)} - gamma) / m_aux).
     */
    std::vector<double> neal8_log_prior_weights(int m_aux) const {
        if (m_aux < 1) {
            throw std::invalid_argument("neal8_log_prior_weights requires m_aux >= 1");
        }
        const int k_rem = K();
        const int n_rem = N_ - 1;
        std::vector<double> log_w(k_rem + m_aux);

        const double log_exist_factor = std::log(static_cast<double>(n_rem - k_rem) + gamma_);
        for (int k = 0; k < k_rem; ++k) {
            log_w[k] = std::log(static_cast<double>(clusters_[k].size() + 1)) + log_exist_factor;
        }

        const double log_new_weight = std::log(static_cast<double>(k_rem))
                                      + std::log(static_cast<double>(k_rem) - gamma_)
                                      - std::log(static_cast<double>(m_aux));
        for (int m = 0; m < m_aux; ++m) {
            log_w[k_rem + m] = log_new_weight;
        }
        return log_w;
    }

private:
    static void validate_gamma(double gamma) {
        if (!(gamma > 0.0 && gamma < 1.0) || !std::isfinite(gamma)) {
            throw std::invalid_argument("Gnedin hyperparameter gamma must lie strictly in (0, 1)");
        }
    }

    int N_;
    double gamma_;
    std::vector<int> z_;
    std::vector<std::vector<int>> clusters_;
};

/**
 * @brief Shannon entropy H(pi) = -sum_{r=1}^K (n_r / N) * log(n_r / N) in nats (Eq. 2.12).
 */
inline double entropy(const GnedinPartition& pi) {
    const double inv_N = 1.0 / static_cast<double>(pi.N());
    double h = 0.0;
    for (int g = 0; g < pi.K(); ++g) {
        h -= math::xlogx(static_cast<double>(pi.cluster_size(g)) * inv_N);
    }
    return h;
}

/**
 * @brief Exact Variation of Information distance d_VI(pi_a, pi_b) in nats (Eqs. 2.12-2.13):
 * d_VI(pi_a, pi_b) = H(pi_a) + H(pi_b) - 2 * I(pi_a, pi_b)
 *                  = (1 / N) * (sum_r n_r log n_r + sum_s n'_s log n'_s - 2 sum_{r,s} n_{r,s} log n_{r,s}).
 */
inline double variation_of_information(const GnedinPartition& pi_a, const GnedinPartition& pi_b) {
    const int N = pi_a.N();
    if (pi_b.N() != N) {
        throw std::invalid_argument("variation_of_information requires partitions of the same size N");
    }

    const int K_a = pi_a.K();
    const int K_b = pi_b.K();
    std::vector<int> overlap(static_cast<std::size_t>(K_a) * K_b, 0);

    for (int i = 0; i < N; ++i) {
        const int r = pi_a.assignment(i);
        const int s = pi_b.assignment(i);
        overlap[static_cast<std::size_t>(r) * K_b + s] += 1;
    }

    double sum_nlogn_a = 0.0;
    for (int r = 0; r < K_a; ++r) {
        sum_nlogn_a += math::xlogx(static_cast<double>(pi_a.cluster_size(r)));
    }

    double sum_nlogn_b = 0.0;
    for (int s = 0; s < K_b; ++s) {
        sum_nlogn_b += math::xlogx(static_cast<double>(pi_b.cluster_size(s)));
    }

    double sum_nlogn_ab = 0.0;
    for (int count : overlap) {
        if (count > 0) {
            sum_nlogn_ab += math::xlogx(static_cast<double>(count));
        }
    }

    const double dist = (sum_nlogn_a + sum_nlogn_b - 2.0 * sum_nlogn_ab) / static_cast<double>(N);
    return std::max(0.0, dist);
}

/**
 * @brief Reduced contingency table between a partition with node i removed (size N - 1)
 * and a reference partition pi_ref (size N), enabling O(1) incremental Variation of
 * Information updates during Neal's Algorithm 8 sweeps (Section 4.3).
 */
struct ReducedContingencyTable {
    int N = 0;
    int K_rem = 0;
    int K_ref = 0;
    std::vector<int> sizes_rem;
    std::vector<int> counts;  // K_rem x K_ref row-major

    ReducedContingencyTable(const GnedinPartition& pi_full,
                            const GnedinPartition& pi_ref,
                            int removed_node)
        : N(pi_full.N()),
          K_rem(pi_full.K()),
          K_ref(pi_ref.K()),
          sizes_rem(pi_full.cluster_sizes()),
          counts(static_cast<std::size_t>(K_rem) * K_ref, 0) {
        if (pi_ref.N() != N) {
            throw std::invalid_argument("ReducedContingencyTable requires equal N");
        }
        for (int m = 0; m < N; ++m) {
            if (m == removed_node) {
                continue;
            }
            const int r = pi_full.assignment(m);
            const int s = pi_ref.assignment(m);
            counts[static_cast<std::size_t>(r) * K_ref + s] += 1;
        }
        const int r_rem = pi_full.assignment(removed_node);
        if (r_rem >= 0 && r_rem < K_rem) {
            sizes_rem[r_rem] -= 1;
        }
    }

    /**
     * @brief Exact change d_VI(pi^{(k)}, pi_ref) - d_VI(pi^{(new)}, pi_ref) (in nats)
     * when placing removed_node (with reference label s_ref = pi_ref.assignment(removed_node))
     * into candidate cluster k in {0, ..., K_rem - 1}, relative to opening a new singleton
     * cluster (k >= K_rem, where the incremental shift is 0).
     */
    double delta_vi_relative_to_new(int candidate_k, int s_ref) const noexcept {
        if (candidate_k < 0 || candidate_k >= K_rem) {
            return 0.0;
        }
        const double n_k = static_cast<double>(sizes_rem[candidate_k]);
        const double n_ks = static_cast<double>(
            counts[static_cast<std::size_t>(candidate_k) * K_ref + s_ref]);

        const double delta_marginal = math::xlogx(n_k + 1.0) - math::xlogx(n_k);
        const double delta_joint = math::xlogx(n_ks + 1.0) - math::xlogx(n_ks);
        return (delta_marginal - 2.0 * delta_joint) / static_cast<double>(N);
    }
};

/**
 * @brief Scale-invariant cross-layer CPP strength parameter psi_L = c_L * N / (2 * (L - 1) * log N)
 * (Section 2.4.3.1, Eq. 2.17). Returns 0 when L <= 1 or c_L <= 0.
 */
inline double calibrate_psi_layer(int N, int L, double c_L) {
    if (N < 2) {
        throw std::invalid_argument("calibrate_psi_layer requires N >= 2");
    }
    if (c_L < 0.0 || !std::isfinite(c_L)) {
        throw std::invalid_argument("calibrate_psi_layer requires finite c_L >= 0");
    }
    if (L <= 1 || c_L == 0.0) {
        return 0.0;
    }
    return (c_L * static_cast<double>(N)) / (2.0 * static_cast<double>(L - 1) * std::log(static_cast<double>(N)));
}

/**
 * @brief Scale-invariant temporal CPP strength parameter psi_T = c_T * N / (2 * log N)
 * (Section 2.4.3.1, Eq. 2.17). Returns 0 when c_T <= 0.
 */
inline double calibrate_psi_time(int N, double c_T) {
    if (N < 2) {
        throw std::invalid_argument("calibrate_psi_time requires N >= 2");
    }
    if (c_T < 0.0 || !std::isfinite(c_T)) {
        throw std::invalid_argument("calibrate_psi_time requires finite c_T >= 0");
    }
    if (c_T == 0.0) {
        return 0.0;
    }
    return (c_T * static_cast<double>(N)) / (2.0 * std::log(static_cast<double>(N)));
}

}  // namespace cdbn::partitions