#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/distributions/crt.hpp"
#include "cdbn/distributions/polya_gamma.hpp"
#include "cdbn/inference/augmentation.hpp"
#include "cdbn/inference/partition_moves.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/block_effect.hpp"
#include "cdbn/predictors/degree_effect.hpp"

namespace py = pybind11;

namespace {

using Int64Array = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

template <typename T>
py::array_t<T> vector_to_numpy_1d(const std::vector<T>& vec) {
    py::array_t<T> arr(static_cast<py::ssize_t>(vec.size()));
    if (!vec.empty()) {
        std::memcpy(arr.mutable_data(), vec.data(), vec.size() * sizeof(T));
    }
    return arr;
}

template <typename T>
py::array_t<T> vector_to_numpy_2d(const std::vector<T>& vec, py::ssize_t rows, py::ssize_t cols) {
    py::array_t<T> arr({rows, cols});
    if (!vec.empty()) {
        std::memcpy(arr.mutable_data(), vec.data(), vec.size() * sizeof(T));
    }
    return arr;
}

cdbn::data::NetworkTensor tensor_from_numpy(const Int64Array& arr) {
    if (arr.ndim() == 2) {
        if (arr.shape(0) != arr.shape(1)) {
            throw std::invalid_argument("2D adjacency matrix must be square (N, N)");
        }
        const int N = static_cast<int>(arr.shape(0));
        std::vector<int64_t> buf(arr.data(), arr.data() + arr.size());
        return cdbn::data::NetworkTensor::from_2d_static(N, std::move(buf));
    }
    if (arr.ndim() == 4) {
        if (arr.shape(0) != arr.shape(1)) {
            throw std::invalid_argument("4D count tensor must have shape (N, N, L, T)");
        }
        const int N = static_cast<int>(arr.shape(0));
        const int L = static_cast<int>(arr.shape(2));
        const int T = static_cast<int>(arr.shape(3));
        std::vector<int64_t> buf(arr.data(), arr.data() + arr.size());
        return cdbn::data::NetworkTensor(N, L, T, std::move(buf));
    }
    throw std::invalid_argument(
        "Expected a 2D array (N, N) or 4D array (N, N, L, T); "
        "for 3D tensors use NetworkTensor.from_multilayer or NetworkTensor.from_dynamic");
}

py::array_t<double> sample_pg_batch(double b, double c, std::size_t n, std::uint64_t seed) {
    py::array_t<double> result(static_cast<py::ssize_t>(n));
    double* ptr = result.mutable_data();
    std::mt19937_64 rng(seed);
    for (std::size_t i = 0; i < n; ++i) {
        ptr[i] = cdbn::distributions::sample_pg(b, c, rng);
    }
    return result;
}

py::array_t<int64_t> sample_crt_batch(int64_t m, double r, std::size_t n, std::uint64_t seed) {
    py::array_t<int64_t> result(static_cast<py::ssize_t>(n));
    int64_t* ptr = result.mutable_data();
    std::mt19937_64 rng(seed);
    for (std::size_t i = 0; i < n; ++i) {
        ptr[i] = cdbn::distributions::sample_crt(m, r, rng);
    }
    return result;
}

double variation_of_information_from_labels(const std::vector<int>& labels_a,
                                            const std::vector<int>& labels_b) {
    if (labels_a.size() != labels_b.size() || labels_a.size() < 2) {
        throw std::invalid_argument("Label vectors must have equal length N >= 2");
    }
    const int N = static_cast<int>(labels_a.size());
    cdbn::partitions::GnedinPartition pi_a(N, 0.5, labels_a);
    cdbn::partitions::GnedinPartition pi_b(N, 0.5, labels_b);
    return cdbn::partitions::variation_of_information(pi_a, pi_b);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core bindings for countdynamicblocknetworks";

    // -------------------------------------------------------------------------
    // Auxiliary distributions (PG & CRT)
    // -------------------------------------------------------------------------
    m.def("sample_pg_batch",
          &sample_pg_batch,
          py::arg("b"),
          py::arg("c"),
          py::arg("n"),
          py::arg("seed") = 42,
          "Draw n independent samples from PG(b, c).");

    m.def("sample_crt_batch",
          &sample_crt_batch,
          py::arg("m"),
          py::arg("r"),
          py::arg("n"),
          py::arg("seed") = 42,
          "Draw n independent samples from CRT(m, r).");

    // -------------------------------------------------------------------------
    // Partition metrics and scale-invariant CPP calibration (Chapters 2 & 4)
    // -------------------------------------------------------------------------
    m.def("variation_of_information",
          &variation_of_information_from_labels,
          py::arg("labels_a"),
          py::arg("labels_b"),
          "Compute Variation of Information distance d_VI(pi_a, pi_b) in nats.");

    m.def("calibrate_psi_layer",
          &cdbn::partitions::calibrate_psi_layer,
          py::arg("N"),
          py::arg("L"),
          py::arg("c_L") = 1.0,
          "Compute scale-invariant cross-layer CPP strength psi_L = c_L * N / (2 * (L - 1) * log N).");

    m.def("calibrate_psi_time",
          &cdbn::partitions::calibrate_psi_time,
          py::arg("N"),
          py::arg("c_T") = 1.0,
          "Compute scale-invariant temporal CPP strength psi_T = c_T * N / (2 * log N).");

    // -------------------------------------------------------------------------
    // Fourth-order relational count tensor Y and marginal projections
    // -------------------------------------------------------------------------
    py::class_<cdbn::data::NetworkTensor>(m, "NetworkTensor")
        .def(py::init([](const Int64Array& arr) { return tensor_from_numpy(arr); }),
             py::arg("counts"),
             "Construct a NetworkTensor from a 2D (N, N) or 4D (N, N, L, T) integer NumPy array.")
        .def_static(
            "from_multilayer",
            [](const Int64Array& arr) {
                if (arr.ndim() != 3 || arr.shape(0) != arr.shape(1)) {
                    throw std::invalid_argument("from_multilayer expects shape (N, N, L)");
                }
                const int N = static_cast<int>(arr.shape(0));
                const int L = static_cast<int>(arr.shape(2));
                std::vector<int64_t> buf(arr.data(), arr.data() + arr.size());
                return cdbn::data::NetworkTensor::from_3d_multilayer(N, L, std::move(buf));
            },
            py::arg("counts"),
            "Construct a time-aggregated multilayer tensor Y^{{I,J,L}} from shape (N, N, L).")
        .def_static(
            "from_dynamic",
            [](const Int64Array& arr) {
                if (arr.ndim() != 3 || arr.shape(0) != arr.shape(1)) {
                    throw std::invalid_argument("from_dynamic expects shape (N, N, T)");
                }
                const int N = static_cast<int>(arr.shape(0));
                const int T = static_cast<int>(arr.shape(2));
                std::vector<int64_t> buf(arr.data(), arr.data() + arr.size());
                return cdbn::data::NetworkTensor::from_3d_dynamic(N, T, std::move(buf));
            },
            py::arg("counts"),
            "Construct a layer-aggregated dynamic tensor Y^{{I,J,T}} from shape (N, N, T).")
        .def_property_readonly("N", &cdbn::data::NetworkTensor::N)
        .def_property_readonly("L", &cdbn::data::NetworkTensor::L)
        .def_property_readonly("T", &cdbn::data::NetworkTensor::T)
        .def("total_events", &cdbn::data::NetworkTensor::total_events)
        .def("directional_asymmetry",
             &cdbn::data::NetworkTensor::directional_asymmetry,
             py::arg("l") = 0,
             py::arg("t") = 0)
        .def("project_IJ", &cdbn::data::NetworkTensor::project_IJ)
        .def("project_IJL", &cdbn::data::NetworkTensor::project_IJL)
        .def("project_IJT", &cdbn::data::NetworkTensor::project_IJT)
        .def(
            "to_numpy",
            [](const cdbn::data::NetworkTensor& self) {
                py::array_t<int64_t> out({self.N(), self.N(), self.L(), self.T()});
                std::memcpy(out.mutable_data(), self.raw_data().data(), self.size() * sizeof(int64_t));
                return out;
            },
            "Return the tensor as a 4D NumPy array of shape (N, N, L, T).")
        .def(
            "to_numpy_2d",
            [](const cdbn::data::NetworkTensor& self) {
                if (self.L() != 1 || self.T() != 1) {
                    throw std::logic_error("to_numpy_2d requires L == 1 and T == 1; call project_IJ() first");
                }
                return vector_to_numpy_2d(self.raw_data(), self.N(), self.N());
            },
            "Return a static (L=1, T=1) tensor as a 2D NumPy array of shape (N, N).");

    // -------------------------------------------------------------------------
    // Chapter 3: Static Negative Binomial DC-SBM MCMC configuration & trace
    // -------------------------------------------------------------------------
    py::class_<cdbn::inference::PartitionMoveConfig>(m, "PartitionMoveConfig")
        .def(py::init([](int m_aux, int n_rgsm_scans, bool do_split_merge) {
                 return cdbn::inference::PartitionMoveConfig{m_aux, n_rgsm_scans, do_split_merge};
             }),
             py::arg("m_aux") = 3,
             py::arg("n_rgsm_scans") = 5,
             py::arg("do_split_merge") = true)
        .def_readwrite("m_aux", &cdbn::inference::PartitionMoveConfig::m_aux)
        .def_readwrite("n_rgsm_scans", &cdbn::inference::PartitionMoveConfig::n_rgsm_scans)
        .def_readwrite("do_split_merge", &cdbn::inference::PartitionMoveConfig::do_split_merge);

    py::class_<cdbn::inference::StaticDCSBMTrace>(m, "StaticDCSBMTrace")
        .def_property_readonly(
            "partitions",
            [](const cdbn::inference::StaticDCSBMTrace& tr) {
                const py::ssize_t n_samples = static_cast<py::ssize_t>(tr.partitions.size());
                const py::ssize_t N = n_samples > 0 ? static_cast<py::ssize_t>(tr.partitions[0].size()) : 0;
                py::array_t<int> out({n_samples, N});
                int* ptr = out.mutable_data();
                for (py::ssize_t s = 0; s < n_samples; ++s) {
                    std::memcpy(ptr + s * N, tr.partitions[s].data(), N * sizeof(int));
                }
                return out;
            },
            "Posterior cluster assignments of shape (n_samples, N).")
        .def_property_readonly(
            "K",
            [](const cdbn::inference::StaticDCSBMTrace& tr) { return vector_to_numpy_1d(tr.K_trace); },
            "Posterior number of active clusters K per sample.")
        .def_property_readonly(
            "a_out",
            [](const cdbn::inference::StaticDCSBMTrace& tr) {
                const py::ssize_t n_samples = static_cast<py::ssize_t>(tr.a_out_trace.size());
                const py::ssize_t N = n_samples > 0 ? static_cast<py::ssize_t>(tr.a_out_trace[0].size()) : 0;
                py::array_t<double> out({n_samples, N});
                double* ptr = out.mutable_data();
                for (py::ssize_t s = 0; s < n_samples; ++s) {
                    std::memcpy(ptr + s * N, tr.a_out_trace[s].data(), N * sizeof(double));
                }
                return out;
            },
            "Posterior out-degree log-propensities of shape (n_samples, N).")
        .def_property_readonly(
            "a_in",
            [](const cdbn::inference::StaticDCSBMTrace& tr) {
                const py::ssize_t n_samples = static_cast<py::ssize_t>(tr.a_in_trace.size());
                const py::ssize_t N = n_samples > 0 ? static_cast<py::ssize_t>(tr.a_in_trace[0].size()) : 0;
                py::array_t<double> out({n_samples, N});
                double* ptr = out.mutable_data();
                for (py::ssize_t s = 0; s < n_samples; ++s) {
                    std::memcpy(ptr + s * N, tr.a_in_trace[s].data(), N * sizeof(double));
                }
                return out;
            },
            "Posterior in-degree log-propensities of shape (n_samples, N).")
        .def_property_readonly(
            "A",
            [](const cdbn::inference::StaticDCSBMTrace& tr) {
                py::list matrices;
                for (std::size_t s = 0; s < tr.A_trace.size(); ++s) {
                    const py::ssize_t k_s = static_cast<py::ssize_t>(tr.K_trace[s]);
                    matrices.append(vector_to_numpy_2d(tr.A_trace[s], k_s, k_s));
                }
                return matrices;
            },
            "List of posterior block log-intensity matrices A^{(s)} of shape (K_s, K_s).")
        .def_property_readonly(
            "r",
            [](const cdbn::inference::StaticDCSBMTrace& tr) { return vector_to_numpy_1d(tr.r_trace); },
            "Posterior Negative Binomial dispersion parameter r per sample.")
        .def_property_readonly(
            "log_lik",
            [](const cdbn::inference::StaticDCSBMTrace& tr) { return vector_to_numpy_1d(tr.log_lik_trace); },
            "Negative Binomial log-likelihood per sample.")
        .def_readonly("rgsm_accepted", &cdbn::inference::StaticDCSBMTrace::rgsm_accepted)
        .def_readonly("rgsm_attempted", &cdbn::inference::StaticDCSBMTrace::rgsm_attempted)
        .def_property_readonly("rgsm_acceptance_rate", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            return tr.rgsm_attempted > 0
                       ? static_cast<double>(tr.rgsm_accepted) / static_cast<double>(tr.rgsm_attempted)
                       : 0.0;
        });

    // -------------------------------------------------------------------------
    // Chapter 3: Static Negative Binomial DC-SBM Sampler
    // -------------------------------------------------------------------------
    py::class_<cdbn::inference::StaticDCSBMSampler>(m, "StaticDCSBMSampler")
        .def(py::init<cdbn::data::NetworkTensor,
                      double,
                      double,
                      double,
                      double,
                      double,
                      double,
                      double,
                      cdbn::inference::PartitionMoveConfig,
                      std::uint64_t>(),
             py::arg("Y_static"),
             py::arg("gamma") = 0.5,
             py::arg("sigma_a") = 1.0,
             py::arg("mu_A") = 0.0,
             py::arg("sigma_A") = 2.0,
             py::arg("a_r") = 1.0,
             py::arg("b_r") = 1.0,
             py::arg("initial_r") = 1.0,
             py::arg("move_cfg") = cdbn::inference::PartitionMoveConfig{},
             py::arg("seed") = 42)
        .def(py::init([](const Int64Array& Y_2d,
                         double gamma,
                         double sigma_a,
                         double mu_A,
                         double sigma_A,
                         double a_r,
                         double b_r,
                         double initial_r,
                         cdbn::inference::PartitionMoveConfig move_cfg,
                         std::uint64_t seed) {
                 cdbn::data::NetworkTensor Y_tensor = tensor_from_numpy(Y_2d);
                 return cdbn::inference::StaticDCSBMSampler(std::move(Y_tensor),
                                                            gamma,
                                                            sigma_a,
                                                            mu_A,
                                                            sigma_A,
                                                            a_r,
                                                            b_r,
                                                            initial_r,
                                                            move_cfg,
                                                            seed);
             }),
             py::arg("Y_2d"),
             py::arg("gamma") = 0.5,
             py::arg("sigma_a") = 1.0,
             py::arg("mu_A") = 0.0,
             py::arg("sigma_A") = 2.0,
             py::arg("a_r") = 1.0,
             py::arg("b_r") = 1.0,
             py::arg("initial_r") = 1.0,
             py::arg("move_cfg") = cdbn::inference::PartitionMoveConfig{},
             py::arg("seed") = 42)
        .def("set_initial_partition",
             &cdbn::inference::StaticDCSBMSampler::set_initial_partition,
             py::arg("assignments"))
        .def("step_continuous_only",
             &cdbn::inference::StaticDCSBMSampler::step_continuous_only,
             py::call_guard<py::gil_scoped_release>(),
             "Update continuous parameters (Omega, A, a_out, a_in, L, r) holding partition fixed.")
        .def("step",
             &cdbn::inference::StaticDCSBMSampler::step,
             py::call_guard<py::gil_scoped_release>(),
             "Execute a single full Gibbs iteration.")
        .def("run",
             &cdbn::inference::StaticDCSBMSampler::run,
             py::arg("n_samples"),
             py::arg("burn_in") = 1000,
             py::arg("thin") = 1,
             py::call_guard<py::gil_scoped_release>(),
             "Run MCMC for burn_in + n_samples * thin iterations and return StaticDCSBMTrace.")
        .def_property_readonly("K", [](const cdbn::inference::StaticDCSBMSampler& self) {
            return self.partition().K();
        })
        .def_property_readonly("partition", [](const cdbn::inference::StaticDCSBMSampler& self) {
            return vector_to_numpy_1d(self.partition().assignments());
        })
        .def_property_readonly("a_out", [](const cdbn::inference::StaticDCSBMSampler& self) {
            return vector_to_numpy_1d(self.degrees().raw_out());
        })
        .def_property_readonly("a_in", [](const cdbn::inference::StaticDCSBMSampler& self) {
            return vector_to_numpy_1d(self.degrees().raw_in());
        })
        .def_property_readonly("A", [](const cdbn::inference::StaticDCSBMSampler& self) {
            const py::ssize_t K = static_cast<py::ssize_t>(self.blocks().K());
            return vector_to_numpy_2d(self.blocks().raw_matrix(), K, K);
        })
        .def_property_readonly("r", [](const cdbn::inference::StaticDCSBMSampler& self) {
            return self.state().r();
        })
        .def("recover_multiplicative_parameters", [](const cdbn::inference::StaticDCSBMSampler& self) {
            const auto mult = self.blocks().recover_multiplicative_parameters(
                self.partition(), self.degrees(), self.state().r(), 0);
            py::dict d;
            d["K"] = mult.K;
            d["kappa_out"] = vector_to_numpy_1d(mult.kappa_out);
            d["kappa_in"] = vector_to_numpy_1d(mult.kappa_in);
            d["theta"] = vector_to_numpy_2d(mult.theta, mult.K, mult.K);
            return d;
        });
}