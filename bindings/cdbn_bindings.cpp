#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cdbn/data/network_tensor.hpp"
#include "cdbn/distributions/crt.hpp"
#include "cdbn/distributions/polya_gamma.hpp"
#include "cdbn/inference/grid_sbm_sampler.hpp"
#include "cdbn/inference/model_evaluator.hpp"
#include "cdbn/inference/partition_moves.hpp"
#include "cdbn/inference/tensor_regression_sampler.hpp"
#include "cdbn/partitions/gnedin_partition.hpp"
#include "cdbn/predictors/grid_block_effect.hpp"

namespace py = pybind11;

namespace {

py::array_t<double> sample_pg_batch(double b, double c, std::size_t n, std::uint64_t seed) {
    py::array_t<double> result(static_cast<py::ssize_t>(n));
    std::mt19937_64 rng(seed);
    double* ptr = result.mutable_data();
    for (std::size_t i = 0; i < n; ++i) {
        ptr[i] = cdbn::distributions::sample_pg(b, c, rng);
    }
    return result;
}

py::array_t<int64_t> sample_crt_batch(int64_t m, double r, std::size_t n, std::uint64_t seed) {
    py::array_t<int64_t> result(static_cast<py::ssize_t>(n));
    std::mt19937_64 rng(seed);
    int64_t* ptr = result.mutable_data();
    for (std::size_t i = 0; i < n; ++i) {
        ptr[i] = cdbn::distributions::sample_crt(m, r, rng);
    }
    return result;
}

double py_variation_of_information(const std::vector<int>& z1,
                                   const std::vector<int>& z2,
                                   double gamma = 0.5) {
    if (z1.size() != z2.size() || z1.size() < 2) {
        throw std::invalid_argument("Partitions must have the same length N >= 2");
    }
    const int N = static_cast<int>(z1.size());
    cdbn::partitions::GnedinPartition p1(N, gamma, z1);
    cdbn::partitions::GnedinPartition p2(N, gamma, z2);
    return cdbn::partitions::variation_of_information(p1, p2);
}

cdbn::data::NetworkTensor tensor_from_4d_numpy(
    const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& arr) {
    if (arr.ndim() != 4) {
        throw std::invalid_argument("Expected a 4D NumPy array of shape (N, N, L, T)");
    }
    if (arr.shape(0) != arr.shape(1)) {
        throw std::invalid_argument("First two dimensions of Y must match (N, N, L, T)");
    }
    const int N = static_cast<int>(arr.shape(0));
    const int L = static_cast<int>(arr.shape(2));
    const int T = static_cast<int>(arr.shape(3));
    const std::size_t total = static_cast<std::size_t>(N) * N * L * T;
    std::vector<int64_t> buf(arr.data(), arr.data() + total);
    return cdbn::data::NetworkTensor(N, L, T, std::move(buf));
}

py::array_t<double> vec_to_2d_numpy(const std::vector<std::vector<double>>& rows) {
    const py::ssize_t S = static_cast<py::ssize_t>(rows.size());
    const py::ssize_t D = S > 0 ? static_cast<py::ssize_t>(rows[0].size()) : 0;
    py::array_t<double> out({S, D});
    auto buf = out.mutable_unchecked<2>();
    for (py::ssize_t s = 0; s < S; ++s) {
        for (py::ssize_t d = 0; d < D; ++d) {
            buf(s, d) = rows[s][d];
        }
    }
    return out;
}

py::array_t<double> vec_to_3d_numpy(const std::vector<std::vector<double>>& mats,
                                    py::ssize_t d1,
                                    py::ssize_t d2) {
    const py::ssize_t S = static_cast<py::ssize_t>(mats.size());
    py::array_t<double> out({S, d1, d2});
    double* ptr = out.mutable_data();
    const std::size_t stride = static_cast<std::size_t>(d1 * d2);
    for (py::ssize_t s = 0; s < S; ++s) {
        if (mats[s].size() == stride) {
            std::copy(mats[s].begin(), mats[s].end(), ptr + static_cast<std::size_t>(s) * stride);
        } else {
            std::fill_n(ptr + static_cast<std::size_t>(s) * stride, stride, 0.0);
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core bindings for countdynamicblocknetworks (Chapters 2-5)";

    // --- Auxiliary Distributions & Partition Metrics (Chapters 2-3) ---
    m.def("sample_pg_batch", &sample_pg_batch,
          py::arg("b"), py::arg("c"), py::arg("n"), py::arg("seed") = 42,
          "Draw n independent samples from PG(b, c).");

    m.def("sample_crt_batch", &sample_crt_batch,
          py::arg("m"), py::arg("r"), py::arg("n"), py::arg("seed") = 42,
          "Draw n independent samples from CRT(m, r).");

    m.def("variation_of_information", &py_variation_of_information,
          py::arg("z1"), py::arg("z2"), py::arg("gamma") = 0.5,
          "Compute Variation of Information distance d_VI(Pi_1, Pi_2) in nats.");

    m.def("calibrate_psi_layer", &cdbn::partitions::calibrate_psi_layer,
          py::arg("N"), py::arg("L"), py::arg("c_L"),
          "Calibrate cross-layer CPP coupling strength psi_L via Eq. (2.17).");

    m.def("calibrate_psi_time", &cdbn::partitions::calibrate_psi_time,
          py::arg("N"), py::arg("c_T"),
          "Calibrate temporal CPP coupling strength psi_T via Eq. (2.17).");

    m.def("compute_ess", &cdbn::inference::StreamingModelEvaluator::compute_ess,
          py::arg("x"),
          "Compute autocorrelation-based Effective Sample Size (Geyer's initial positive sequence).");

    // --- Model Evaluation Summary (Chapter 5) ---
    py::class_<cdbn::inference::ModelEvaluationSummary>(m, "ModelEvaluationSummary")
        .def_readonly("lppd", &cdbn::inference::ModelEvaluationSummary::lppd)
        .def_readonly("p_waic", &cdbn::inference::ModelEvaluationSummary::p_waic)
        .def_readonly("waic", &cdbn::inference::ModelEvaluationSummary::waic)
        .def_readonly("test_lpd", &cdbn::inference::ModelEvaluationSummary::test_lpd)
        .def_readonly("test_rmse", &cdbn::inference::ModelEvaluationSummary::test_rmse)
        .def_readonly("test_mae", &cdbn::inference::ModelEvaluationSummary::test_mae)
        .def_readonly("n_obs", &cdbn::inference::ModelEvaluationSummary::n_obs)
        .def_readonly("n_test", &cdbn::inference::ModelEvaluationSummary::n_test)
        .def_readonly("n_samples", &cdbn::inference::ModelEvaluationSummary::n_samples);

    // --- 4D Relational Count Tensor (Chapters 2-5) ---
    py::class_<cdbn::data::NetworkTensor>(m, "NetworkTensor")
        .def(py::init([](py::array_t<int64_t, py::array::c_style | py::array::forcecast> arr) {
            return tensor_from_4d_numpy(arr);
        }), py::arg("Y"))
        .def_property_readonly("N", &cdbn::data::NetworkTensor::N)
        .def_property_readonly("L", &cdbn::data::NetworkTensor::L)
        .def_property_readonly("T", &cdbn::data::NetworkTensor::T)
        .def("project_IJ", &cdbn::data::NetworkTensor::project_IJ)
        .def("project_IJL", &cdbn::data::NetworkTensor::project_IJL)
        .def("project_IJT", &cdbn::data::NetworkTensor::project_IJT)
        .def("total_events", &cdbn::data::NetworkTensor::total_events)
        .def("directional_asymmetry", &cdbn::data::NetworkTensor::directional_asymmetry,
             py::arg("l"), py::arg("t"))
        .def("compute_lagged_log_covariates", [](const cdbn::data::NetworkTensor& self) {
            std::vector<double> X = self.compute_lagged_log_covariates();
            py::array_t<double> out({self.N(), self.N(), self.L(), self.T() - 1});
            std::copy(X.begin(), X.end(), out.mutable_data());
            return out;
        })
        .def("to_numpy", [](const cdbn::data::NetworkTensor& self) {
            py::array_t<int64_t> out({self.N(), self.N(), self.L(), self.T()});
            const auto& raw = self.raw_data();
            std::copy(raw.begin(), raw.end(), out.mutable_data());
            return out;
        });

    // --- Chapter 3: Static Negative Binomial DC-SBM ---
    py::class_<cdbn::inference::PartitionMoveConfig>(m, "PartitionMoveConfig")
        .def(py::init<>())
        .def_readwrite("m_aux", &cdbn::inference::PartitionMoveConfig::m_aux)
        .def_readwrite("n_rgsm_scans", &cdbn::inference::PartitionMoveConfig::n_rgsm_scans)
        .def_readwrite("n_cont_substeps", &cdbn::inference::PartitionMoveConfig::n_cont_substeps)
        .def_readwrite("do_split_merge", &cdbn::inference::PartitionMoveConfig::do_split_merge)
        .def_readwrite("fix_partitions", &cdbn::inference::PartitionMoveConfig::fix_partitions);

    py::class_<cdbn::inference::StaticDCSBMTrace>(m, "StaticDCSBMTrace")
        .def_property_readonly("partitions", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.partitions.size());
            const py::ssize_t N = S > 0 ? static_cast<py::ssize_t>(tr.partitions[0].size()) : 0;
            py::array_t<int> out({S, N});
            auto buf = out.mutable_unchecked<2>();
            for (py::ssize_t s = 0; s < S; ++s) {
                for (py::ssize_t i = 0; i < N; ++i) buf(s, i) = tr.partitions[s][i];
            }
            return out;
        })
        .def_property_readonly("K", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            return py::array_t<int>(tr.K_trace.size(), tr.K_trace.data());
        })
        .def_property_readonly("mu0", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            return py::array_t<double>(tr.mu0_trace.size(), tr.mu0_trace.data());
        })
        .def_property_readonly("a_out", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.a_out_trace.size());
            const py::ssize_t N = S > 0 ? static_cast<py::ssize_t>(tr.a_out_trace[0].size()) : 0;
            py::array_t<double> out({S, N});
            auto buf = out.mutable_unchecked<2>();
            for (py::ssize_t s = 0; s < S; ++s) {
                for (py::ssize_t i = 0; i < N; ++i) buf(s, i) = tr.a_out_trace[s][i];
            }
            return out;
        })
        .def_property_readonly("a_in", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.a_in_trace.size());
            const py::ssize_t N = S > 0 ? static_cast<py::ssize_t>(tr.a_in_trace[0].size()) : 0;
            py::array_t<double> out({S, N});
            auto buf = out.mutable_unchecked<2>();
            for (py::ssize_t s = 0; s < S; ++s) {
                for (py::ssize_t i = 0; i < N; ++i) buf(s, i) = tr.a_in_trace[s][i];
            }
            return out;
        })
        .def_property_readonly("A", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            py::list list_A;
            for (std::size_t s = 0; s < tr.A_trace.size(); ++s) {
                const py::ssize_t k = static_cast<py::ssize_t>(tr.K_trace[s]);
                py::array_t<double> mat({k, k});
                std::copy(tr.A_trace[s].begin(), tr.A_trace[s].end(), mat.mutable_data());
                list_A.append(std::move(mat));
            }
            return list_A;
        })
        .def_property_readonly("r", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            return py::array_t<double>(tr.r_trace.size(), tr.r_trace.data());
        })
        .def_property_readonly("log_likelihood", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            return py::array_t<double>(tr.log_lik_trace.size(), tr.log_lik_trace.data());
        })
        .def_readonly("rgsm_accepted", &cdbn::inference::StaticDCSBMTrace::rgsm_accepted)
        .def_readonly("rgsm_attempted", &cdbn::inference::StaticDCSBMTrace::rgsm_attempted)
        .def_property_readonly("rgsm_acceptance_rate", [](const cdbn::inference::StaticDCSBMTrace& tr) {
            return tr.rgsm_attempted > 0
                ? static_cast<double>(tr.rgsm_accepted) / static_cast<double>(tr.rgsm_attempted)
                : 0.0;
        });

    py::class_<cdbn::inference::StaticDCSBMSampler>(m, "StaticDCSBMSampler")
        .def(py::init([](py::array_t<int64_t, py::array::c_style | py::array::forcecast> Y_arr,
                         double gamma, double sigma_a,
                         double m0, double sigma_mu0, double sigma_A,
                         double a_r, double b_r, double initial_r,
                         cdbn::inference::PartitionMoveConfig move_cfg, std::uint64_t seed) {
                 if (Y_arr.ndim() != 2 || Y_arr.shape(0) != Y_arr.shape(1)) {
                     throw std::invalid_argument("Y must be a 2D square matrix (N, N)");
                 }
                 const int N = static_cast<int>(Y_arr.shape(0));
                 std::vector<int64_t> data(Y_arr.data(), Y_arr.data() + static_cast<std::size_t>(N) * N);
                 cdbn::data::NetworkTensor tensor = cdbn::data::NetworkTensor::from_2d_static(N, std::move(data));
                 return new cdbn::inference::StaticDCSBMSampler(
                     tensor, gamma, sigma_a, m0, sigma_mu0, sigma_A, a_r, b_r, initial_r, move_cfg, seed);
             }),
             py::arg("Y"), py::arg("gamma") = 0.5, py::arg("sigma_a") = 1.0,
             py::arg("m0") = 0.0, py::arg("sigma_mu0") = 5.0, py::arg("sigma_A") = 2.0,
             py::arg("a_r") = 1.0, py::arg("b_r") = 1.0, py::arg("initial_r") = 1.0,
             py::arg("move_cfg") = cdbn::inference::PartitionMoveConfig{},
             py::arg("seed") = 42)
        .def_property_readonly("N", &cdbn::inference::StaticDCSBMSampler::N)
        .def_property_readonly("K", &cdbn::inference::StaticDCSBMSampler::K)
        .def_property_readonly("mu0", &cdbn::inference::StaticDCSBMSampler::mu0)
        .def_property_readonly("r", &cdbn::inference::StaticDCSBMSampler::r)
        .def("set_initial_partition", &cdbn::inference::StaticDCSBMSampler::set_initial_partition)
        .def("step_continuous_only", &cdbn::inference::StaticDCSBMSampler::step_continuous_only,
             py::call_guard<py::gil_scoped_release>())
        .def("step", &cdbn::inference::StaticDCSBMSampler::step,
             py::call_guard<py::gil_scoped_release>())
        .def("run", &cdbn::inference::StaticDCSBMSampler::run,
             py::arg("n_samples"), py::arg("burn_in") = 500, py::arg("thin") = 1,
             py::call_guard<py::gil_scoped_release>())
        .def("recover_multiplicative_parameters",
             [](const cdbn::inference::StaticDCSBMSampler& sampler) {
                 auto params = sampler.blocks().recover_multiplicative_parameters(
                     sampler.partition(),
                     sampler.degrees(),
                     sampler.r()
                 );
                 const double exp_mu0 = std::exp(sampler.mu0());
                 for (double& val : params.theta) {
                     val *= exp_mu0;
                 }

                 py::dict result;
                 result["K"] = params.K;
                 result["kappa_out"] = params.kappa_out;
                 result["kappa_in"] = params.kappa_in;
                 result["theta"] = params.theta;
                 return result;
             });

    py::class_<cdbn::inference::ParallelTemperingTrace>(m, "ParallelTemperingTrace")
        .def_readonly("cold_trace", &cdbn::inference::ParallelTemperingTrace::cold_trace)
        .def_property_readonly("betas", [](const cdbn::inference::ParallelTemperingTrace& tr) {
            return py::array_t<double>(tr.betas.size(), tr.betas.data());
        })
        .def_readonly("swap_accepted", &cdbn::inference::ParallelTemperingTrace::swap_accepted)
        .def_readonly("swap_attempted", &cdbn::inference::ParallelTemperingTrace::swap_attempted)
        .def_property_readonly("swap_acceptance_rates", [](const cdbn::inference::ParallelTemperingTrace& tr) {
            std::vector<double> rates(tr.swap_attempted.size(), 0.0);
            for (std::size_t i = 0; i < tr.swap_attempted.size(); ++i) {
                rates[i] = tr.swap_attempted[i] > 0
                    ? static_cast<double>(tr.swap_accepted[i]) / static_cast<double>(tr.swap_attempted[i])
                    : 0.0;
            }
            return py::array_t<double>(rates.size(), rates.data());
        });

    py::class_<cdbn::inference::StaticParallelTemperingSampler>(m, "StaticParallelTemperingSampler")
        .def(py::init([](py::array_t<int64_t, py::array::c_style | py::array::forcecast> Y_arr,
                         int n_chains, double beta_min,
                         double gamma, double sigma_a,
                         double m0, double sigma_mu0, double sigma_A,
                         double a_r, double b_r, double initial_r,
                         cdbn::inference::PartitionMoveConfig move_cfg, std::uint64_t seed) {
                 if (Y_arr.ndim() != 2 || Y_arr.shape(0) != Y_arr.shape(1)) {
                     throw std::invalid_argument("Y must be a 2D square matrix (N, N)");
                 }
                 const int N = static_cast<int>(Y_arr.shape(0));
                 std::vector<int64_t> data(Y_arr.data(), Y_arr.data() + static_cast<std::size_t>(N) * N);
                 cdbn::data::NetworkTensor tensor = cdbn::data::NetworkTensor::from_2d_static(N, std::move(data));
                 return new cdbn::inference::StaticParallelTemperingSampler(
                     tensor, n_chains, beta_min, gamma, sigma_a, m0, sigma_mu0, sigma_A,
                     a_r, b_r, initial_r, move_cfg, seed);
             }),
             py::arg("Y"), py::arg("n_chains") = 6, py::arg("beta_min") = 0.03,
             py::arg("gamma") = 0.5, py::arg("sigma_a") = 1.0,
             py::arg("m0") = 0.0, py::arg("sigma_mu0") = 5.0, py::arg("sigma_A") = 2.0,
             py::arg("a_r") = 1.0, py::arg("b_r") = 1.0, py::arg("initial_r") = 1.0,
             py::arg("move_cfg") = cdbn::inference::PartitionMoveConfig{},
             py::arg("seed") = 42)
        .def_property_readonly("n_chains", &cdbn::inference::StaticParallelTemperingSampler::n_chains)
        .def_property_readonly("betas", [](const cdbn::inference::StaticParallelTemperingSampler& s) {
            const auto& b = s.betas();
            return py::array_t<double>(b.size(), b.data());
        })
        .def("set_initial_partition", &cdbn::inference::StaticParallelTemperingSampler::set_initial_partition)
        .def("set_chain_initial_partition", &cdbn::inference::StaticParallelTemperingSampler::set_chain_initial_partition,
             py::arg("chain_idx"), py::arg("assignments"))
        .def("run", &cdbn::inference::StaticParallelTemperingSampler::run,
             py::arg("n_samples"), py::arg("burn_in") = 1000, py::arg("thin") = 1, py::arg("swap_every") = 5,
             py::call_guard<py::gil_scoped_release>());

    // --- Chapter 4 & Section 5.3: Multilayer, Dynamic & 4D Grid DC-SBM ---
    py::enum_<cdbn::predictors::PartitionIndexingMode>(m, "PartitionIndexingMode")
        .value("Shared", cdbn::predictors::PartitionIndexingMode::Shared)
        .value("PerLayer", cdbn::predictors::PartitionIndexingMode::PerLayer)
        .value("PerTime", cdbn::predictors::PartitionIndexingMode::PerTime)
        .value("PerLayerTime", cdbn::predictors::PartitionIndexingMode::PerLayerTime)
        .export_values();

    py::class_<cdbn::inference::GridDCSBMTrace>(m, "GridDCSBMTrace")
        .def_property_readonly("partitions", [](const cdbn::inference::GridDCSBMTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.partitions.size());
            const py::ssize_t P = S > 0 ? static_cast<py::ssize_t>(tr.partitions[0].size()) : 0;
            const py::ssize_t N = (S > 0 && P > 0) ? static_cast<py::ssize_t>(tr.partitions[0][0].size()) : 0;
            py::array_t<int> out({S, P, N});
            auto buf = out.mutable_unchecked<3>();
            for (py::ssize_t s = 0; s < S; ++s) {
                for (py::ssize_t p = 0; p < P; ++p) {
                    for (py::ssize_t i = 0; i < N; ++i) {
                        buf(s, p, i) = tr.partitions[s][p][i];
                    }
                }
            }
            return out;
        })
        .def_property_readonly("K", [](const cdbn::inference::GridDCSBMTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.K_trace.size());
            const py::ssize_t P = S > 0 ? static_cast<py::ssize_t>(tr.K_trace[0].size()) : 0;
            py::array_t<int> out({S, P});
            auto buf = out.mutable_unchecked<2>();
            for (py::ssize_t s = 0; s < S; ++s) {
                for (py::ssize_t p = 0; p < P; ++p) {
                    buf(s, p) = tr.K_trace[s][p];
                }
            }
            return out;
        })
        .def_property_readonly("mu0", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return py::array_t<double>(tr.mu0_trace.size(), tr.mu0_trace.data());
        })
        .def_property_readonly("alpha", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return vec_to_2d_numpy(tr.alpha_trace);
        })
        .def_property_readonly("delta", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return vec_to_2d_numpy(tr.delta_trace);
        })
        .def_property_readonly("a_out", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return vec_to_2d_numpy(tr.a_out_trace);
        })
        .def_property_readonly("a_in", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return vec_to_2d_numpy(tr.a_in_trace);
        })
        .def_property_readonly("r", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return py::array_t<double>(tr.r_trace.size(), tr.r_trace.data());
        })
        .def_property_readonly("log_likelihood", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return py::array_t<double>(tr.log_lik_trace.size(), tr.log_lik_trace.data());
        })
        .def_readonly("rgsm_accepted", &cdbn::inference::GridDCSBMTrace::rgsm_accepted)
        .def_readonly("rgsm_attempted", &cdbn::inference::GridDCSBMTrace::rgsm_attempted)
        .def_property_readonly("rgsm_acceptance_rate", [](const cdbn::inference::GridDCSBMTrace& tr) {
            return tr.rgsm_attempted > 0
                ? static_cast<double>(tr.rgsm_accepted) / static_cast<double>(tr.rgsm_attempted)
                : 0.0;
        });

    py::class_<cdbn::inference::GridDCSBMSampler>(m, "GridDCSBMSampler")
        .def(py::init([](py::array_t<int64_t, py::array::c_style | py::array::forcecast> Y_arr,
                         cdbn::predictors::PartitionIndexingMode mode,
                         double gamma, double c_L, double c_T,
                         double sigma_a, bool per_layer_degrees,
                         double mu_A, double sigma_A,
                         double a_r, double b_r, double initial_r,
                         int t_start,
                         cdbn::inference::PartitionMoveConfig move_cfg,
                         std::uint64_t seed,
                         double m0, double sigma_mu0,
                         double sigma_alpha, double sigma_delta) {
                 if (t_start != 0) {
                     throw std::invalid_argument("GridDCSBMSampler requires t_start == 0");
                 }
                 cdbn::data::NetworkTensor tensor = tensor_from_4d_numpy(Y_arr);
                 return new cdbn::inference::GridDCSBMSampler(
                     tensor, mode, gamma, c_L, c_T, per_layer_degrees, sigma_a,
                     mu_A, sigma_A, a_r, b_r, initial_r, move_cfg, seed,
                     m0, sigma_mu0, sigma_alpha, sigma_delta);
             }),
             py::arg("Y"),
             py::arg("mode") = cdbn::predictors::PartitionIndexingMode::PerTime,
             py::arg("gamma") = 0.5,
             py::arg("c_L") = 0.0,
             py::arg("c_T") = 1.0,
             py::arg("sigma_a") = 1.0,
             py::arg("per_layer_degrees") = false,
             py::arg("mu_A") = 0.0,
             py::arg("sigma_A") = 2.0,
             py::arg("a_r") = 1.0,
             py::arg("b_r") = 1.0,
             py::arg("initial_r") = 1.0,
             py::arg("t_start") = 0,
             py::arg("move_cfg") = cdbn::inference::PartitionMoveConfig{},
             py::arg("seed") = 42,
             py::arg("m0") = 0.0,
             py::arg("sigma_mu0") = 5.0,
             py::arg("sigma_alpha") = 1.0,
             py::arg("sigma_delta") = 1.0)
        .def_property_readonly("psi_L", &cdbn::inference::GridDCSBMSampler::psi_L)
        .def_property_readonly("psi_T", &cdbn::inference::GridDCSBMSampler::psi_T)
        .def_property_readonly("num_partitions", &cdbn::inference::GridDCSBMSampler::num_partitions)
        .def("set_partition_assignments",
             &cdbn::inference::GridDCSBMSampler::set_partition_assignments,
             py::arg("p_idx"), py::arg("assignments"))
        .def("set_initial_partitions",
             [](cdbn::inference::GridDCSBMSampler& self,
                const std::vector<std::vector<int>>& all_assignments) {
                 if (static_cast<int>(all_assignments.size()) != self.num_partitions()) {
                     throw std::invalid_argument(
                         "Length of initial partitions list must match num_partitions()");
                 }
                 for (int p = 0; p < self.num_partitions(); ++p) {
                     self.set_partition_assignments(p, all_assignments[p]);
                 }
             },
             py::arg("assignments"))
        .def("step_continuous_only",
             &cdbn::inference::GridDCSBMSampler::step_continuous_only,
             py::call_guard<py::gil_scoped_release>())
        .def("step", &cdbn::inference::GridDCSBMSampler::step,
             py::call_guard<py::gil_scoped_release>())
        .def("run", &cdbn::inference::GridDCSBMSampler::run,
             py::arg("n_samples"), py::arg("burn_in") = 1000, py::arg("thin") = 1,
             py::call_guard<py::gil_scoped_release>());

    m.attr("GridSBMTrace") = m.attr("GridDCSBMTrace");
    m.attr("GridSBMSampler") = m.attr("GridDCSBMSampler");

    // --- Chapter 5: Multilinear Tensor Regression + Dynamic Communities + Array-Normal ---
    py::class_<cdbn::inference::TensorRegressionConfig>(m, "TensorRegressionConfig")
        .def(py::init<>())
        .def_readwrite("use_degrees", &cdbn::inference::TensorRegressionConfig::use_degrees)
        .def_readwrite("use_intercept", &cdbn::inference::TensorRegressionConfig::use_intercept)
        .def_readwrite("use_blocks", &cdbn::inference::TensorRegressionConfig::use_blocks)
        .def_readwrite("use_mltr", &cdbn::inference::TensorRegressionConfig::use_mltr)
        .def_readwrite("use_block_mltr", &cdbn::inference::TensorRegressionConfig::use_block_mltr)
        .def_readwrite("use_array_normal", &cdbn::inference::TensorRegressionConfig::use_array_normal)
        .def_readwrite("partition_mode", &cdbn::inference::TensorRegressionConfig::partition_mode)
        .def_readwrite("t_start", &cdbn::inference::TensorRegressionConfig::t_start)
        .def_readwrite("gamma", &cdbn::inference::TensorRegressionConfig::gamma)
        .def_readwrite("c_L", &cdbn::inference::TensorRegressionConfig::c_L)
        .def_readwrite("c_T", &cdbn::inference::TensorRegressionConfig::c_T)
        .def_readwrite("sigma_a", &cdbn::inference::TensorRegressionConfig::sigma_a)
        .def_readwrite("mu_A", &cdbn::inference::TensorRegressionConfig::mu_A)
        .def_readwrite("sigma_A", &cdbn::inference::TensorRegressionConfig::sigma_A)
        .def_readwrite("a_r", &cdbn::inference::TensorRegressionConfig::a_r)
        .def_readwrite("b_r", &cdbn::inference::TensorRegressionConfig::b_r)
        .def_readwrite("initial_r", &cdbn::inference::TensorRegressionConfig::initial_r)
        .def_readwrite("m0", &cdbn::inference::TensorRegressionConfig::m0)
        .def_readwrite("sigma_mu0", &cdbn::inference::TensorRegressionConfig::sigma_mu0)
        .def_readwrite("sigma_alpha", &cdbn::inference::TensorRegressionConfig::sigma_alpha)
        .def_readwrite("sigma_delta", &cdbn::inference::TensorRegressionConfig::sigma_delta)
        .def_readwrite("rho_B1", &cdbn::inference::TensorRegressionConfig::rho_B1)
        .def_readwrite("sigma_B1", &cdbn::inference::TensorRegressionConfig::sigma_B1)
        .def_readwrite("rho_B2", &cdbn::inference::TensorRegressionConfig::rho_B2)
        .def_readwrite("sigma_B2", &cdbn::inference::TensorRegressionConfig::sigma_B2)
        .def_readwrite("rho_B3", &cdbn::inference::TensorRegressionConfig::rho_B3)
        .def_readwrite("sigma_B3", &cdbn::inference::TensorRegressionConfig::sigma_B3)
        .def_readwrite("n_lags", &cdbn::inference::TensorRegressionConfig::n_lags)
        .def_readwrite("n_cov", &cdbn::inference::TensorRegressionConfig::n_cov)
        .def_readwrite("sigma_b4", &cdbn::inference::TensorRegressionConfig::sigma_b4)
        .def_readwrite("sigma_B5", &cdbn::inference::TensorRegressionConfig::sigma_B5)
        .def_readwrite("nu1", &cdbn::inference::TensorRegressionConfig::nu1)
        .def_readwrite("nu2", &cdbn::inference::TensorRegressionConfig::nu2)
        .def_readwrite("nu3", &cdbn::inference::TensorRegressionConfig::nu3)
        .def_readwrite("scale_U_init", &cdbn::inference::TensorRegressionConfig::scale_U_init)
        .def_readwrite("pcg_tol", &cdbn::inference::TensorRegressionConfig::pcg_tol)
        .def_readwrite("pcg_max_iter", &cdbn::inference::TensorRegressionConfig::pcg_max_iter)
        .def_readwrite("move_cfg", &cdbn::inference::TensorRegressionConfig::move_cfg);

    py::class_<cdbn::inference::TensorRegressionTrace>(m, "TensorRegressionTrace")
        .def_property_readonly("partitions", [](const cdbn::inference::TensorRegressionTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.partitions.size());
            const py::ssize_t P = S > 0 ? static_cast<py::ssize_t>(tr.partitions[0].size()) : 0;
            const py::ssize_t N = (S > 0 && P > 0) ? static_cast<py::ssize_t>(tr.partitions[0][0].size()) : 0;
            py::array_t<int> out({S, P, N});
            auto buf = out.mutable_unchecked<3>();
            for (py::ssize_t s = 0; s < S; ++s) {
                for (py::ssize_t p = 0; p < P; ++p) {
                    for (py::ssize_t i = 0; i < N; ++i) {
                        buf(s, p, i) = tr.partitions[s][p][i];
                    }
                }
            }
            return out;
        })
        .def_property_readonly("K", [](const cdbn::inference::TensorRegressionTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.K.size());
            const py::ssize_t P = S > 0 ? static_cast<py::ssize_t>(tr.K[0].size()) : 0;
            py::array_t<int> out({S, P});
            auto buf = out.mutable_unchecked<2>();
            for (py::ssize_t s = 0; s < S; ++s) {
                for (py::ssize_t p = 0; p < P; ++p) {
                    buf(s, p) = tr.K[s][p];
                }
            }
            return out;
        })
        .def_property_readonly("a_out", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_2d_numpy(tr.a_out);
        })
        .def_property_readonly("a_in", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_2d_numpy(tr.a_in);
        })
        .def_property_readonly("mu0", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return py::array_t<double>(tr.mu0.size(), tr.mu0.data());
        })
        .def_property_readonly("alpha", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_2d_numpy(tr.alpha);
        })
        .def_property_readonly("delta", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_2d_numpy(tr.delta);
        })
        .def_property_readonly("A", [](const cdbn::inference::TensorRegressionTrace& tr) {
            py::list outer;
            for (std::size_t s = 0; s < tr.A.size(); ++s) {
                py::list inner;
                for (std::size_t sl = 0; sl < tr.A[s].size(); ++sl) {
                    const py::ssize_t k = static_cast<py::ssize_t>(
                        std::llround(std::sqrt(static_cast<double>(tr.A[s][sl].size()))));
                    py::array_t<double> mat({k, k});
                    std::copy(tr.A[s][sl].begin(), tr.A[s][sl].end(), mat.mutable_data());
                    inner.append(std::move(mat));
                }
                outer.append(std::move(inner));
            }
            return outer;
        })
        .def_property_readonly("B1", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_3d_numpy(tr.B1, tr.N, tr.N);
        })
        .def_property_readonly("B2", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_3d_numpy(tr.B2, tr.N, tr.N);
        })
        .def_property_readonly("B3", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_3d_numpy(tr.B3, tr.L, tr.L);
        })
        .def_property_readonly("b4", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_2d_numpy(tr.b4);
        })
        .def_property_readonly("B5", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_2d_numpy(tr.B5);
        })
        .def_property_readonly("B1_block", [](const cdbn::inference::TensorRegressionTrace& tr) {
            py::list outer;
            for (std::size_t s = 0; s < tr.B1_block.size(); ++s) {
                py::list inner;
                for (std::size_t t_off = 0; t_off < tr.B1_block[s].size(); ++t_off) {
                    const int t = tr.t_start + static_cast<int>(t_off);
                    const py::ssize_t kt = tr.K[s][t];
                    const py::ssize_t kp = tr.K[s][t - 1];
                    py::array_t<double> mat({kt, kp});
                    std::copy(tr.B1_block[s][t_off].begin(), tr.B1_block[s][t_off].end(),
                              mat.mutable_data());
                    inner.append(std::move(mat));
                }
                outer.append(std::move(inner));
            }
            return outer;
        })
        .def_property_readonly("B2_block", [](const cdbn::inference::TensorRegressionTrace& tr) {
            py::list outer;
            for (std::size_t s = 0; s < tr.B2_block.size(); ++s) {
                py::list inner;
                for (std::size_t t_off = 0; t_off < tr.B2_block[s].size(); ++t_off) {
                    const int t = tr.t_start + static_cast<int>(t_off);
                    const py::ssize_t kt = tr.K[s][t];
                    const py::ssize_t kp = tr.K[s][t - 1];
                    py::array_t<double> mat({kt, kp});
                    std::copy(tr.B2_block[s][t_off].begin(), tr.B2_block[s][t_off].end(),
                              mat.mutable_data());
                    inner.append(std::move(mat));
                }
                outer.append(std::move(inner));
            }
            return outer;
        })
        .def_property_readonly("U", [](const cdbn::inference::TensorRegressionTrace& tr) {
            const py::ssize_t S = static_cast<py::ssize_t>(tr.U.size());
            const py::ssize_t T_eff = static_cast<py::ssize_t>(tr.T - tr.t_start);
            py::array_t<double> out({S, static_cast<py::ssize_t>(tr.N),
                                     static_cast<py::ssize_t>(tr.N),
                                     static_cast<py::ssize_t>(tr.L), T_eff});
            double* ptr = out.mutable_data();
            const std::size_t stride =
                static_cast<std::size_t>(tr.N) * tr.N * tr.L * T_eff;
            for (py::ssize_t s = 0; s < S; ++s) {
                if (tr.U[s].size() == stride) {
                    std::copy(tr.U[s].begin(), tr.U[s].end(),
                              ptr + static_cast<std::size_t>(s) * stride);
                } else {
                    std::fill_n(ptr + static_cast<std::size_t>(s) * stride, stride, 0.0);
                }
            }
            return out;
        })
        .def_property_readonly("Sigma1", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_3d_numpy(tr.Sigma1, tr.N, tr.N);
        })
        .def_property_readonly("Sigma2", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_3d_numpy(tr.Sigma2, tr.N, tr.N);
        })
        .def_property_readonly("Sigma3", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_3d_numpy(tr.Sigma3, tr.L, tr.L);
        })
        .def_property_readonly("r", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return py::array_t<double>(tr.r.size(), tr.r.data());
        })
        .def_property_readonly("log_likelihood", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return py::array_t<double>(tr.log_likelihood.size(), tr.log_likelihood.data());
        })
        .def_readonly("rgsm_acceptance_rate",
                      &cdbn::inference::TensorRegressionTrace::rgsm_acceptance_rate)
        .def_readonly("eval", &cdbn::inference::TensorRegressionTrace::eval)
        .def_property_readonly("psm", [](const cdbn::inference::TensorRegressionTrace& tr) {
            return vec_to_3d_numpy(tr.psm, tr.N, tr.N);
        })
        .def_readonly("r_ess", &cdbn::inference::TensorRegressionTrace::r_ess)
        .def_readonly("mu0_ess", &cdbn::inference::TensorRegressionTrace::mu0_ess);

    py::class_<cdbn::inference::TensorRegressionSampler>(m, "TensorRegressionSampler")
        .def(py::init([](py::array_t<int64_t, py::array::c_style | py::array::forcecast> Y_arr,
                         cdbn::inference::TensorRegressionConfig cfg,
                         std::uint64_t seed,
                         py::object X_obj) {
                 cdbn::data::NetworkTensor tensor = tensor_from_4d_numpy(Y_arr);
                 std::vector<double> custom_X;
                 if (!X_obj.is_none()) {
                     auto X_arr = X_obj.cast<
                         py::array_t<double, py::array::c_style | py::array::forcecast>>();
                     const int T_eff = tensor.T() - cfg.t_start;
                     const std::size_t expected_total =
                         static_cast<std::size_t>(tensor.N()) * tensor.N() * tensor.L() *
                         cfg.n_lags * cfg.n_cov * T_eff;

                     bool valid_shape = false;
                     if (X_arr.ndim() == 4) {
                         valid_shape = (cfg.n_lags == 1 && cfg.n_cov == 1 &&
                                        X_arr.shape(0) == tensor.N() &&
                                        X_arr.shape(1) == tensor.N() &&
                                        X_arr.shape(2) == tensor.L() &&
                                        X_arr.shape(3) == T_eff);
                     } else if (X_arr.ndim() == 6) {
                         valid_shape = (X_arr.shape(0) == tensor.N() &&
                                        X_arr.shape(1) == tensor.N() &&
                                        X_arr.shape(2) == tensor.L() &&
                                        X_arr.shape(3) == cfg.n_lags &&
                                        X_arr.shape(4) == cfg.n_cov &&
                                        X_arr.shape(5) == T_eff);
                     } else if (X_arr.ndim() == 1) {
                         valid_shape = (static_cast<std::size_t>(X_arr.size()) == expected_total);
                     }

                     if (!valid_shape) {
                         throw std::invalid_argument(
                             "X must have shape (N, N, L, P, Q, T_eff), flattened 1D of matching size, "
                             "or (N, N, L, T_eff) when n_lags=1 and n_cov=1");
                     }
                     custom_X.assign(X_arr.data(), X_arr.data() + expected_total);
                 }
                 return new cdbn::inference::TensorRegressionSampler(
                     tensor, cfg, seed, std::move(custom_X));
             }),
             py::arg("Y"),
             py::arg("config") = cdbn::inference::TensorRegressionConfig{},
             py::arg("seed") = 42,
             py::arg("custom_X") = py::none())
        .def_property_readonly("psi_L", &cdbn::inference::TensorRegressionSampler::psi_L)
        .def_property_readonly("psi_T", &cdbn::inference::TensorRegressionSampler::psi_T)
        .def_property_readonly("num_partitions",
                               &cdbn::inference::TensorRegressionSampler::num_partitions)
        .def("set_initial_partitions",
             &cdbn::inference::TensorRegressionSampler::set_initial_partitions)
        .def("step_continuous_only",
             &cdbn::inference::TensorRegressionSampler::step_continuous_only,
             py::call_guard<py::gil_scoped_release>())
        .def("step", &cdbn::inference::TensorRegressionSampler::step,
             py::call_guard<py::gil_scoped_release>())
        .def("run",
             [](cdbn::inference::TensorRegressionSampler& self,
                int n_samples,
                int burn_in,
                int thin,
                py::object test_mask_obj) {
                 std::vector<std::uint8_t> mask;
                 if (!test_mask_obj.is_none()) {
                     auto mask_arr = test_mask_obj.cast<
                         py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>>();
                     mask.assign(mask_arr.data(), mask_arr.data() + mask_arr.size());
                 }
                 py::gil_scoped_release release;
                 return self.run(n_samples, burn_in, thin, std::move(mask));
             },
             py::arg("n_samples"),
             py::arg("burn_in") = 500,
             py::arg("thin") = 1,
             py::arg("test_mask") = py::none());
}