// TradeLab optional performance kernel.
//
// Hot risk statistics are computed in C++ when the extension is available.
// The formulas intentionally mirror tradelab/metrics.py::_python_stats so the
// Python fallback and the native path agree to floating-point tolerance.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

struct Stats {
    double total_return = 0.0;
    double cagr = 0.0;
    double annualized_volatility = 0.0;
    double sharpe = 0.0;
    double max_drawdown = 0.0;
    double calmar = 0.0;
};

double sample_std(const double* values, std::size_t n) {
    if (n < 2) return 0.0;
    double mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) mean += values[i];
    mean /= static_cast<double>(n);
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diff = values[i] - mean;
        sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq / static_cast<double>(n - 1));
}

Stats compute(const double* equity, std::size_t n, double bars_per_year,
              double risk_free_rate) {
    Stats out;
    if (n < 2) return out;
    const double initial = equity[0];
    const double final_value = equity[n - 1];
    if (!(initial > 0.0) || !(final_value > 0.0)) {
        out.total_return = final_value / (initial > 0.0 ? initial : 1.0) - 1.0;
        return out;
    }
    const double years = static_cast<double>(n - 1) / bars_per_year;
    const double ratio = final_value / initial;
    out.total_return = ratio - 1.0;

    std::vector<double> returns(n - 1);
    double sum = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        returns[i - 1] = equity[i] / equity[i - 1] - 1.0;
        sum += returns[i - 1];
    }
    const double mean = sum / static_cast<double>(n - 1);
    const double stddev = sample_std(returns.data(), returns.size());
    out.annualized_volatility = stddev * std::sqrt(bars_per_year);
    if (stddev > 1e-15) {
        const double excess = mean - risk_free_rate / bars_per_year;
        out.sharpe = excess / stddev * std::sqrt(bars_per_year);
    }
    out.cagr = std::pow(ratio, 1.0 / years) - 1.0;

    double peak = equity[0];
    double max_dd = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        peak = std::max(peak, equity[i]);
        const double dd = equity[i] / peak - 1.0;
        if (dd < max_dd) max_dd = dd;
    }
    out.max_drawdown = max_dd;
    out.calmar = (max_dd < -1e-15) ? out.cagr / std::abs(max_dd) : 0.0;
    return out;
}

py::dict performance_stats(py::array_t<double, py::array::c_style | py::array::forcecast> equity,
                           double bars_per_year, double risk_free_rate) {
    auto buffer = equity.unchecked<1>();
    if (buffer.shape(0) < 1) {
        throw std::invalid_argument("equity must contain at least one value");
    }
    const Stats stats = compute(buffer.data(0), static_cast<std::size_t>(buffer.shape(0)),
                                bars_per_year, risk_free_rate);
    py::dict out;
    out["total_return"] = stats.total_return;
    out["cagr"] = stats.cagr;
    out["annualized_volatility"] = stats.annualized_volatility;
    out["sharpe"] = stats.sharpe;
    out["max_drawdown"] = stats.max_drawdown;
    out["calmar"] = stats.calmar;
    return out;
}

}  // namespace

PYBIND11_MODULE(_tradelab_cpp, m) {
    m.doc() = "TradeLab native performance kernel";
    m.def("performance_stats", &performance_stats,
          py::arg("equity"), py::arg("bars_per_year") = 252.0,
          py::arg("risk_free_rate") = 0.0,
          "Compute return, CAGR, volatility, Sharpe, max drawdown and Calmar.");
    m.def("version", []() { return std::string("tradelab-cpp-1.0.0"); });
}
