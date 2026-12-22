/// @file
/// @brief Out-of-line members of altx::backend::cpu::SymEigenSolver and
///   altx::backend::cpu::canonicalizeSign, declared in SymEigenSolver.hpp.
///
/// Compiled once into `altx_core`: the solver speaks altx::Real, not a
/// template parameter, so it has one instantiation per binary
/// (DevelopmentPlan.md, "Scalar type").

#include "backend/cpu/SymEigenSolver.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <format>
#include <iterator>
#include <limits>

#include "backend/cpu/LinAlg.hpp"
#include "core/Exceptions.hpp"
#include "core/Real.hpp"

namespace altx
{
namespace backend
{
namespace cpu
{

void canonicalizeSign(std::span<Real> vector) noexcept
{
    if (vector.empty())
    {
        return;
    }
    Real max_element = *std::ranges::max_element(
        vector, {}, [](Real x) { return std::abs(x); });
    if (max_element < 0)
    {
        std::for_each(vector.begin(), vector.end(), [](Real &n) { n *= -1; });
    }
}

SymEigenSolver::SymEigenSolver(std::size_t order, Real relative_gap)
    : my_order(order),
      my_relative_gap(relative_gap),
      my_near_degenerate(0),
      my_failure_count(0)
{
    if (my_order == 0)
    {
        throw ParameterError(
            "The eigenvalues cannot be calculated for matrices of order 0.");
    }
    if (my_relative_gap < 0)
    {
        throw ParameterError(std::format(
            "The relative gap cannot be negative, got {}.", my_relative_gap));
    }
    if (!std::isfinite(my_relative_gap))
    {
        throw ParameterError(
            "The relative gap has to be finite (i.e. not Nan nor infinite).");
    }
    my_A.resize(my_order * my_order);
    my_w.resize(my_order);
    linalg::SyevdWorkspaceSize workspace =
        linalg::syevdWorkspaceSize<Real>(my_order);
    my_work.resize(workspace.reals);
    my_iwork.resize(workspace.integers);
}
Real SymEigenSolver::defaultRelativeGap() noexcept
{
    return std::sqrt(std::numeric_limits<Real>::epsilon());
}
std::size_t SymEigenSolver::order() const noexcept { return my_order; }
Real SymEigenSolver::relativeGap() const noexcept { return my_relative_gap; }
bool SymEigenSolver::solve(std::span<const Real> matrix,
                           std::span<Real> law) noexcept
{
    assert(law.size() == my_order);
    assert(matrix.size() == my_order * my_order);
    // NaN is not a legal value: refuse it before LAPACK, which need not
    // report it, and before anything is written.
    for (std::size_t i = 0; i < matrix.size(); ++i)
    {
        if (!std::isfinite(matrix[i]))
        {
            ++my_failure_count;
            return false;
        }
    }
    // ?syevd overwrites its input, and the caller's matrix is const.
    my_A.assign(matrix.begin(), matrix.end());
    bool is_converged = linalg::syevd<Real>(my_order, my_A.data(), my_w.data(),
                                            my_work, my_iwork);

    // LCOV_EXCL_START: Finite real symmetric matrices always converge.
    if (!is_converged)
    {
        ++my_failure_count;
        return false;
    }
    // LCOV_EXCL_STOP

    // The first of equal |lambda| is the lower eigenvalue, as in Python.
    std::vector<Real>::iterator a_it =
        std::ranges::min_element(my_w, {}, [](Real x) { return std::abs(x); });
    std::vector<Real>::difference_type a_index =
        std::distance(my_w.begin(), a_it);
    std::copy_n(my_A.begin() +
                    (a_index *
                     static_cast<std::vector<Real>::difference_type>(my_order)),
                my_order, law.begin());

    canonicalizeSign(law);
    // Near-degeneracy: b is the smallest |lambda| other than the chosen one,
    // s the largest. A single eigenvalue has nothing to be close to.
    std::size_t a_idx = static_cast<std::size_t>(a_index);
    std::size_t b_idx = a_idx == 0 ? 1 : 0;
    std::size_t s_idx = 0;
    if (my_order > 1)
    {
        for (std::size_t i = 0; i < my_w.size(); ++i)
        {
            if (i == a_idx)
            {
                continue;
            }
            if (std::abs(my_w[b_idx]) > std::abs(my_w[i]))
            {
                b_idx = i;
            }
            if (std::abs(my_w[s_idx]) < std::abs(my_w[i]))
            {
                s_idx = i;
            }
        }
        if (std::abs(my_w[b_idx]) - std::abs(my_w[a_idx]) <=
            my_relative_gap * std::abs(my_w[s_idx]))
        {
            ++my_near_degenerate;
        }
    }

    return true;
}
std::size_t SymEigenSolver::nearDegenerateCount() const noexcept
{
    return my_near_degenerate;
}
std::size_t SymEigenSolver::failureCount() const noexcept
{
    return my_failure_count;
}
void SymEigenSolver::resetCounts() noexcept
{
    my_near_degenerate = 0;
    my_failure_count = 0;
}

}  // namespace cpu
}  // namespace backend
}  // namespace altx
