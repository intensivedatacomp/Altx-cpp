#include "backend/cpu/SymEigenSolver.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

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
    : my_order(order), my_relative_gap(relative_gap)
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
