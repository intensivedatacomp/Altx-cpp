#include "backend/cpu/SymEigenSolver.hpp"

#include <cmath>
#include <limits>

#include "core/Exceptions.hpp"
#include "core/Real.hpp"

namespace altx
{
namespace backend
{
namespace cpu
{

void canonicalizeSign(std::span<Real> vector) noexcept {}

SymEigenSolver::SymEigenSolver(std::size_t order, Real relative_gap)
    : my_order(order), my_relative_gap(relative_gap)
{
    if (my_order == 0)
    {
        throw ParameterError(
            "The eigenvalues cannot be calculated for matrices of order 0.");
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
