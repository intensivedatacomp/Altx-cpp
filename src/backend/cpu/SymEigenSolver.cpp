#include "backend/cpu/SymEigenSolver.hpp"

namespace altx
{
namespace backend
{
namespace cpu
{

void canonicalizeSign(std::span<Real> vector) noexcept {}

SymEigenSolver::SymEigenSolver(std::size_t order, Real relative_gap) {}
Real SymEigenSolver::defaultRelativeGap() noexcept {}
std::size_t SymEigenSolver::order() const noexcept {}
Real SymEigenSolver::relativeGap() const noexcept {}
bool SymEigenSolver::solve(std::span<const Real> matrix,
                           std::span<Real> law) noexcept
{
}
std::size_t SymEigenSolver::nearDegenerateCount() const noexcept {}
std::size_t SymEigenSolver::failureCount() const noexcept {}
void SymEigenSolver::resetCounts() noexcept {}

}  // namespace cpu
}  // namespace backend
}  // namespace altx
