#pragma once

#include <cmath>
#include <cstddef>
#include <span>

#include "core/Real.hpp"

namespace altx
{
namespace backend
{
namespace cpu
{

void canonicalizeSign(std::span<Real> vector) noexcept;

class SymEigenSolver
{
public:
    explicit SymEigenSolver(std::size_t order,
                            Real relative_gap = defaultRelativeGap());
    static Real defaultRelativeGap() noexcept;
    std::size_t order() const noexcept;
    Real relativeGap() const noexcept;
    bool solve(std::span<const Real> matrix, std::span<Real> law) noexcept;
    std::size_t nearDegenerateCount() const noexcept;
    std::size_t failureCount() const noexcept;
    void resetCounts() noexcept;
};

}  // namespace cpu
}  // namespace backend
}  // namespace altx
