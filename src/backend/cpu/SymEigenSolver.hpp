/// @file
/// @brief The law of one window, on the LAPACK reference path:
///   altx::backend::cpu::SymEigenSolver and
///   altx::backend::cpu::canonicalizeSign.
///
/// A law is the unit eigenvector of a symmetric `l x l` embedding matrix for
/// its eigenvalue smallest in **absolute** value -- what Python's `_get_law`
/// computes with `torch.linalg.eigh` (DevelopmentPlan.md, milestone 2, item
/// 13). This is the reference path, built on altx::backend::cpu::linalg::syevd;
/// the hand-written Jacobi solver of item 14 is checked against it ("Two
/// implementations, one interface, one differential test").
///
/// The class exists for one reason: `?syevd` needs a workspace, and
/// allocating it per window would reintroduce the overhead that makes LAPACK
/// slow at this size ("Shape of the wrapper"). So a solver is built once per
/// thread and owns every buffer a solve needs ("Per-thread LAPACK workspace").
/// The sign convention is a free function, since the Jacobi path applies it
/// too. tests/unit/test_eigen.cpp pins the behaviour.

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "backend/cpu/LinAlg.hpp"
#include "core/Real.hpp"

namespace altx
{
namespace backend
{
/// @brief The CPU backend.
namespace cpu
{

/// @brief Fixes the sign of an eigenvector: the component of largest magnitude
///   is made positive, by negating the whole vector if it is not
///   (DevelopmentPlan.md, "Canonical sign").
///
/// Eigenvectors are determined only up to sign, and LAPACK, Jacobi and Python
/// need not agree on it; after this, `/laws` is comparable between them. Of
/// components of equal largest magnitude, the one with the lowest index
/// decides, so `v` and `-v` give the very same bits. The largest component is
/// used rather than the first, which may be near zero and so decide by
/// rounding.
/// @param vector The vector, changed in place. An empty or all-zero vector is
///   left as it is.
void canonicalizeSign(std::span<Real> vector) noexcept;

/// @brief Solves one symmetric embedding matrix for its law, reusing a
///   workspace allocated once, and counts the windows worth reporting.
///
/// solve() returns the eigenvector of `argmin |lambda|`, canonically signed;
/// of two exactly equal `|lambda|` the lower eigenvalue wins, the first in
/// ascending order, as with Python's `L.argmin()`. It never throws and never
/// allocates: every buffer is sized for the order by the constructor.
///
/// Two counters record what the caller must report (DevelopmentPlan.md,
/// "Numerical policy", "Near-degenerate eigenvalues"):
///   * **failures** -- a non-finite matrix, or a decomposition that did not
///     converge. No law is produced, so no NaN can leave the solver.
///   * **near-degenerate windows** -- with `a <= b` the two smallest
///     `|lambda|`, those where `b - a <= relativeGap() * max |lambda|`. The
///     choice between the two eigenvectors is then ill-conditioned, the most
///     likely cause of a mismatch against Python. Such a window still yields
///     its law. The scale is the largest eigenvalue, not `b`, so a
///     rank-deficient window, whose "zero" eigenvalues are rounding noise, is
///     counted too.
///
/// A solver is not shared between threads: each thread owns one, and the
/// counts are summed afterwards, in any order, being integers.
class SymEigenSolver
{
public:
    /// @brief A solver for `order x order` matrices, with its workspace.
    /// @param order The matrix order, `l`; at least 1.
    /// @param relative_gap The near-degeneracy threshold, relative to the
    ///   largest absolute eigenvalue; finite and not negative. Zero counts
    ///   exact ties only.
    /// @throws altx::ParameterError If @p order is 0 or @p relative_gap is
    ///   negative or not finite.
    /// @throws altx::Error If LAPACK cannot describe a matrix of @p order or
    ///   rejects the workspace query.
    explicit SymEigenSolver(std::size_t order,
                            Real relative_gap = defaultRelativeGap());
    /// @brief The default near-degeneracy threshold.
    /// @return `sqrt(epsilon)` of altx::Real: about `1.5e-8` for `double`,
    ///   `3.5e-4` for `float`.
    static Real defaultRelativeGap() noexcept;
    /// @brief The order of the matrices this solver accepts.
    /// @return `l`, as given to the constructor.
    std::size_t order() const noexcept;
    /// @brief The near-degeneracy threshold.
    /// @return The relative gap given to the constructor, or the default.
    Real relativeGap() const noexcept;
    /// @brief Computes the law of one symmetric matrix.
    ///
    /// The matrix is copied into the solver's own buffer, which LAPACK
    /// overwrites; the caller's is only read. On success the
    /// near-degeneracy counter may move; on failure the failure counter does.
    /// @param matrix The symmetric matrix, `order() x order()`, contiguous;
    ///   its layout does not matter, being symmetric.
    /// @param law Receives the `order()` components of the canonically signed
    ///   unit eigenvector; untouched on failure.
    /// @return `true` on success; `false` if @p matrix holds a non-finite
    ///   value or the decomposition did not converge.
    /// @pre `matrix.size() == order() * order()` and
    ///   `law.size() == order()`.
    bool solve(std::span<const Real> matrix, std::span<Real> law) noexcept;
    /// @brief Successful solves whose two smallest absolute eigenvalues were
    ///   within the relative gap, since construction or resetCounts().
    /// @return The count.
    std::size_t nearDegenerateCount() const noexcept;
    /// @brief Solves that returned `false`, since construction or
    ///   resetCounts().
    /// @return The count.
    std::size_t failureCount() const noexcept;
    /// @brief Sets both counters to zero; the order and gap are kept.
    void resetCounts() noexcept;

private:
    /// The matrix order, `l`.
    std::size_t my_order;
    /// The near-degeneracy threshold.
    Real my_relative_gap;
    /// Near-degenerate windows counted.
    std::size_t my_near_degenerate = 0;
    /// Failed solves counted.
    std::size_t my_failure_count = 0;
    /// The copy of the input that `?syevd` overwrites with the eigenvectors,
    /// eigenvector `i` at `[i * l, i * l + l)`.
    std::vector<Real> my_A;
    /// The eigenvalues, in ascending signed order.
    std::vector<Real> my_w;
    /// The real workspace of `?syevd`, sized by the query.
    std::vector<Real> my_work;
    /// The integer workspace of `?syevd`, sized by the query.
    std::vector<linalg::LapackInt> my_iwork;
};

}  // namespace cpu
}  // namespace backend
}  // namespace altx
