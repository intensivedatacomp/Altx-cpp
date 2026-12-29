/// @file
/// @brief The hand-written symmetric eigensolver, a cyclic Jacobi iteration:
///   altx::backend::cpu::linalg::jacobiEigen and the plane rotation it is made
///   of, altx::backend::cpu::linalg::jacobiRotation.
///
/// This is the fast path of the eigenproblem (DevelopmentPlan.md, "The
/// eigenproblem: LAPACK is the wrong tool at this size"; milestone 2, item
/// 14). Matrices are `l x l` with `l` in 3 to 8, and there are millions of
/// them, so the overhead of a LAPACK call would dominate. The kernel is
/// stateless, and neither allocates nor throws, so that it can become device
/// code.
///
/// The method: a rotation in the plane of two coordinates `p < q` makes the
/// element `a[p][q]` zero. One **sweep** does so for every pair in a fixed
/// order. Later rotations fill earlier zeros in again, but each one moves
/// `2 a[p][q]^2` from off the diagonal onto it, so the matrix tends to a
/// diagonal one, quadratically once it is close. The diagonal then holds the
/// eigenvalues, and the accumulated rotations are the eigenvectors.
///
/// tests/unit/test_jacobi.cpp pins the behaviour on known matrices;
/// tests/unit/test_eigen_differential.cpp compares it with LAPACK.

#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>

namespace altx
{
namespace backend
{
namespace cpu
{
namespace linalg
{

/// @brief The plane rotation `J = [[c, s], [-s, c]]`.
/// @tparam T The scalar type, `float` or `double`.
template <std::floating_point T>
struct JacobiRotation
{
    /// The cosine of the angle; positive.
    T c;
    /// The sine of the angle.
    T s;
    /// The tangent `s / c`; at most 1 in magnitude.
    T t;
};

/// @brief The rotation `J` for which `J^T A J` is diagonal, `A` being the
///   symmetric `[[app, apq], [apq, aqq]]`.
///
/// The new diagonal is `app - t * apq` and `aqq + t * apq`. Two angles do
/// this; the smaller, at most 45 degrees, is the one returned, which is what
/// makes the iteration converge.
/// @tparam T The scalar type, `float` or `double`.
/// @param app The first diagonal element.
/// @param aqq The second diagonal element.
/// @param apq The off-diagonal element.
/// @return The rotation; exactly the identity if @p apq is zero.
template <std::floating_point T>
JacobiRotation<T> jacobiRotation(T app, T aqq, T apq) noexcept
{
    if (apq == T{0.0})
    {
        return JacobiRotation{T{1.0}, T{0.0}, T{0.0}};
    }
    // t is the smaller root of t^2 + 2 tau t - 1 = 0. For equal diagonal
    // elements tau is zero, which must count as positive: the angle is then 45
    // degrees, not 0.
    T tau = (aqq - app) / (2 * apq);
    T t = (tau >= 0 ? 1 : -1) / (std::abs(tau) + std::hypot(T{1.0}, tau));
    T c = T{1.0} / std::hypot(T{1.0}, t);
    T s = t * c;
    return JacobiRotation{c, s, t};
}

namespace detail
{
/// @brief How small an off-diagonal element must be to count as zero, in units
///   of the epsilon of the scalar type and relative to the scale of the matrix.
constexpr int epsilon_multiple = 10;

/// @brief Whether every off-diagonal element is negligible, so that the
///   diagonal holds the eigenvalues.
///
/// The test is relative to the scale of the matrix, so it does not depend on
/// the units of the data, and it squares nothing, since a square could
/// overflow, or underflow to zero and look converged.
/// @tparam T The scalar type, `float` or `double`.
/// @param n The order of the matrix.
/// @param a The symmetric matrix, `n x n`; only its upper triangle is read.
/// @return `true` if the iteration can stop.
template <std::floating_point T>
bool isConverged(std::size_t n, const T *a) noexcept
{
    T scale = T{0.0};
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
        {
            scale += std::abs(a[i * n + j]) / static_cast<T>(n);
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
        {
            T epsilon = std::numeric_limits<T>::epsilon();
            if (i != j &&
                std::abs(a[i * n + j]) > scale * epsilon_multiple * epsilon)
            {
                return false;
            }
        }
    }
    return true;
}
}  // namespace detail

/// @brief All eigenvalues and eigenvectors of a symmetric `n x n` matrix, by
///   cyclic Jacobi iteration.
///
/// The output has the contract of altx::backend::cpu::linalg::syevd: the
/// eigenvalues in ascending **signed** order, and orthonormal eigenvectors,
/// each determined only up to sign (altx::backend::cpu::canonicalizeSign fixes
/// it). `n == 0` is a trivial success that touches nothing.
/// @tparam T The scalar type, `float` or `double`.
/// @param n The order of the matrix.
/// @param a The symmetric matrix, `n x n` and contiguous; overwritten.
/// @param w Receives the `n` eigenvalues.
/// @param v Receives the eigenvectors, `n x n`: the one for `w[i]` at
///   `v[i * n .. i * n + n)`.
/// @return `true` on success; `false` if @p a holds a non-finite value or the
///   iteration did not converge, in which case @p a, @p w and @p v hold no
///   meaningful values.
/// @pre @p a, @p w and @p v do not overlap.
template <std::floating_point T>
bool jacobiEigen(std::size_t n, T *a, T *w, T *v) noexcept
{
    if (n == 0)
    {
        return true;
    }
    // The vectors start as the identity. A non-finite value is refused here,
    // since an infinity on the diagonal of a diagonal matrix looks converged.
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            v[i * n + j] = i == j ? T{1.0} : T{0.0};
            if (!std::isfinite(a[i * n + j]))
            {
                return false;
            }
        }
    }
    constexpr std::size_t max_sweeps = 50;
    std::size_t sweep_iter = 0;
    for (sweep_iter = 0; sweep_iter < max_sweeps; ++sweep_iter)
    {
        for (std::size_t p = 0; p < n - 1; ++p)
        {
            for (std::size_t q = p + 1; q < n; ++q)
            {
                if (a[p * n + q] == T{0.0})
                {
                    continue;
                }
                JacobiRotation<T> rot =
                    jacobiRotation(a[p * n + p], a[q * n + q], a[p * n + q]);
                // Accumulate the rotation: vectors p and q are rows of v.
                for (std::size_t r = 0; r < n; ++r)
                {
                    T vpr = v[p * n + r];
                    T vqr = v[q * n + r];
                    v[p * n + r] = rot.c * vpr - rot.s * vqr;
                    v[q * n + r] = rot.s * vpr + rot.c * vqr;
                }
                // A becomes J^T A J. Only rows and columns p and q change, and
                // both triangles are kept equal.
                for (std::size_t r = 0; r < n; ++r)
                {
                    if (r == p)
                    {
                        a[p * n + p] -= rot.t * a[p * n + q];
                    }
                    else if (r == q)
                    {
                        a[q * n + q] += rot.t * a[p * n + q];
                    }
                    else
                    {
                        T arp = a[r * n + p];
                        T arq = a[r * n + q];
                        a[r * n + p] = rot.c * arp - rot.s * arq;
                        a[p * n + r] = rot.c * arp - rot.s * arq;
                        a[r * n + q] = rot.s * arp + rot.c * arq;
                        a[q * n + r] = rot.s * arp + rot.c * arq;
                    }
                }
                // Zero by construction; set it, or rounding would leave a rest.
                a[p * n + q] = T{0.0};
                a[q * n + p] = T{0.0};
            }
        }
        if (detail::isConverged(n, a))
        {
            break;
        }
    }
    // LCOV_EXCL_START real symmetric matrices converge
    if (sweep_iter >= max_sweeps)
    {
        return false;
    }
    // LCOV_EXCL_STOP
    for (std::size_t i = 0; i < n; ++i)
    {
        w[i] = a[i * n + i];
    }
    // Selection sort: in place, and with the fewest swaps, each of which moves
    // a whole vector.
    for (std::size_t i = 0; i < n; ++i)
    {
        T *smallest_it = std::min_element(w + i, w + n);
        std::size_t smallest_idx = static_cast<std::size_t>(smallest_it - w);
        if (i != smallest_idx)
        {
            std::swap(w[i], w[smallest_idx]);
            std::swap_ranges(&v[i * n], &v[i * n + n], &v[smallest_idx * n]);
        }
    }

    return true;
}

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
