/// @file
/// @brief The BLAS and LAPACK wrapper of the CPU backend: matrix products,
///   altx::backend::cpu::linalg::gemm, and the symmetric eigenproblem,
///   altx::backend::cpu::linalg::syevd.
///
/// The only file that calls CBLAS or LAPACKE. It settles, once, the three
/// things no call site should reason about again (DevelopmentPlan.md,
/// "LAPACK, BLAS"):
///
///   * **`s` or `d`.** Every function is a template on the scalar type,
///     restricted to `float` and `double` by
///     altx::backend::cpu::linalg::blas_scalar, so both are tested in one
///     binary whatever `ALTX_SCALAR` is. This is the one templated component of
///     the program ("Scalar type").
///   * **Row- or column-major.** `gemm` takes row-major matrices, the layout
///     of altx::Tensor. `syevd` passes its symmetric input to LAPACK
///     column-major, where it is the same bytes, and the column-major output
///     puts eigenvector `i` in the contiguous run `a[i * n .. i * n + n)`
///     ("Row-major, column-major, and one simplification").
///   * **Workspaces.** LAPACK's scratch memory belongs to the caller: queried
///     once with syevdWorkspaceSize(), allocated once, and reused for every
///     call -- per-call allocation is the overhead that makes LAPACK slow at
///     this size. `SymEigenSolver` will own one per thread.
///
/// It is a namespace of free functions, not a class: the operations hold no
/// state ("Shape of the wrapper"). The compute calls are `noexcept`, since
/// they run inside the training and projection loops.
/// tests/unit/test_linalg.cpp pins the behaviour.

#pragma once

#include <cblas.h>
#include <lapacke.h>

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <format>
#include <limits>
#include <span>
#include <utility>

#include "core/Exceptions.hpp"

namespace altx
{
namespace backend
{
namespace cpu
{
/// @brief The linear algebra of the CPU backend: the BLAS and LAPACK wrapper
///   and the hand-written Jacobi eigensolver.
namespace linalg
{

/// @brief The scalar types that have BLAS and LAPACK routines: `float` (the
///   `s` routines) and `double` (the `d` routines), and nothing else.
/// @tparam T The candidate type.
template <typename T>
concept blas_scalar = (std::same_as<T, float> || std::same_as<T, double>);

/// @brief LAPACK's integer type, for the integer workspace: 32 bits in an LP64
///   build, 64 in an ILP64 one.
using LapackInt = lapack_int;

/// @brief Whether gemm() uses an operand as stored or transposed.
enum class Transpose
{
    /// The operand is used as stored.
    no,
    /// The operand is used transposed.
    yes
};

/// @brief The sizes of the two workspace arrays that syevd() needs, in
///   elements.
struct SyevdWorkspaceSize
{
    /// Elements of the real workspace, `work`.
    std::size_t reals;
    /// Elements of the integer workspace, `iwork`.
    std::size_t integers;
};

/// @brief Implementation details of the wrapper; not for call sites.
namespace detail
{
/// @brief The smallest workspace the LAPACK documentation of `?syevd` allows
///   for `jobz = 'V'`: the one place that rule is written down.
///
/// syevd() refuses anything smaller, and syevdWorkspaceSize() never answers
/// less, so the two cannot disagree.
/// @param n The order of the matrix.
/// @return `1 + 6n + 2n^2` reals and `3 + 5n` integers, or one of each for
///   `n <= 1`.
/// @pre @p n fits in altx::backend::cpu::linalg::LapackInt, so that `2n^2`
///   cannot wrap in a 64-bit `std::size_t`. Both callers check this first.
constexpr SyevdWorkspaceSize syevdMinimumWorkspace(std::size_t n) noexcept
{
    if (n <= 1)
    {
        return SyevdWorkspaceSize{1, 1};
    }
    return SyevdWorkspaceSize{1 + 6 * n + 2 * n * n, 3 + 5 * n};
}
}  // namespace detail

/// @brief General matrix product on row-major matrices:
///   `C = alpha * op(A) * op(B) + beta * C`.
///
/// `op(X)` is `X` or its transpose, as @p trans_a and @p trans_b say. Every
/// matrix is row-major with its own leading dimension -- the distance between
/// the starts of consecutive stored rows -- so a block of rows, a range of
/// columns, or one channel of an `(m, l, n_laws)` tensor is passed by pointer
/// offset, without a copy. When @p beta is zero, @p c is not read, so it may
/// hold anything, NaN included. Dimensions of zero are legal: an empty result
/// writes nothing, and `k == 0` makes the result `beta * C`.
///
/// The BLAS library decides the summation order, so results may differ from a
/// textbook loop in the last bits.
/// @tparam T The scalar type, `float` or `double`.
/// @param trans_a Whether `A` is used transposed.
/// @param trans_b Whether `B` is used transposed.
/// @param m Rows of `op(A)` and of `C`.
/// @param n Columns of `op(B)` and of `C`.
/// @param k Columns of `op(A)` and rows of `op(B)`: the length of each sum.
/// @param alpha Scale of the product.
/// @param a `A`: `m x k` as stored, or `k x m` when transposed.
/// @param lda Leading dimension of `A`; at least 1 and at least its stored
///   column count.
/// @param b `B`: `k x n` as stored, or `n x k` when transposed.
/// @param ldb Leading dimension of `B`; at least 1 and at least its stored
///   column count.
/// @param beta Scale of the old `C`; zero means `C` is only written.
/// @param c `C`, `m x n`; overwritten with the result. Elements beyond column
///   `n` of each row are left untouched.
/// @param ldc Leading dimension of `C`; at least `max(1, n)`.
/// @pre Every dimension and leading dimension fits in an `int`, the BLAS
///   integer. Checked by `assert` in debug builds only: the function cannot
///   report an error, and clamping would compute a different product, so a
///   caller that could exceed it must check first.
template <blas_scalar T>
void gemm(Transpose trans_a, Transpose trans_b, std::size_t m, std::size_t n,
          std::size_t k, T alpha, const T *a, std::size_t lda, const T *b,
          std::size_t ldb, T beta, T *c, std::size_t ldc) noexcept
{
    assert(!std::cmp_greater(n, std::numeric_limits<int>::max()));
    assert(!std::cmp_greater(m, std::numeric_limits<int>::max()));
    assert(!std::cmp_greater(k, std::numeric_limits<int>::max()));
    assert(!std::cmp_greater(lda, std::numeric_limits<int>::max()));
    assert(!std::cmp_greater(ldb, std::numeric_limits<int>::max()));
    assert(!std::cmp_greater(ldc, std::numeric_limits<int>::max()));
    CBLAS_TRANSPOSE tr_a =
        trans_a == Transpose::yes ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tr_b =
        trans_b == Transpose::yes ? CblasTrans : CblasNoTrans;
    if constexpr (std::same_as<T, float>)
    {
        cblas_sgemm(CblasRowMajor, tr_a, tr_b, static_cast<int>(m),
                    static_cast<int>(n), static_cast<int>(k), alpha, a,
                    static_cast<int>(lda), b, static_cast<int>(ldb), beta, c,
                    static_cast<int>(ldc));
    }
    else
    {
        cblas_dgemm(CblasRowMajor, tr_a, tr_b, static_cast<int>(m),
                    static_cast<int>(n), static_cast<int>(k), alpha, a,
                    static_cast<int>(lda), b, static_cast<int>(ldb), beta, c,
                    static_cast<int>(ldc));
    }
}

/// @brief The workspace syevd() needs for an `n x n` matrix, as LAPACK asks for
///   it.
///
/// Asks LAPACK `?syevd` with `LWORK = LIWORK = -1`, which computes nothing and
/// reports its preferred sizes. The answer is raised, member by member, to at
/// least the documented minimum that syevd() checks against, so it is never
/// less whatever a vendor's query says -- and a `float` query, which reports
/// the real size as a `float`, cannot round it below. Orders 0 and 1 need one
/// element of each without asking; LAPACK would also reject `n = 0` with a
/// leading dimension of 0. Call it once, outside any loop, and keep the
/// workspace.
/// @tparam T The scalar type, `float` or `double`.
/// @param n The order of the matrices to be solved.
/// @return The element counts of the real and the integer workspace.
/// @throws altx::Error If @p n does not fit in
/// altx::backend::cpu::linalg::LapackInt,
///   or if LAPACK rejects the query, with its `info` code.
template <blas_scalar T>
SyevdWorkspaceSize syevdWorkspaceSize(std::size_t n)
{
    if (!std::in_range<LapackInt>(n))
    {
        throw Error(
            std::format("The given n ({}) cannot fit to LAPACK int.", n));
    }
    const SyevdWorkspaceSize min_workspace = detail::syevdMinimumWorkspace(n);
    if (n <= 1)
    {
        return min_workspace;
    }
    LapackInt N_int = static_cast<LapackInt>(n);
    LapackInt lda = N_int;
    LapackInt info;
    LapackInt lwork = -1;
    LapackInt liwork = -1;
    LapackInt iwork;
    T w;
    T a;
    T work;
    if constexpr (std::same_as<T, float>)
    {
        info = LAPACKE_ssyevd_work(LAPACK_COL_MAJOR, 'V', 'U', N_int, &a, lda,
                                   &w, &work, lwork, &iwork, liwork);
    }
    else
    {
        info = LAPACKE_dsyevd_work(LAPACK_COL_MAJOR, 'V', 'U', N_int, &a, lda,
                                   &w, &work, lwork, &iwork, liwork);
    }
    if (info == 0)
    {
        return SyevdWorkspaceSize{
            std::max(static_cast<std::size_t>(work), min_workspace.reals),
            std::max(static_cast<std::size_t>(iwork), min_workspace.integers)};
    }
    // LCOV_EXCL_START: every argument is validated above -- n fits, n >= 2 so
    // lda >= max(1, n), and a query computes nothing that could fail to
    // converge -- so a non-zero info means a LAPACK that broke its own
    // contract. Kept as a guard, untestable without a fake LAPACK.
    throw Error(std::format(
        "There was an error in preparing LAPACK workspace, error code: {}",
        info));
    // LCOV_EXCL_STOP
}

/// @brief All eigenvalues and eigenvectors of a symmetric `n x n` matrix, by
///   LAPACK `?syevd` (divide and conquer) -- the routine Python's
///   `torch.linalg.eigh` reaches, and the reference path the Jacobi solver is
///   checked against.
///
/// On success @p w holds the eigenvalues in ascending **signed** order -- the
/// one the algorithm wants, smallest in absolute value, may be anywhere -- and
/// @p a holds the orthonormal eigenvectors, the one for `w[i]` at
/// `a[i * n .. i * n + n)`. Each vector is determined only up to sign.
///
/// The workspace is checked against the minimum the LAPACK documentation
/// gives -- `1 + 6n + 2n^2` reals and `3 + 5n` integers, or one of each for
/// `n <= 1` -- **before** LAPACK is called. Too little is refused with `false`,
/// leaving @p a and @p w untouched; LAPACK would otherwise report it through
/// `xerbla`, which in some builds stops the program, or crash before getting
/// that far. `n == 0` is a trivial success that writes nothing.
/// @tparam T The scalar type, `float` or `double`.
/// @param n The order of the matrix.
/// @param a The symmetric matrix, `n x n` and contiguous; overwritten with the
///   eigenvectors. Its layout does not matter on input, since it is symmetric.
/// @param w Receives the `n` eigenvalues.
/// @param work The real workspace; any contents, reused freely between calls.
/// @param iwork The integer workspace; any contents, reused freely between
///   calls.
/// @return `true` on success. `false` if @p n does not fit in LAPACK's
///   integer, if the workspace is too small, if a workspace span is too large
///   for LAPACK's integer to describe, or if
///   LAPACK fails -- the eigendecomposition did not converge -- in which case
///   @p a and @p w hold no meaningful values.
template <blas_scalar T>
bool syevd(std::size_t n, T *a, T *w, std::span<T> work,
           std::span<LapackInt> iwork) noexcept
{
    if (std::cmp_greater(n, std::numeric_limits<LapackInt>::max()) ||
        std::cmp_greater(work.size(), std::numeric_limits<LapackInt>::max()) ||
        std::cmp_greater(iwork.size(), std::numeric_limits<LapackInt>::max()))
    {
        return false;
    }
    const SyevdWorkspaceSize min_workspace = detail::syevdMinimumWorkspace(n);
    if (work.size() < min_workspace.reals ||
        iwork.size() < min_workspace.integers)
    {
        return false;
    }
    LapackInt info;
    LapackInt lda = n >= 1 ? static_cast<LapackInt>(n) : 1;
    if constexpr (std::same_as<T, float>)
    {
        info = LAPACKE_ssyevd_work(
            LAPACK_COL_MAJOR, 'V', 'U', static_cast<LapackInt>(n), a, lda, w,
            work.data(), static_cast<LapackInt>(work.size()), iwork.data(),
            static_cast<LapackInt>(iwork.size()));
    }
    else
    {
        info = LAPACKE_dsyevd_work(
            LAPACK_COL_MAJOR, 'V', 'U', static_cast<LapackInt>(n), a, lda, w,
            work.data(), static_cast<LapackInt>(work.size()), iwork.data(),
            static_cast<LapackInt>(iwork.size()));
    }
    return info == 0;
}

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
