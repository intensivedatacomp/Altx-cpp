/// @file
/// @brief The BLAS and LAPACK wrapper of `backend/cpu/LinAlg.hpp`:
///   altx::backend::cpu::linalg::gemm and altx::backend::cpu::linalg::syevd.
///
/// The wrapper is the one templated component of the program
/// (DevelopmentPlan.md, "Scalar type"): it exists so that no call site ever
/// again reasons about `s` versus `d` routines, row versus column major, or
/// LAPACK workspaces ("Shape of the wrapper", "Row-major, column-major, and one
/// simplification"). Every test runs for **both** `float` and `double`,
/// whatever `ALTX_SCALAR` is, which is the reason it is templated at all. What
/// is pinned here:
///
///   * `gemm` computes `C = alpha * op(A) * op(B) + beta * C` on **row-major**
///     matrices, for all four transpose combinations, honouring every leading
///     dimension -- so a channel of a `(m, l, n_laws)` tensor, or a column
///     range of it (the laws of one class), goes in without a copy;
///   * with `beta == 0` the old contents of `C` are not read, so a scratch
///     block that was never initialised cannot leak a NaN into the result;
///   * `syevd` returns the eigenvalues in **ascending signed** order, and
///     eigenvector `i` as the contiguous run `a[i * n .. i * n + n)` -- the
///     column of LAPACK's column-major output, read straight through;
///   * the caller owns the workspace: its size is queried once, exactly that
///     much is enough, it can be reused across calls, and less than LAPACK's
///     documented minimum is reported as a failure rather than handed to
///     LAPACK;
///   * an order or size that LAPACK's integer cannot hold is refused -- by
///     an exception from the query, by `false` from `syevd` -- never wrapped
///     into a different, smaller problem;
///   * neither compute call can throw: they run inside the training and the
///     projection loops (DevelopmentPlan.md, "Exceptions, but not
///     everywhere").
///
/// Sign and order of eigenvectors are not pinned here beyond what LAPACK
/// guarantees: the canonical sign belongs to `SymEigenSolver` (milestone 2,
/// item 13). Products of small integers are exact in both precisions, so the
/// GEMM tests compare with `EXPECT_EQ`; the eigenproblem is compared within a
/// tolerance scaled by the type's epsilon.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
// #include <concepts>
#include <cstddef>
#include <limits>
// #include <numeric>
#include <random>
#include <span>
#include <type_traits>
// #include <utility>
#include <vector>

#include "backend/cpu/LinAlg.hpp"
#include "core/Exceptions.hpp"
#include "core/Tensor.hpp"

namespace
{

namespace linalg = altx::backend::cpu::linalg;
using linalg::Transpose;

// --- Compile-time properties ------------------------------------------------

// Exactly the two types that have `s` and `d` routines.
static_assert(linalg::blas_scalar<float>);
static_assert(linalg::blas_scalar<double>);
static_assert(!linalg::blas_scalar<int>);
static_assert(!linalg::blas_scalar<long double>);

/// @brief Whether `gemm<T>` can be named with the scalar type @p T.
template <typename T>
concept HasGemm = requires(const T *in, T *out, T scalar) {
    linalg::gemm<T>(Transpose::no, Transpose::no, std::size_t{1},
                    std::size_t{1}, std::size_t{1}, scalar, in, std::size_t{1},
                    in, std::size_t{1}, scalar, out, std::size_t{1});
};

/// @brief Whether `syevd<T>` can be named with the scalar type @p T.
template <typename T>
concept HasSyevd = requires(T *matrix, T *values, std::span<T> work,
                            std::span<linalg::LapackInt> iwork) {
    linalg::syevd<T>(std::size_t{1}, matrix, values, work, iwork);
};

static_assert(HasGemm<float> && HasGemm<double>);
static_assert(HasSyevd<float> && HasSyevd<double>);
// A type with no BLAS routine is rejected when named, not at link time.
static_assert(!HasGemm<int> && !HasGemm<long double>);
static_assert(!HasSyevd<int> && !HasSyevd<long double>);

// The compute calls run inside the training and projection loops, where an
// exception is not allowed (and on the GPU not possible).
static_assert(noexcept(linalg::gemm<double>(Transpose::no, Transpose::no, 1, 1,
                                            1, 1.0, nullptr, 1, nullptr, 1, 0.0,
                                            nullptr, 1)));
static_assert(noexcept(linalg::syevd<double>(1, nullptr, nullptr,
                                             std::span<double>{},
                                             std::span<linalg::LapackInt>{})));

// The workspace query is answered in element counts.
static_assert(std::is_same_v<decltype(linalg::syevdWorkspaceSize<double>(1)),
                             linalg::SyevdWorkspaceSize>);
static_assert(
    std::is_same_v<decltype(linalg::SyevdWorkspaceSize::reals), std::size_t>);
static_assert(std::is_same_v<decltype(linalg::SyevdWorkspaceSize::integers),
                             std::size_t>);

// LAPACK's integer, whatever width the library was built with (LP64 or ILP64).
static_assert(std::is_integral_v<linalg::LapackInt>);
static_assert(std::is_signed_v<linalg::LapackInt>);

// --- Helpers
// ------------------------------------------------------------------

/// @brief The scalar types every test runs for.
using Scalars = ::testing::Types<float, double>;

/// @brief The textbook triple loop, row-major, as the oracle for gemm.
/// @tparam T The scalar type.
/// @param trans_a Whether `A` is used transposed.
/// @param trans_b Whether `B` is used transposed.
/// @param m Rows of `op(A)` and of `C`.
/// @param n Columns of `op(B)` and of `C`.
/// @param k Columns of `op(A)`, rows of `op(B)`.
/// @param alpha Scale of the product.
/// @param a `A`, row-major with leading dimension @p lda.
/// @param lda Leading dimension of `A`.
/// @param b `B`, row-major with leading dimension @p ldb.
/// @param ldb Leading dimension of `B`.
/// @param beta Scale of the old `C`; when zero, `C` is not read.
/// @param c `C`, row-major with leading dimension @p ldc.
/// @param ldc Leading dimension of `C`.
template <typename T>
void referenceGemm(Transpose trans_a, Transpose trans_b, std::size_t m,
                   std::size_t n, std::size_t k, T alpha, const T *a,
                   std::size_t lda, const T *b, std::size_t ldb, T beta, T *c,
                   std::size_t ldc)
{
    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            T sum = 0;
            for (std::size_t p = 0; p < k; ++p)
            {
                const T a_ip =
                    trans_a == Transpose::no ? a[i * lda + p] : a[p * lda + i];
                const T b_pj =
                    trans_b == Transpose::no ? b[p * ldb + j] : b[j * ldb + p];
                sum += a_ip * b_pj;
            }
            c[i * ldc + j] = beta == T{0} ? alpha * sum
                                          : alpha * sum + beta * c[i * ldc + j];
        }
    }
}

/// @brief A buffer of @p count small integers, distinct and of both signs, so
///   that every product and sum the tests form is exact in `float`.
/// @tparam T The scalar type.
/// @param count The number of values.
/// @param offset Shifts the sequence, so two buffers differ.
/// @return The values `((offset + 3i) mod 11) - 5`.
template <typename T>
std::vector<T> smallIntegers(std::size_t count, std::size_t offset)
{
    std::vector<T> values(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        values[i] = static_cast<T>(static_cast<int>((offset + 3 * i) % 11) - 5);
    }
    return values;
}

/// @brief The smallest workspace the LAPACK documentation of `?syevd` allows
///   for `jobz = 'V'`.
/// @param n The order of the matrix.
/// @return `1 + 6n + 2n^2` reals and `3 + 5n` integers, or one of each for
///   `n <= 1`.
linalg::SyevdWorkspaceSize documentedMinimum(std::size_t n)
{
    if (n <= 1)
    {
        return {1, 1};
    }
    return {1 + 6 * n + 2 * n * n, 3 + 5 * n};
}

/// @brief A random symmetric `n x n` matrix, row-major, entries in `[-1, 1]`.
/// @tparam T The scalar type.
/// @param n The order.
/// @param seed The generator seed; fixed by the caller, so failures reproduce.
/// @return The matrix; equal to its transpose element by element.
template <typename T>
std::vector<T> randomSymmetric(std::size_t n, unsigned seed)
{
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<T> matrix(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            const T value = static_cast<T>(uniform(generator));
            matrix[i * n + j] = value;
            matrix[j * n + i] = value;
        }
    }
    return matrix;
}

/// @brief The tolerance for an eigen-residual of an `n x n` matrix whose
///   entries are at most @p scale in magnitude.
/// @tparam T The scalar type.
/// @param n The order.
/// @param scale The largest entry magnitude.
/// @return A small multiple of `n * scale * epsilon`.
template <typename T>
T tolerance(std::size_t n, T scale)
{
    return T{64} * static_cast<T>(std::max<std::size_t>(n, 1)) *
           std::max(scale, T{1}) * std::numeric_limits<T>::epsilon();
}

/// @brief Checks that @p vectors and @p values are an eigendecomposition of
///   @p matrix in the layout syevd promises: eigenvalues ascending, eigenvector
///   `i` contiguous at `vectors[i * n]`, the vectors orthonormal.
/// @tparam T The scalar type.
/// @param n The order.
/// @param matrix The original symmetric matrix, row-major.
/// @param vectors What syevd left in its matrix argument.
/// @param values What syevd wrote to its eigenvalue argument.
template <typename T>
void expectEigendecomposition(std::size_t n, const std::vector<T> &matrix,
                              const std::vector<T> &vectors,
                              const std::vector<T> &values)
{
    T scale = 0;
    for (const T entry : matrix)
    {
        scale = std::max(scale, std::abs(entry));
    }
    const T tol = tolerance<T>(n, scale);

    EXPECT_TRUE(std::is_sorted(values.begin(), values.end()));

    T trace = 0;
    T value_sum = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        trace += matrix[i * n + i];
        value_sum += values[i];
    }
    EXPECT_NEAR(trace, value_sum, tol);

    for (std::size_t i = 0; i < n; ++i)
    {
        const T *v = vectors.data() + i * n;
        // S v = lambda v, row by row.
        for (std::size_t r = 0; r < n; ++r)
        {
            T sv = 0;
            for (std::size_t c = 0; c < n; ++c)
            {
                sv += matrix[r * n + c] * v[c];
            }
            EXPECT_NEAR(sv, values[i] * v[r], tol)
                << "eigenvector " << i << ", component " << r << ", n = " << n;
        }
        // Orthonormal against every other vector.
        for (std::size_t j = 0; j < n; ++j)
        {
            const T *u = vectors.data() + j * n;
            T dot = 0;
            for (std::size_t c = 0; c < n; ++c)
            {
                dot += v[c] * u[c];
            }
            EXPECT_NEAR(dot, i == j ? T{1} : T{0}, tol)
                << "vectors " << i << " and " << j << ", n = " << n;
        }
    }
}

/// @brief Runs syevd on a copy of @p matrix with a workspace of exactly the
///   queried size.
/// @tparam T The scalar type.
/// @param n The order.
/// @param matrix The symmetric matrix, row-major; not modified.
/// @param vectors Receives the eigenvectors, as syevd leaves them.
/// @param values Receives the eigenvalues.
/// @return What syevd returned.
template <typename T>
bool solve(std::size_t n, const std::vector<T> &matrix, std::vector<T> &vectors,
           std::vector<T> &values)
{
    const linalg::SyevdWorkspaceSize size = linalg::syevdWorkspaceSize<T>(n);
    std::vector<T> work(size.reals);
    std::vector<linalg::LapackInt> iwork(size.integers);
    vectors = matrix;
    values.assign(n, T{0});
    return linalg::syevd<T>(n, vectors.data(), values.data(),
                            std::span<T>(work),
                            std::span<linalg::LapackInt>(iwork));
}

// --- gemm -------------------------------------------------------------------

/// @brief The GEMM tests, run for `float` and `double`.
/// @tparam T The scalar type.
template <typename T>
class Gemm : public ::testing::Test
{
};
TYPED_TEST_SUITE(Gemm, Scalars);

/// @brief A `2 x 3` times `3 x 2` product, checked against values worked out
///   by hand: the result is read row-major.
TYPED_TEST(Gemm, MatchesAHandComputedProduct)
{
    using T = TypeParam;
    // A = [1 2 3; 4 5 6], B = [7 8; 9 10; 11 12]
    const std::vector<T> a{1, 2, 3, 4, 5, 6};
    const std::vector<T> b{7, 8, 9, 10, 11, 12};
    std::vector<T> c(4, T{-1});

    linalg::gemm<T>(Transpose::no, Transpose::no, 2, 2, 3, T{1}, a.data(), 3,
                    b.data(), 2, T{0}, c.data(), 2);

    EXPECT_EQ(c, (std::vector<T>{58, 64, 139, 154}));
}

/// @brief A non-square result, `3 x 1` times `1 x 4`: element `(i, j)` is at
///   `c[i * ldc + j]`, which a column-major call would get wrong.
TYPED_TEST(Gemm, ResultIsRowMajor)
{
    using T = TypeParam;
    const std::vector<T> a{1, 2, 3};
    const std::vector<T> b{1, 10, 100, 1000};
    std::vector<T> c(12, T{0});

    linalg::gemm<T>(Transpose::no, Transpose::no, 3, 4, 1, T{1}, a.data(), 1,
                    b.data(), 4, T{0}, c.data(), 4);

    EXPECT_EQ(c, (std::vector<T>{1, 10, 100, 1000, 2, 20, 200, 2000, 3, 30, 300,
                                 3000}));
}

/// @brief Every combination of transposed operands, against the triple loop,
///   for a shape where `m`, `n` and `k` all differ so a swapped dimension
///   cannot go unnoticed.
TYPED_TEST(Gemm, AllTransposeCombinations)
{
    using T = TypeParam;
    constexpr std::size_t m = 3;
    constexpr std::size_t n = 5;
    constexpr std::size_t k = 4;

    for (const Transpose trans_a : {Transpose::no, Transpose::yes})
    {
        for (const Transpose trans_b : {Transpose::no, Transpose::yes})
        {
            // Stored shapes: A is m x k or k x m, B is k x n or n x k.
            const std::size_t lda = trans_a == Transpose::no ? k : m;
            const std::size_t ldb = trans_b == Transpose::no ? n : k;
            const std::vector<T> a = smallIntegers<T>(m * k, 1);
            const std::vector<T> b = smallIntegers<T>(k * n, 4);
            std::vector<T> expected = smallIntegers<T>(m * n, 7);
            std::vector<T> c = expected;

            referenceGemm<T>(trans_a, trans_b, m, n, k, T{2}, a.data(), lda,
                             b.data(), ldb, T{-1}, expected.data(), n);
            linalg::gemm<T>(trans_a, trans_b, m, n, k, T{2}, a.data(), lda,
                            b.data(), ldb, T{-1}, c.data(), n);

            EXPECT_EQ(c, expected)
                << "trans_a = " << (trans_a == Transpose::yes)
                << ", trans_b = " << (trans_b == Transpose::yes);
        }
    }
}

/// @brief `C = alpha * A * B + beta * C` with neither scale equal to one: the
///   old `C` is accumulated into, not overwritten.
TYPED_TEST(Gemm, ScalesAndAccumulates)
{
    using T = TypeParam;
    const std::vector<T> a{1, 2, 3, 4};  // [1 2; 3 4]
    const std::vector<T> b{5, 6, 7, 8};  // [5 6; 7 8]; A * B = [19 22; 43 50]
    std::vector<T> c{1, 1, 2, 2};

    linalg::gemm<T>(Transpose::no, Transpose::no, 2, 2, 2, T{2}, a.data(), 2,
                    b.data(), 2, T{3}, c.data(), 2);

    EXPECT_EQ(c, (std::vector<T>{41, 47, 92, 106}));
}

/// @brief With `beta == 0` the old contents of `C` are never read: a NaN left
///   in an uninitialised scratch block must not reach the result.
TYPED_TEST(Gemm, ZeroBetaDoesNotReadC)
{
    using T = TypeParam;
    const std::vector<T> a{1, 2, 3, 4};
    const std::vector<T> b{5, 6, 7, 8};
    std::vector<T> c(4, std::numeric_limits<T>::quiet_NaN());

    linalg::gemm<T>(Transpose::no, Transpose::no, 2, 2, 2, T{1}, a.data(), 2,
                    b.data(), 2, T{0}, c.data(), 2);

    EXPECT_EQ(c, (std::vector<T>{19, 22, 43, 50}));
}

/// @brief An inner dimension of zero is an empty sum: `C` becomes `beta * C`.
TYPED_TEST(Gemm, ZeroInnerDimensionScalesC)
{
    using T = TypeParam;
    const std::vector<T> a(1, T{99});  // never read
    const std::vector<T> b(3, T{99});  // never read
    std::vector<T> c{2, 4, 6, 8, 10, 12};

    linalg::gemm<T>(Transpose::no, Transpose::no, 2, 3, 0, T{7}, a.data(), 1,
                    b.data(), 3, T{0.5}, c.data(), 3);

    EXPECT_EQ(c, (std::vector<T>{1, 2, 3, 4, 5, 6}));
}

/// @brief An empty result -- no rows, or no columns -- writes nothing.
TYPED_TEST(Gemm, EmptyResultWritesNothing)
{
    using T = TypeParam;
    const std::vector<T> a(6, T{1});
    const std::vector<T> b(6, T{1});
    std::vector<T> c(6, T{-3});

    linalg::gemm<T>(Transpose::no, Transpose::no, 0, 3, 2, T{1}, a.data(), 2,
                    b.data(), 3, T{0}, c.data(), 3);
    linalg::gemm<T>(Transpose::no, Transpose::no, 2, 0, 3, T{1}, a.data(), 3,
                    b.data(), 1, T{0}, c.data(), 1);

    EXPECT_EQ(c, std::vector<T>(6, T{-3}));
}

/// @brief Leading dimensions larger than the logical widths: a block of rows
///   of `A`, a column range of a wider `B` -- the laws of one class within all
///   the laws of a channel -- and a padded `C` whose padding stays untouched.
TYPED_TEST(Gemm, HonoursLeadingDimensions)
{
    using T = TypeParam;
    constexpr std::size_t m = 2;
    constexpr std::size_t n = 3;
    constexpr std::size_t k = 4;
    constexpr std::size_t lda = 6;  // A sits in the left of a 2 x 6 buffer
    constexpr std::size_t ldb = 7;  // B is columns [2, 5) of a 4 x 7 matrix
    constexpr std::size_t first = 2;
    constexpr std::size_t ldc = 5;  // C has two padding columns per row
    constexpr T padding = T{-77};

    const std::vector<T> a_buffer = smallIntegers<T>(m * lda, 2);
    const std::vector<T> b_buffer = smallIntegers<T>(k * ldb, 5);
    std::vector<T> c(m * ldc, padding);
    std::vector<T> expected = c;

    referenceGemm<T>(Transpose::no, Transpose::no, m, n, k, T{1},
                     a_buffer.data(), lda, b_buffer.data() + first, ldb, T{0},
                     expected.data(), ldc);
    linalg::gemm<T>(Transpose::no, Transpose::no, m, n, k, T{1},
                    a_buffer.data(), lda, b_buffer.data() + first, ldb, T{0},
                    c.data(), ldc);

    EXPECT_EQ(c, expected);
    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t j = n; j < ldc; ++j)
        {
            EXPECT_EQ(c[i * ldc + j], padding)
                << "padding at " << i << ", " << j;
        }
    }
}

/// @brief One channel of an `(m, l, n_laws)` law tensor is a contiguous
///   `l x n_laws` matrix with leading dimension `n_laws`, and goes into gemm
///   without a copy (rule 2 of "The ALTX file").
TYPED_TEST(Gemm, TakesAChannelOfALawTensor)
{
    using T = TypeParam;
    constexpr std::size_t channels = 3;
    constexpr std::size_t l = 4;
    constexpr std::size_t laws = 5;
    constexpr std::size_t rows = 2;

    altx::Tensor<T> P{channels, l, laws};
    for (std::size_t c = 0; c < channels; ++c)
    {
        for (std::size_t i = 0; i < l; ++i)
        {
            for (std::size_t j = 0; j < laws; ++j)
            {
                P(c, i, j) =
                    static_cast<T>(static_cast<int>((7 * c + 3 * i + j) % 9)) -
                    T{4};
            }
        }
    }
    const std::vector<T> windows = smallIntegers<T>(rows * l, 3);

    for (std::size_t c = 0; c < channels; ++c)
    {
        const T *channel = P.data() + c * l * laws;
        std::vector<T> result(rows * laws);
        std::vector<T> expected(rows * laws);
        referenceGemm<T>(Transpose::no, Transpose::no, rows, laws, l, T{1},
                         windows.data(), l, channel, laws, T{0},
                         expected.data(), laws);
        linalg::gemm<T>(Transpose::no, Transpose::no, rows, laws, l, T{1},
                        windows.data(), l, channel, laws, T{0}, result.data(),
                        laws);
        EXPECT_EQ(result, expected) << "channel " << c;
    }
}

// --- syevd ------------------------------------------------------------------

/// @brief The eigenproblem tests, run for `float` and `double`.
/// @tparam T The scalar type.
template <typename T>
class Syevd : public ::testing::Test
{
};
TYPED_TEST_SUITE(Syevd, Scalars);

/// @brief The queried workspace is at least the minimum the LAPACK
///   documentation of `?syevd` gives for `jobz = 'V'`, for every window length
///   the algorithm uses and beyond -- starting at `n = 0`, which LAPACK
///   rejects as an illegal argument unless the leading dimension is still at
///   least 1.
TYPED_TEST(Syevd, WorkspaceQueryMeetsTheDocumentedMinimum)
{
    using T = TypeParam;
    for (std::size_t n = 0; n <= 16; ++n)
    {
        const linalg::SyevdWorkspaceSize size =
            linalg::syevdWorkspaceSize<T>(n);
        const linalg::SyevdWorkspaceSize minimum = documentedMinimum(n);
        EXPECT_GE(size.reals, minimum.reals) << "n = " << n;
        EXPECT_GE(size.integers, minimum.integers) << "n = " << n;
    }
}

/// @brief The documented minimum is enough. The query may ask for more, but
///   the minimum is what `syevd` can check without asking LAPACK, so it is
///   the bound below which it refuses.
TYPED_TEST(Syevd, DocumentedMinimumWorkspaceIsEnough)
{
    using T = TypeParam;
    for (std::size_t n = 1; n <= 10; ++n)
    {
        const linalg::SyevdWorkspaceSize minimum = documentedMinimum(n);
        std::vector<T> work(minimum.reals);
        std::vector<linalg::LapackInt> iwork(minimum.integers);
        const std::vector<T> matrix =
            randomSymmetric<T>(n, 300 + static_cast<unsigned>(n));
        std::vector<T> vectors = matrix;
        std::vector<T> values(n);

        ASSERT_TRUE(linalg::syevd<T>(n, vectors.data(), values.data(),
                                     std::span<T>(work),
                                     std::span<linalg::LapackInt>(iwork)))
            << "n = " << n;
        expectEigendecomposition<T>(n, matrix, vectors, values);
    }
}

/// @brief A diagonal matrix: the eigenvalues are its diagonal in **ascending
///   signed** order -- so the smallest in absolute value, the one the
///   algorithm wants, need not come first -- and the vectors are unit vectors.
TYPED_TEST(Syevd, DiagonalMatrixGivesSortedDiagonal)
{
    using T = TypeParam;
    const std::vector<T> matrix{-5, 0, 0, 0, T{0.5}, 0, 0, 0, 4};
    std::vector<T> vectors;
    std::vector<T> values;

    ASSERT_TRUE(solve<T>(3, matrix, vectors, values));

    const T tol = tolerance<T>(3, T{5});
    EXPECT_NEAR(values[0], T{-5}, tol);
    EXPECT_NEAR(values[1], T{0.5}, tol);
    EXPECT_NEAR(values[2], T{4}, tol);
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            EXPECT_NEAR(std::abs(vectors[i * 3 + j]), i == j ? T{1} : T{0}, tol)
                << "vector " << i << ", component " << j;
        }
    }
}

/// @brief A matrix built as `V diag(9, 18, 36) V^T` with the eigenvectors
///   `(2, -2, 1)/3`, `(1, 2, 2)/3` and `(2, 1, -2)/3`, so integer-valued. No
///   choice of signs makes that `V` symmetric (unlike every `2 x 2` one), so a
///   transposed result -- components where vectors were meant -- is caught:
///   vector `i` must be the contiguous run starting at `a[i * n]`.
TYPED_TEST(Syevd, EigenvectorsAreContiguousRuns)
{
    using T = TypeParam;
    const std::vector<T> matrix{22, 8, -10, 8, 16, -2, -10, -2, 25};
    std::vector<T> vectors;
    std::vector<T> values;

    ASSERT_TRUE(solve<T>(3, matrix, vectors, values));

    const T tol = tolerance<T>(3, T{25});
    EXPECT_NEAR(values[0], T{9}, tol);
    EXPECT_NEAR(values[1], T{18}, tol);
    EXPECT_NEAR(values[2], T{36}, tol);

    const std::vector<std::vector<T>> expected{
        {T{2} / 3, T{-2} / 3, T{1} / 3},
        {T{1} / 3, T{2} / 3, T{2} / 3},
        {T{2} / 3, T{1} / 3, T{-2} / 3},
    };
    for (std::size_t i = 0; i < 3; ++i)
    {
        // Up to sign: compare the run and its negation, keep the closer.
        T same = 0;
        T flipped = 0;
        for (std::size_t j = 0; j < 3; ++j)
        {
            same =
                std::max(same, std::abs(vectors[i * 3 + j] - expected[i][j]));
            flipped = std::max(flipped,
                               std::abs(vectors[i * 3 + j] + expected[i][j]));
        }
        EXPECT_LE(std::min(same, flipped), tol) << "vector " << i;
    }
}

/// @brief The second-difference matrix `[2 -1 0; -1 2 -1; 0 -1 2]`, whose
///   eigenpairs are known in closed form.
TYPED_TEST(Syevd, KnownMatrixGivesKnownEigenpairs)
{
    using T = TypeParam;
    const std::vector<T> matrix{2, -1, 0, -1, 2, -1, 0, -1, 2};
    std::vector<T> vectors;
    std::vector<T> values;

    ASSERT_TRUE(solve<T>(3, matrix, vectors, values));

    const T root2 = std::sqrt(T{2});
    const T tol = tolerance<T>(3, T{2});
    EXPECT_NEAR(values[0], T{2} - root2, tol);
    EXPECT_NEAR(values[1], T{2}, tol);
    EXPECT_NEAR(values[2], T{2} + root2, tol);

    const std::vector<std::vector<T>> expected{
        {T{0.5}, root2 / 2, T{0.5}},
        {1 / root2, T{0}, -1 / root2},
        {T{0.5}, -root2 / 2, T{0.5}},
    };
    for (std::size_t i = 0; i < 3; ++i)
    {
        // Up to sign: fix it by the first component, which is non-zero here.
        const T sign = vectors[i * 3] < 0 ? T{-1} : T{1};
        for (std::size_t j = 0; j < 3; ++j)
        {
            EXPECT_NEAR(sign * vectors[i * 3 + j], expected[i][j], tol)
                << "vector " << i << ", component " << j;
        }
    }
    expectEigendecomposition<T>(3, matrix, vectors, values);
}

/// @brief The `1 x 1` case: the eigenvalue is the entry, the vector is `+-1`.
TYPED_TEST(Syevd, OneByOne)
{
    using T = TypeParam;
    const std::vector<T> matrix{-7};
    std::vector<T> vectors;
    std::vector<T> values;

    ASSERT_TRUE(solve<T>(1, matrix, vectors, values));

    EXPECT_EQ(values[0], T{-7});
    EXPECT_EQ(std::abs(vectors[0]), T{1});
}

/// @brief Orders 0 and 1 need one element of each workspace, not what the
///   `n > 1` formula gives (9 reals and 8 integers at `n = 1`): exactly one of
///   each succeeds, and an empty span of either kind is refused.
TYPED_TEST(Syevd, SmallOrdersNeedOneElementOfEach)
{
    using T = TypeParam;
    for (const std::size_t n : {std::size_t{0}, std::size_t{1}})
    {
        const std::vector<T> matrix(1, T{-7});

        {
            std::vector<T> work(1);
            std::vector<linalg::LapackInt> iwork(1);
            std::vector<T> a = matrix;
            std::vector<T> values(1, T{0});
            EXPECT_TRUE(linalg::syevd<T>(n, a.data(), values.data(),
                                         std::span<T>(work),
                                         std::span<linalg::LapackInt>(iwork)))
                << "n = " << n;
        }
        {
            std::vector<linalg::LapackInt> iwork(1);
            std::vector<T> a = matrix;
            std::vector<T> values(1, T{0});
            EXPECT_FALSE(linalg::syevd<T>(n, a.data(), values.data(),
                                          std::span<T>{},
                                          std::span<linalg::LapackInt>(iwork)))
                << "n = " << n << ", no real workspace";
            EXPECT_EQ(a, matrix);
        }
        {
            std::vector<T> work(1);
            std::vector<T> a = matrix;
            std::vector<T> values(1, T{0});
            EXPECT_FALSE(linalg::syevd<T>(n, a.data(), values.data(),
                                          std::span<T>(work),
                                          std::span<linalg::LapackInt>{}))
                << "n = " << n << ", no integer workspace";
            EXPECT_EQ(a, matrix);
        }
    }
}

/// @brief An empty matrix is a trivial success, not an illegal argument: an
///   MPI rank may own no windows at all. Nothing is written -- there is no
///   element to write -- so a one-element buffer behind each pointer keeps
///   its sentinel.
TYPED_TEST(Syevd, EmptyMatrixSucceedsAndWritesNothing)
{
    using T = TypeParam;
    const linalg::SyevdWorkspaceSize size = linalg::syevdWorkspaceSize<T>(0);
    std::vector<T> work(size.reals);
    std::vector<linalg::LapackInt> iwork(size.integers);
    constexpr T sentinel = T{-123};
    std::vector<T> a(1, sentinel);
    std::vector<T> values(1, sentinel);

    EXPECT_TRUE(linalg::syevd<T>(0, a.data(), values.data(), std::span<T>(work),
                                 std::span<linalg::LapackInt>(iwork)));
    EXPECT_EQ(a[0], sentinel);
    EXPECT_EQ(values[0], sentinel);
}

/// @brief An order LAPACK's integer cannot hold is rejected by the query with
///   an altx::Error -- before LAPACK sees a wrapped, possibly negative, `n`.
TYPED_TEST(Syevd, WorkspaceQueryRejectsAnOrderLapackCannotHold)
{
    using T = TypeParam;
    const std::size_t too_large =
        static_cast<std::size_t>(
            std::numeric_limits<linalg::LapackInt>::max()) +
        1;
    EXPECT_THROW(static_cast<void>(linalg::syevdWorkspaceSize<T>(too_large)),
                 altx::Error);
    EXPECT_THROW(static_cast<void>(linalg::syevdWorkspaceSize<T>(
                     std::numeric_limits<std::size_t>::max())),
                 altx::Error);
}

/// @brief An order LAPACK's integer cannot hold makes syevd() return `false`
///   without touching anything -- not solve some other, smaller problem. The
///   buffers are one element long; nothing may be read or written through
///   them.
TYPED_TEST(Syevd, RejectsAnOrderLapackCannotHold)
{
    using T = TypeParam;
    constexpr T sentinel = T{-123};
    std::vector<T> a(1, sentinel);
    std::vector<T> values(1, sentinel);
    std::vector<T> work(1);
    std::vector<linalg::LapackInt> iwork(1);
    const std::size_t too_large =
        static_cast<std::size_t>(
            std::numeric_limits<linalg::LapackInt>::max()) +
        1;

    for (const std::size_t n :
         {too_large, std::numeric_limits<std::size_t>::max()})
    {
        EXPECT_FALSE(linalg::syevd<T>(n, a.data(), values.data(),
                                      std::span<T>(work),
                                      std::span<linalg::LapackInt>(iwork)))
            << "n = " << n;
        EXPECT_EQ(a[0], sentinel);
        EXPECT_EQ(values[0], sentinel);
    }
}

/// @brief Random symmetric matrices of every order the algorithm can produce,
///   `l = 1..8` and a little beyond: `S v = lambda v`, orthonormal vectors,
///   ascending values summing to the trace -- all with a workspace of exactly
///   the queried size.
TYPED_TEST(Syevd, RandomSymmetricMatrices)
{
    using T = TypeParam;
    for (std::size_t n = 1; n <= 10; ++n)
    {
        for (unsigned seed = 0; seed < 5; ++seed)
        {
            const std::vector<T> matrix =
                randomSymmetric<T>(n, 1000 * static_cast<unsigned>(n) + seed);
            std::vector<T> vectors;
            std::vector<T> values;

            ASSERT_TRUE(solve<T>(n, matrix, vectors, values))
                << "n = " << n << ", seed = " << seed;
            expectEigendecomposition<T>(n, matrix, vectors, values);
        }
    }
}

/// @brief One workspace serves many calls, as the per-thread workspace of
///   `SymEigenSolver` will: nothing left in it by one call disturbs the next.
TYPED_TEST(Syevd, WorkspaceIsReusable)
{
    using T = TypeParam;
    constexpr std::size_t n = 6;
    const linalg::SyevdWorkspaceSize size = linalg::syevdWorkspaceSize<T>(n);
    std::vector<T> work(size.reals);
    std::vector<linalg::LapackInt> iwork(size.integers);

    for (unsigned seed = 0; seed < 4; ++seed)
    {
        const std::vector<T> matrix = randomSymmetric<T>(n, 77 + seed);
        std::vector<T> vectors = matrix;
        std::vector<T> values(n);
        ASSERT_TRUE(linalg::syevd<T>(n, vectors.data(), values.data(),
                                     std::span<T>(work),
                                     std::span<linalg::LapackInt>(iwork)))
            << "seed = " << seed;
        expectEigendecomposition<T>(n, matrix, vectors, values);
    }
}

/// @brief A workspace below the documented minimum is a failure, reported by
///   the return value before LAPACK is called -- so the matrix and the
///   eigenvalues are left exactly as they were, and LAPACK's `xerbla` never
///   runs. (The *queried* size may be larger than the minimum; between the
///   two, LAPACK accepts the call, so that is not a failure.)
TYPED_TEST(Syevd, TooSmallWorkspaceFailsWithoutTouchingTheMatrix)
{
    using T = TypeParam;
    constexpr std::size_t n = 4;
    const linalg::SyevdWorkspaceSize size = documentedMinimum(n);
    const std::vector<T> matrix = randomSymmetric<T>(n, 5);
    constexpr T untouched = T{-123};

    {
        std::vector<T> work(size.reals - 1);
        std::vector<linalg::LapackInt> iwork(size.integers);
        std::vector<T> a = matrix;
        std::vector<T> values(n, untouched);
        EXPECT_FALSE(linalg::syevd<T>(n, a.data(), values.data(),
                                      std::span<T>(work),
                                      std::span<linalg::LapackInt>(iwork)));
        EXPECT_EQ(a, matrix);
        EXPECT_EQ(values, std::vector<T>(n, untouched));
    }
    {
        std::vector<T> work(size.reals);
        std::vector<linalg::LapackInt> iwork(size.integers - 1);
        std::vector<T> a = matrix;
        std::vector<T> values(n, untouched);
        EXPECT_FALSE(linalg::syevd<T>(n, a.data(), values.data(),
                                      std::span<T>(work),
                                      std::span<linalg::LapackInt>(iwork)));
        EXPECT_EQ(a, matrix);
        EXPECT_EQ(values, std::vector<T>(n, untouched));
    }
}

/// @brief A workspace larger than needed is fine: only a lower bound matters.
TYPED_TEST(Syevd, LargerWorkspaceIsAccepted)
{
    using T = TypeParam;
    constexpr std::size_t n = 5;
    const linalg::SyevdWorkspaceSize size = linalg::syevdWorkspaceSize<T>(n);
    std::vector<T> work(2 * size.reals + 3);
    std::vector<linalg::LapackInt> iwork(2 * size.integers + 3);
    const std::vector<T> matrix = randomSymmetric<T>(n, 11);
    std::vector<T> vectors = matrix;
    std::vector<T> values(n);

    ASSERT_TRUE(linalg::syevd<T>(n, vectors.data(), values.data(),
                                 std::span<T>(work),
                                 std::span<linalg::LapackInt>(iwork)));
    expectEigendecomposition<T>(n, matrix, vectors, values);
}

}  // namespace
