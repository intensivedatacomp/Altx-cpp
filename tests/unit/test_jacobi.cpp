/// @file
/// @brief The hand-written eigensolver, `backend/cpu/Jacobi.hpp`, on matrices
///   whose answer is known: altx::backend::cpu::linalg::jacobiRotation and
///   altx::backend::cpu::linalg::jacobiEigen.
///
/// The cyclic Jacobi iteration is the fast path of the eigenproblem
/// (DevelopmentPlan.md, "The eigenproblem: LAPACK is the wrong tool at this
/// size"; milestone 2, item 14). The comparison against LAPACK is a file of its
/// own, test_eigen_differential.cpp; here every expectation is worked out
/// independently of any solver. What is pinned:
///
///   * **One rotation** annihilates its off-diagonal element, is orthogonal,
///     and is the *smaller* of the two that do so, `|t| <= 1` -- the choice
///     the convergence of the iteration rests on. Nothing to annihilate gives
///     exactly the identity.
///   * **The decomposition** has the output contract of `linalg::syevd`:
///     eigenvalues in ascending signed order, the orthonormal eigenvector of
///     `w[i]` at `v[i * n .. i * n + n)`. The sign of a vector is not pinned;
///     that is what altx::backend::cpu::canonicalizeSign is for.
///   * **Degenerate matrices converge**: zero, repeated eigenvalues, a zero
///     diagonal, a constant window.
///   * **Scale does not matter**, even where the square of an element would
///     overflow, or underflow to zero and look converged.
///   * **A non-finite matrix returns `false`**, in finite time, wherever the
///     bad element sits.
///
/// Both functions are templates on the scalar type, so every test runs for
/// `float` and `double` whatever `ALTX_SCALAR` is.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#include "backend/cpu/Jacobi.hpp"

namespace
{

namespace linalg = altx::backend::cpu::linalg;

// --- Compile-time properties ------------------------------------------------

// The kernel runs once per window in the training loop and must be able to
// become device code: no exception, and a plain value for the rotation.
static_assert(noexcept(linalg::jacobiRotation(1.0, 2.0, 0.5)));
static_assert(noexcept(linalg::jacobiRotation(1.0F, 2.0F, 0.5F)));
static_assert(noexcept(linalg::jacobiEigen<double>(0, nullptr, nullptr,
                                                   nullptr)));
static_assert(noexcept(linalg::jacobiEigen<float>(0, nullptr, nullptr,
                                                  nullptr)));
static_assert(std::is_same_v<decltype(linalg::jacobiEigen<double>(
                                 0, nullptr, nullptr, nullptr)),
                             bool>);
static_assert(std::is_same_v<decltype(linalg::jacobiRotation(1.0, 2.0, 0.5)),
                             linalg::JacobiRotation<double>>);
static_assert(std::is_trivially_copyable_v<linalg::JacobiRotation<float>>);
static_assert(std::is_trivially_copyable_v<linalg::JacobiRotation<double>>);

// --- Helpers -----------------------------------------------------------------

/// @brief The scalar types every test runs for.
using Scalars = ::testing::Types<float, double>;

/// @brief An explicit conversion that is never reported as useless, being in a
///   template.
/// @tparam To The target type.
/// @tparam From The source type.
/// @param value The value to convert.
/// @return @p value as a @p To.
template <typename To, typename From>
constexpr To as(From value) noexcept
{
    return static_cast<To>(value);
}

/// @brief The comparison tolerance for unit-scale quantities.
/// @tparam T The scalar type.
/// @return `64 * epsilon`, as a `double`, the type EXPECT_NEAR compares in.
template <typename T>
constexpr double tolerance() noexcept
{
    return 64 * as<double>(std::numeric_limits<T>::epsilon());
}

/// @brief An eigendecomposition as jacobiEigen returned it.
/// @tparam T The scalar type.
template <typename T>
struct Decomposition
{
    /// What the function returned.
    bool converged = false;
    /// The eigenvalues.
    std::vector<T> w;
    /// The eigenvectors, vector `i` at `[i * n, i * n + n)`.
    std::vector<T> v;
};

/// @brief Decomposes a copy of a matrix. The outputs start out as NaN, so an
///   element the kernel forgets to write fails every later check.
/// @tparam T The scalar type.
/// @param matrix The symmetric matrix, `n x n`.
/// @param n The order.
/// @return The decomposition.
template <typename T>
Decomposition<T> decompose(std::vector<T> matrix, std::size_t n)
{
    const T nan = std::numeric_limits<T>::quiet_NaN();
    Decomposition<T> result{false, std::vector<T>(n, nan),
                            std::vector<T>(n * n, nan)};
    result.converged = linalg::jacobiEigen<T>(n, matrix.data(), result.w.data(),
                                              result.v.data());
    return result;
}

/// @brief A diagonal matrix.
/// @tparam T The scalar type.
/// @param diagonal The diagonal entries.
/// @return The matrix.
template <typename T>
std::vector<T> diagonalMatrix(const std::vector<T> &diagonal)
{
    const std::size_t n = diagonal.size();
    std::vector<T> matrix(n * n, T{0});
    for (std::size_t i = 0; i < n; ++i)
    {
        matrix[i * n + i] = diagonal[i];
    }
    return matrix;
}

/// @brief The matrix `sum lambda_i q_i q_i^T` with `q_i` the rows of the
///   symmetric orthogonal `(1/7) [[2, 3, 6], [3, -6, 2], [6, 2, -3]]`.
/// @tparam T The scalar type.
/// @param values The three eigenvalues, in the order of the rows.
/// @return The `3 x 3` matrix, accumulated in `double` and rounded once.
template <typename T>
std::vector<T> fromSevenths(const std::vector<double> &values)
{
    const std::vector<double> q{2, 3, 6, 3, -6, 2, 6, 2, -3};
    std::vector<T> matrix(9);
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            double sum = 0.0;
            for (std::size_t p = 0; p < 3; ++p)
            {
                sum += values[p] * q[p * 3 + i] * q[p * 3 + j];
            }
            matrix[i * 3 + j] = as<T>(sum / 49.0);
        }
    }
    return matrix;
}

/// @brief Expects eigenvalue @p index to be @p value and its vector to be
///   @p vector up to sign.
/// @tparam T The scalar type.
/// @param result The decomposition.
/// @param index Which eigenpair, counted in ascending order.
/// @param value The expected eigenvalue.
/// @param vector The expected unit eigenvector, in either sign.
template <typename T>
void expectEigenpair(const Decomposition<T> &result, std::size_t index,
                     double value, const std::vector<double> &vector)
{
    const std::size_t n = result.w.size();
    ASSERT_EQ(vector.size(), n);
    EXPECT_NEAR(as<double>(result.w[index]), value,
                tolerance<T>() * std::max(1.0, std::abs(value)))
        << "eigenvalue " << index;
    double dot = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        dot += as<double>(result.v[index * n + i]) * vector[i];
    }
    const double sign = dot < 0.0 ? -1.0 : 1.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        EXPECT_NEAR(sign * as<double>(result.v[index * n + i]), vector[i],
                    tolerance<T>())
            << "eigenvector " << index << ", component " << i;
    }
}

/// @brief Expects a decomposition to be one: converged, ascending, orthonormal
///   and satisfying `A v = w v`. Holds for repeated eigenvalues too, whose
///   individual vectors are arbitrary.
/// @tparam T The scalar type.
/// @param matrix The matrix that was decomposed.
/// @param result Its decomposition.
/// @param scale The magnitude of the matrix, multiplying the tolerance.
template <typename T>
void expectDecomposes(const std::vector<T> &matrix,
                      const Decomposition<T> &result, double scale)
{
    const std::size_t n = result.w.size();
    ASSERT_TRUE(result.converged);
    EXPECT_TRUE(std::is_sorted(result.w.begin(), result.w.end()));
    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            double dot = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                dot += as<double>(result.v[p * n + i]) *
                       as<double>(result.v[q * n + i]);
            }
            EXPECT_NEAR(dot, p == q ? 1.0 : 0.0, tolerance<T>())
                << "vectors " << p << " and " << q;
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            double product = 0.0;
            for (std::size_t j = 0; j < n; ++j)
            {
                product += as<double>(matrix[i * n + j]) *
                           as<double>(result.v[p * n + j]);
            }
            EXPECT_NEAR(
                product,
                as<double>(result.w[p]) * as<double>(result.v[p * n + i]),
                tolerance<T>() * scale)
                << "residual of pair " << p << ", component " << i;
        }
    }
}

// --- One rotation ------------------------------------------------------------

/// @brief Tests of jacobiRotation, for both scalar types.
/// @tparam T The scalar type.
template <typename T>
class JacobiRotationTest : public ::testing::Test
{
};
TYPED_TEST_SUITE(JacobiRotationTest, Scalars);

/// @brief `J^T A J` with `J = [[c, s], [-s, c]]` is diagonal, and its diagonal
///   is `app - t * apq`, `aqq + t * apq` -- the update the sweep uses. `J` is
///   orthogonal, `t = s / c`, and `|t| <= 1`, for either order of the diagonal
///   and either sign of `apq`.
TYPED_TEST(JacobiRotationTest, AnnihilatesWithTheSmallerAngle)
{
    using T = TypeParam;
    struct Case
    {
        double app;
        double aqq;
        double apq;
    };
    for (const Case &m :
         {Case{1.0, 3.0, 0.5}, Case{3.0, 1.0, 0.5}, Case{1.0, 3.0, -0.5},
          Case{3.0, 1.0, -0.5}, Case{-2.0, 0.0, 4.0}, Case{0.0, 0.25, -4.0},
          Case{1.0, 1.0, 0.75}, Case{1.0, 2.0, 1e-3}})
    {
        SCOPED_TRACE(::testing::Message()
                     << m.app << ", " << m.aqq << ", " << m.apq);
        const linalg::JacobiRotation<T> rotation =
            linalg::jacobiRotation(as<T>(m.app), as<T>(m.aqq), as<T>(m.apq));
        const double c = as<double>(rotation.c);
        const double s = as<double>(rotation.s);
        const double t = as<double>(rotation.t);
        const double tol = 8 * tolerance<T>();

        EXPECT_NEAR(c * c + s * s, 1.0, tol);
        EXPECT_NEAR(t * c, s, tol);
        EXPECT_GT(c, 0.0);
        EXPECT_LE(std::abs(t), 1.0);

        EXPECT_NEAR((c * c - s * s) * m.apq + c * s * (m.app - m.aqq), 0.0,
                    tol);
        EXPECT_NEAR(c * c * m.app - 2 * c * s * m.apq + s * s * m.aqq,
                    m.app - t * m.apq, tol);
        EXPECT_NEAR(s * s * m.app + 2 * c * s * m.apq + c * c * m.aqq,
                    m.aqq + t * m.apq, tol);
    }
}

/// @brief Equal diagonal elements need a rotation by 45 degrees, not by none:
///   the sign of a zero difference has to count as one or minus one.
TYPED_TEST(JacobiRotationTest, EqualDiagonalRotatesByFortyFiveDegrees)
{
    using T = TypeParam;
    for (const double apq : {0.5, -0.5})
    {
        const linalg::JacobiRotation<T> rotation =
            linalg::jacobiRotation(T{2}, T{2}, as<T>(apq));
        EXPECT_NEAR(std::abs(as<double>(rotation.t)), 1.0, tolerance<T>());
        EXPECT_NEAR(as<double>(rotation.c), std::sqrt(0.5), tolerance<T>());
    }
}

/// @brief With nothing to annihilate the rotation is exactly the identity --
///   also for equal diagonal elements, where the formula would be `0 / 0`.
TYPED_TEST(JacobiRotationTest, ZeroOffDiagonalGivesIdentity)
{
    using T = TypeParam;
    for (const T aqq : {T{1}, T{5}, T{-5}})
    {
        const linalg::JacobiRotation<T> rotation =
            linalg::jacobiRotation(T{1}, aqq, T{0});
        EXPECT_EQ(rotation.c, T{1});
        EXPECT_EQ(rotation.s, T{0});
        EXPECT_EQ(rotation.t, T{0});
    }
}

/// @brief An off-diagonal element so small that intermediate quantities
///   overflow gives a rotation by practically nothing, not a NaN.
TYPED_TEST(JacobiRotationTest, TinyOffDiagonalDoesNotOverflow)
{
    using T = TypeParam;
    for (const T apq :
         {std::numeric_limits<T>::min(), std::numeric_limits<T>::denorm_min()})
    {
        const linalg::JacobiRotation<T> rotation =
            linalg::jacobiRotation(T{0}, T{4}, apq);
        EXPECT_EQ(rotation.c, T{1});
        EXPECT_NEAR(as<double>(rotation.s), 0.0, tolerance<T>());
        EXPECT_NEAR(as<double>(rotation.t), 0.0, tolerance<T>());
    }
}

// --- The decomposition of known matrices
// --------------------------------------

/// @brief Tests of jacobiEigen, for both scalar types.
/// @tparam T The scalar type.
template <typename T>
class JacobiEigenTest : public ::testing::Test
{
};
TYPED_TEST_SUITE(JacobiEigenTest, Scalars);

/// @brief Order 0 is a trivial success that touches nothing, as in `syevd`.
TYPED_TEST(JacobiEigenTest, OrderZeroSucceeds)
{
    EXPECT_TRUE(linalg::jacobiEigen<TypeParam>(0, nullptr, nullptr, nullptr));
}

/// @brief Order 1: the element is the eigenvalue and the vector is `{+-1}`.
TYPED_TEST(JacobiEigenTest, OrderOne)
{
    using T = TypeParam;
    for (const double value : {-2.5, 0.0, 3.0})
    {
        const Decomposition<T> result =
            decompose(std::vector<T>{as<T>(value)}, 1);
        ASSERT_TRUE(result.converged);
        expectEigenpair(result, 0, value, {1.0});
    }
}

/// @brief A diagonal matrix needs no rotation, but its eigenvalues still come
///   out in ascending signed order, each with its own unit vector.
TYPED_TEST(JacobiEigenTest, DiagonalMatrixIsSorted)
{
    using T = TypeParam;
    const Decomposition<T> result = decompose(
        diagonalMatrix(std::vector<T>{T{3}, T{-1}, as<T>(0.25), T{-7}}), 4);
    ASSERT_TRUE(result.converged);
    expectEigenpair(result, 0, -7.0, {0.0, 0.0, 0.0, 1.0});
    expectEigenpair(result, 1, -1.0, {0.0, 1.0, 0.0, 0.0});
    expectEigenpair(result, 2, 0.25, {0.0, 0.0, 1.0, 0.0});
    expectEigenpair(result, 3, 3.0, {1.0, 0.0, 0.0, 0.0});
}

/// @brief `[[2, 1], [1, 2]]`, whose diagonal elements are equal: eigenvalues 1
///   and 3, vectors at 45 degrees.
TYPED_TEST(JacobiEigenTest, TwoByTwoWithEqualDiagonal)
{
    using T = TypeParam;
    const Decomposition<T> result =
        decompose(std::vector<T>{T{2}, T{1}, T{1}, T{2}}, 2);
    ASSERT_TRUE(result.converged);
    const double h = std::sqrt(0.5);
    expectEigenpair(result, 0, 1.0, {h, -h});
    expectEigenpair(result, 1, 3.0, {h, h});
}

/// @brief A full `3 x 3` matrix with eigenvalues `{-5, 0.5, 2}` and vectors
///   `(2, 3, 6) / 7`, `(3, -6, 2) / 7`, `(6, 2, -3) / 7`. No component repeats
///   in a vector, so a transposed `v` cannot pass.
TYPED_TEST(JacobiEigenTest, KnownThreeByThree)
{
    using T = TypeParam;
    const Decomposition<T> result =
        decompose(fromSevenths<T>({0.5, 2.0, -5.0}), 3);
    ASSERT_TRUE(result.converged);
    expectEigenpair(result, 0, -5.0, {6.0 / 7, 2.0 / 7, -3.0 / 7});
    expectEigenpair(result, 1, 0.5, {2.0 / 7, 3.0 / 7, 6.0 / 7});
    expectEigenpair(result, 2, 2.0, {3.0 / 7, -6.0 / 7, 2.0 / 7});
}

// --- Degenerate matrices
// -------------------------------------------------------

/// @brief The zero matrix: every eigenvalue is zero, and the vectors are still
///   an orthonormal basis.
TYPED_TEST(JacobiEigenTest, ZeroMatrix)
{
    using T = TypeParam;
    const std::vector<T> matrix(16, T{0});
    expectDecomposes(matrix, decompose(matrix, 4), 1.0);
}

/// @brief A repeated eigenvalue, `{2, 2, -1}`: its two vectors are any
///   orthonormal pair of the right plane.
TYPED_TEST(JacobiEigenTest, RepeatedEigenvalue)
{
    using T = TypeParam;
    const std::vector<T> matrix = fromSevenths<T>({2.0, -1.0, 2.0});
    const Decomposition<T> result = decompose(matrix, 3);
    expectDecomposes(matrix, result, 2.0);
    expectEigenpair(result, 0, -1.0, {3.0 / 7, -6.0 / 7, 2.0 / 7});
    EXPECT_NEAR(as<double>(result.w[1]), 2.0, 2 * tolerance<T>());
    EXPECT_NEAR(as<double>(result.w[2]), 2.0, 2 * tolerance<T>());
}

/// @brief A zero diagonal, `ones - identity`: eigenvalues `-1` (three times)
///   and 3. A convergence test relative to the diagonal starts from zero here.
TYPED_TEST(JacobiEigenTest, ZeroDiagonal)
{
    using T = TypeParam;
    std::vector<T> matrix(16, T{1});
    for (std::size_t i = 0; i < 4; ++i)
    {
        matrix[i * 4 + i] = T{0};
    }
    const Decomposition<T> result = decompose(matrix, 4);
    expectDecomposes(matrix, result, 4.0);
    expectEigenpair(result, 3, 3.0, {0.5, 0.5, 0.5, 0.5});
    EXPECT_NEAR(as<double>(result.w[0]), -1.0, 4 * tolerance<T>());
    EXPECT_NEAR(as<double>(result.w[2]), -1.0, 4 * tolerance<T>());
}

/// @brief A constant window embeds into a multiple of the all-ones matrix, of
///   rank one: it converges for every order, with eigenvalue `2.5 n` and zeros
///   to rounding. Real data has flat stretches, so this input is common.
TYPED_TEST(JacobiEigenTest, ConstantWindow)
{
    using T = TypeParam;
    for (std::size_t n = 2; n <= 10; ++n)
    {
        SCOPED_TRACE(::testing::Message() << "n = " << n);
        const std::vector<T> matrix(n * n, as<T>(2.5));
        const Decomposition<T> result = decompose(matrix, n);
        const double largest = 2.5 * as<double>(n);
        expectDecomposes(matrix, result, largest);
        expectEigenpair(result, n - 1, largest,
                        std::vector<double>(n, 1.0 / std::sqrt(as<double>(n))));
    }
}

// --- Scale
// ---------------------------------------------------------------------

/// @brief Scaling the matrix by a power of two scales the eigenvalues and
///   leaves the vectors alone, even at a scale where the square of an element
///   is infinite or zero. A test on a sum of squares would never converge at
///   the first and converge at once, to the wrong vectors, at the second.
///
/// In `float` the lower scale is about `1e-24`, within reach of real data.
TYPED_TEST(JacobiEigenTest, ScaleDoesNotMatter)
{
    using T = TypeParam;
    const int exponent = std::numeric_limits<T>::max_exponent * 5 / 8;
    const std::vector<T> matrix = fromSevenths<T>({0.5, 2.0, -5.0});
    for (const int power : {-exponent, exponent})
    {
        SCOPED_TRACE(::testing::Message() << "scale 2^" << power);
        std::vector<T> scaled(matrix.size());
        std::transform(matrix.begin(), matrix.end(), scaled.begin(),
                       [power](T value) { return std::ldexp(value, power); });
        Decomposition<T> result = decompose(scaled, 3);
        ASSERT_TRUE(result.converged);
        for (T &value : result.w)
        {
            value = std::ldexp(value, -power);
        }
        expectEigenpair(result, 0, -5.0, {6.0 / 7, 2.0 / 7, -3.0 / 7});
        expectEigenpair(result, 1, 0.5, {2.0 / 7, 3.0 / 7, 6.0 / 7});
        expectEigenpair(result, 2, 2.0, {3.0 / 7, -6.0 / 7, 2.0 / 7});
    }
}

// --- Failure
// ---------------------------------------------------------------------

/// @brief An infinity or a NaN anywhere, on the diagonal or off it, returns
///   `false` instead of looping or passing a non-finite value on. The
///   otherwise diagonal matrix matters: with every off-diagonal element zero,
///   an infinite diagonal element looks converged.
TYPED_TEST(JacobiEigenTest, NonFiniteMatrixFails)
{
    using T = TypeParam;
    const std::size_t n = 3;
    for (const T bad : {std::numeric_limits<T>::infinity(),
                        -std::numeric_limits<T>::infinity(),
                        std::numeric_limits<T>::quiet_NaN()})
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = i; j < n; ++j)
            {
                std::vector<T> matrix =
                    diagonalMatrix(std::vector<T>{T{1}, T{2}, T{3}});
                matrix[i * n + j] = bad;
                matrix[j * n + i] = bad;
                EXPECT_FALSE(decompose(matrix, n).converged)
                    << bad << " at (" << i << ", " << j << ")";
            }
        }
    }
}

}  // namespace
