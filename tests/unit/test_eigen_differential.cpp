/// @file
/// @brief Jacobi against LAPACK: altx::backend::cpu::linalg::jacobiEigen
///   compared with altx::backend::cpu::linalg::syevd and with
///   altx::backend::cpu::SymEigenSolver.
///
/// The first of the plan's three differential tests (DevelopmentPlan.md, "Test
/// taxonomy"; "Two implementations, one interface, one differential test").
/// LAPACK is what Python reaches, so it is the correctness oracle. The inputs
/// are random symmetric matrices, and embeddings of random walks, which are
/// what the algorithm actually solves: `S[i][j] = x[i + j]`, constant along
/// anti-diagonals and dominated by one large eigenvalue.
///
/// Eigenvalues are always comparable, since a perturbation of the matrix moves
/// them by no more than its own size. Eigenvectors are not: theirs grows with
/// `1 / gap` ("Near-degenerate eigenvalues"). The laws are therefore compared
/// with a tolerance divided by the gap, leaving out the matrices the solver
/// itself reports as near-degenerate.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include "backend/cpu/Jacobi.hpp"
#include "backend/cpu/LinAlg.hpp"
#include "backend/cpu/SymEigenSolver.hpp"
#include "core/Real.hpp"

namespace
{

using altx::Real;
namespace cpu = altx::backend::cpu;
namespace linalg = altx::backend::cpu::linalg;

/// @brief Matrices tried for each order and each kind.
constexpr unsigned kSamples = 200;
/// @brief The largest order tried; the algorithm uses 3 to 8.
constexpr std::size_t kMaxOrder = 12;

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

/// @brief The tolerance relative to the size of the matrix.
/// @tparam T The scalar type.
/// @return `64 * epsilon`, as a `double`.
template <typename T>
constexpr double tolerance() noexcept
{
    return 64 * as<double>(std::numeric_limits<T>::epsilon());
}

/// @brief A random symmetric matrix, entries in `[-1, 1]`.
/// @tparam T The scalar type.
/// @param n The order.
/// @param generator The random generator.
/// @return The matrix.
template <typename T>
std::vector<T> randomSymmetric(std::size_t n, std::mt19937 &generator)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<T> matrix(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
        {
            matrix[i * n + j] = as<T>(uniform(generator));
            matrix[j * n + i] = matrix[i * n + j];
        }
    }
    return matrix;
}

/// @brief The embedding `S[i][j] = x[i + j]` of a random walk `x`.
/// @tparam T The scalar type.
/// @param n The order, `l`.
/// @param generator The random generator.
/// @return The matrix.
template <typename T>
std::vector<T> randomEmbedding(std::size_t n, std::mt19937 &generator)
{
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<T> window(2 * n - 1);
    double position = 5.0 * normal(generator);
    for (T &sample : window)
    {
        position += normal(generator);
        sample = as<T>(position);
    }
    std::vector<T> matrix(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            matrix[i * n + j] = window[i + j];
        }
    }
    return matrix;
}

/// @brief The Frobenius norm, which bounds every `|lambda|`.
/// @tparam T The scalar type.
/// @param matrix The matrix.
/// @return The norm.
template <typename T>
double frobeniusNorm(const std::vector<T> &matrix)
{
    double sum = 0.0;
    for (const T value : matrix)
    {
        sum += as<double>(value) * as<double>(value);
    }
    return std::sqrt(sum);
}

/// @brief Decomposes @p matrix with both solvers and compares: the eigenvalues
///   agree one by one, and the Jacobi vectors are orthonormal and satisfy
///   `A v = w v`.
/// @tparam T The scalar type.
/// @param matrix The symmetric matrix.
/// @param n The order.
template <typename T>
void expectAgreement(const std::vector<T> &matrix, std::size_t n)
{
    std::vector<T> jacobi_a = matrix;
    std::vector<T> jacobi_w(n);
    std::vector<T> v(n * n);
    ASSERT_TRUE(
        linalg::jacobiEigen<T>(n, jacobi_a.data(), jacobi_w.data(), v.data()));

    std::vector<T> lapack_a = matrix;
    std::vector<T> lapack_w(n);
    const linalg::SyevdWorkspaceSize size = linalg::syevdWorkspaceSize<T>(n);
    std::vector<T> work(size.reals);
    std::vector<linalg::LapackInt> iwork(size.integers);
    ASSERT_TRUE(
        linalg::syevd<T>(n, lapack_a.data(), lapack_w.data(), work, iwork));

    const double tol = tolerance<T>() * frobeniusNorm(matrix);
    for (std::size_t p = 0; p < n; ++p)
    {
        EXPECT_NEAR(as<double>(jacobi_w[p]), as<double>(lapack_w[p]), tol)
            << "eigenvalue " << p;
        for (std::size_t q = 0; q <= p; ++q)
        {
            double dot = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                dot += as<double>(v[p * n + i]) * as<double>(v[q * n + i]);
            }
            EXPECT_NEAR(dot, p == q ? 1.0 : 0.0, tolerance<T>())
                << "vectors " << p << " and " << q;
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            double product = 0.0;
            for (std::size_t j = 0; j < n; ++j)
            {
                product +=
                    as<double>(matrix[i * n + j]) * as<double>(v[p * n + j]);
            }
            EXPECT_NEAR(product,
                        as<double>(jacobi_w[p]) * as<double>(v[p * n + i]), tol)
                << "residual of pair " << p << ", component " << i;
        }
    }
}

/// @brief Compares the law -- the canonical vector of `argmin |lambda|` -- of
///   the Jacobi kernel with that of altx::backend::cpu::SymEigenSolver.
/// @param matrix The symmetric matrix.
/// @param solver The reference solver, of the matrix's order.
/// @return `true` if the laws were compared, `false` if the solver counted the
///   matrix as near-degenerate, so that the choice of law is arbitrary.
bool compareLaws(const std::vector<Real> &matrix, cpu::SymEigenSolver &solver)
{
    const std::size_t n = solver.order();
    std::vector<Real> expected(n);
    const std::size_t degenerate_before = solver.nearDegenerateCount();
    EXPECT_TRUE(solver.solve(matrix, expected));
    if (solver.nearDegenerateCount() != degenerate_before)
    {
        return false;
    }

    std::vector<Real> a = matrix;
    std::vector<Real> w(n);
    std::vector<Real> v(n * n);
    EXPECT_TRUE(linalg::jacobiEigen<Real>(n, a.data(), w.data(), v.data()));
    std::size_t chosen = 0;
    for (std::size_t i = 1; i < n; ++i)
    {
        if (std::abs(w[i]) < std::abs(w[chosen]))
        {
            chosen = i;
        }
    }
    const std::span<Real> law(v.data() + chosen * n, n);
    cpu::canonicalizeSign(law);

    // The distance to the next |lambda| is a lower bound on the distance to
    // the next lambda, which is what the perturbation of the vector scales
    // with.
    double gap = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (i != chosen)
        {
            gap = std::min(gap, as<double>(std::abs(w[i])) -
                                    as<double>(std::abs(w[chosen])));
        }
    }
    const double tol =
        tolerance<Real>() * std::max(1.0, frobeniusNorm(matrix) / gap);

    // The canonical sign is itself decided by rounding when two components
    // nearly tie for the largest magnitude, so the vectors are aligned first,
    // and the sign is compared only where the winner is clear.
    std::vector<double> magnitudes(n);
    double dot = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        magnitudes[i] = std::abs(as<double>(expected[i]));
        dot += as<double>(law[i]) * as<double>(expected[i]);
    }
    std::sort(magnitudes.rbegin(), magnitudes.rend());
    if (magnitudes[0] - magnitudes[1] > 2 * tol)
    {
        EXPECT_GT(dot, 0.0) << "the canonical signs differ";
    }
    const double sign = dot < 0.0 ? -1.0 : 1.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        EXPECT_NEAR(sign * as<double>(law[i]), as<double>(expected[i]), tol)
            << "component " << i << ", gap " << gap;
    }
    return true;
}

/// @brief Jacobi against `?syevd`, for both scalar types.
/// @tparam T The scalar type.
template <typename T>
class EigenDifferentialTest : public ::testing::Test
{
};
/// @brief The scalar types the decompositions are compared for.
using Scalars = ::testing::Types<float, double>;
TYPED_TEST_SUITE(EigenDifferentialTest, Scalars);

/// @brief Random symmetric matrices: every one converges and agrees.
TYPED_TEST(EigenDifferentialTest, RandomSymmetricMatricesAgree)
{
    for (std::size_t n = 1; n <= kMaxOrder; ++n)
    {
        std::mt19937 generator(as<unsigned>(n));
        for (unsigned sample = 0; sample < kSamples; ++sample)
        {
            SCOPED_TRACE(::testing::Message()
                         << "n = " << n << ", sample " << sample);
            expectAgreement(randomSymmetric<TypeParam>(n, generator), n);
        }
    }
}

/// @brief Embeddings of random walks, the matrices of the real algorithm.
TYPED_TEST(EigenDifferentialTest, RandomEmbeddingsAgree)
{
    for (std::size_t n = 1; n <= kMaxOrder; ++n)
    {
        std::mt19937 generator(as<unsigned>(100 + n));
        for (unsigned sample = 0; sample < kSamples; ++sample)
        {
            SCOPED_TRACE(::testing::Message()
                         << "n = " << n << ", sample " << sample);
            expectAgreement(randomEmbedding<TypeParam>(n, generator), n);
        }
    }
}

/// @brief Every window of seven samples from `{-1, 0, 1}`, embedded at order 4.
///
/// Quantised data does what random reals never do: diagonal elements that are
/// zero or cancel exactly, repeated eigenvalues, zero rows. A convergence test
/// whose scale can cancel to nearly nothing never finds such a matrix
/// converged.
TYPED_TEST(EigenDifferentialTest, SmallIntegerEmbeddingsAgree)
{
    using T = TypeParam;
    constexpr std::size_t n = 4;
    constexpr unsigned windows = 2187;  // 3^7
    for (unsigned code = 0; code < windows; ++code)
    {
        SCOPED_TRACE(::testing::Message() << "window " << code);
        std::vector<T> window(2 * n - 1);
        unsigned rest = code;
        for (T &sample : window)
        {
            sample = as<T>(as<int>(rest % 3U) - 1);
            rest /= 3U;
        }
        std::vector<T> matrix(n * n);
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                matrix[i * n + j] = window[i + j];
            }
        }
        expectAgreement(matrix, n);
    }
}

/// @brief Two windows that converge, but take 20 sweeps or more in `double`
///   where almost every other matrix takes fewer than 10. The sweep limit is
///   a guard against looping forever, and must not reject a matrix that is only
///   slow.
TYPED_TEST(EigenDifferentialTest, SlowlyConvergingEmbeddingsAgree)
{
    using T = TypeParam;
    const std::vector<std::vector<int>> windows{
        {0, -1, 1, 0, -1, -1, 0, -1, 1, 0, -1},
        {-1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, -1, -1}};
    for (const std::vector<int> &window : windows)
    {
        const std::size_t n = (window.size() + 1) / 2;
        SCOPED_TRACE(::testing::Message() << "n = " << n);
        std::vector<T> matrix(n * n);
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                matrix[i * n + j] = as<T>(window[i + j]);
            }
        }
        expectAgreement(matrix, n);
    }
}

/// @brief The laws agree with the reference solver's, in altx::Real, for both
///   kinds of matrix. Nearly all are compared: a random matrix is seldom
///   near-degenerate, so skipping many would mean the check is not one.
TEST(LawDifferentialTest, LawsAgreeWithTheReferenceSolver)
{
    for (std::size_t n = 2; n <= kMaxOrder; ++n)
    {
        std::mt19937 generator(as<unsigned>(200 + n));
        cpu::SymEigenSolver solver(n);
        unsigned compared = 0;
        for (unsigned sample = 0; sample < kSamples; ++sample)
        {
            SCOPED_TRACE(::testing::Message()
                         << "n = " << n << ", sample " << sample);
            compared += compareLaws(randomSymmetric<Real>(n, generator), solver)
                            ? 1U
                            : 0U;
            compared += compareLaws(randomEmbedding<Real>(n, generator), solver)
                            ? 1U
                            : 0U;
        }
        EXPECT_GT(compared, 2 * kSamples * 9 / 10) << "n = " << n;
    }
}

}  // namespace
