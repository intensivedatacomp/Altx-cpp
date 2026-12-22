/// @file
/// @brief The law of one window, `backend/cpu/SymEigenSolver.hpp`:
///   altx::backend::cpu::SymEigenSolver and
///   altx::backend::cpu::canonicalizeSign.
///
/// The solver is the LAPACK reference path of the eigenproblem
/// (DevelopmentPlan.md, milestone 2, item 13): it turns one symmetric `l x l`
/// embedding matrix into one law -- the unit eigenvector of the eigenvalue
/// smallest in **absolute** value -- and is what Python's `_get_law` does with
/// `torch.linalg.eigh`. One instance lives per thread and holds the `?syevd`
/// workspace ("Per-thread LAPACK workspace"). What is pinned:
///
///   * **The law** is the eigenvector of `argmin |lambda|`, not of the signed
///     minimum, wherever that eigenvalue sits in the spectrum. On an exact tie
///     the lower eigenvalue wins -- the first in ascending order, which is the
///     one `L.argmin()` picks in Python.
///   * **The canonical sign** ("Canonical sign"): the component of largest
///     magnitude is positive, ties going to the lowest index. The law of `S`
///     and of `-S` are the same vector, and so is the law of `D S D` for a
///     diagonal sign matrix `D`, up to `D` itself -- whatever sign LAPACK
///     happened to return.
///   * **The near-degeneracy counter** ("Near-degenerate eigenvalues"). A
///     window is counted when its two smallest absolute eigenvalues
///     `a <= b` satisfy `b - a <= gap * max|lambda|`: absolute values, because
///     that is what the selection compares, and relative to the largest one,
///     the scale of the rounding error -- so a rank-deficient window, whose
///     "zero" eigenvalues are pure rounding noise, is counted too. Such a
///     window still produces its law; the counter only reports it. The default
///     gap is `sqrt(epsilon)` of altx::Real.
///   * **No NaN leaves the solver** ("Numerical policy"). A non-finite input or
///     a LAPACK failure returns `false`, leaves the law untouched and is
///     counted as a failure; the caller then stores no law.
///   * **The workspace is reused** and leaks no state between calls; the input
///     matrix is read, never written; solving cannot throw, since it runs in
///     the training loop.
///   * **Construction validates**: order at least 1, gap finite and not
///     negative, with altx::ParameterError otherwise.
///
/// Everything says altx::Real, as all code above the BLAS wrapper does
/// ("Scalar type"), so tolerances are multiples of its epsilon. Messages are
/// checked for the offending values, never for exact wording.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "backend/cpu/LinAlg.hpp"
#include "backend/cpu/SymEigenSolver.hpp"
#include "core/Exceptions.hpp"
#include "core/Real.hpp"

namespace
{

using altx::Real;
using altx::backend::cpu::canonicalizeSign;
using altx::backend::cpu::SymEigenSolver;
namespace linalg = altx::backend::cpu::linalg;

/// @brief A matrix or a vector of the build's scalar type.
using Values = std::vector<Real>;

// --- Compile-time properties ------------------------------------------------

// Solving and canonicalising run inside the training loop, where no exception
// may escape (DevelopmentPlan.md, "Exceptions, but not everywhere").
static_assert(noexcept(std::declval<SymEigenSolver &>().solve(
    std::span<const Real>{}, std::span<Real>{})));
static_assert(noexcept(canonicalizeSign(std::span<Real>{})));
static_assert(std::is_same_v<decltype(std::declval<SymEigenSolver &>().solve(
                                 std::span<const Real>{}, std::span<Real>{})),
                             bool>);

// The accessors are cheap and cannot fail.
static_assert(noexcept(std::declval<const SymEigenSolver &>().order()));
static_assert(noexcept(std::declval<const SymEigenSolver &>().relativeGap()));
static_assert(
    noexcept(std::declval<const SymEigenSolver &>().nearDegenerateCount()));
static_assert(noexcept(std::declval<const SymEigenSolver &>().failureCount()));
static_assert(noexcept(std::declval<SymEigenSolver &>().resetCounts()));
static_assert(noexcept(SymEigenSolver::defaultRelativeGap()));
static_assert(
    std::is_same_v<decltype(SymEigenSolver::defaultRelativeGap()), Real>);
static_assert(std::is_same_v<decltype(std::declval<const SymEigenSolver &>()
                                          .nearDegenerateCount()),
                             std::size_t>);
static_assert(std::is_same_v<
              decltype(std::declval<const SymEigenSolver &>().failureCount()),
              std::size_t>);

// One solver per thread: it is handed to its thread by moving, which must not
// throw. An order is not silently a solver.
static_assert(std::is_nothrow_move_constructible_v<SymEigenSolver>);
static_assert(std::is_nothrow_move_assignable_v<SymEigenSolver>);
static_assert(!std::is_convertible_v<std::size_t, SymEigenSolver>);
static_assert(!std::is_default_constructible_v<SymEigenSolver>);

// --- Helpers -----------------------------------------------------------------

/// @brief An explicit conversion that is never reported as useless.
///
/// The tests are compiled with `ALTX_SCALAR` either `double` or `float`, so a
/// `static_cast<double>` of a altx::Real is useless in one build and its
/// absence an implicit promotion in the other; a cast in a template is
/// neither.
/// @tparam To The target type.
/// @tparam From The source type.
/// @param value The value to convert.
/// @return @p value as a @p To.
template <typename To, typename From>
constexpr To as(From value) noexcept
{
    return static_cast<To>(value);
}

/// @brief The comparison tolerance for unit-scale quantities: a small multiple
///   of the epsilon of altx::Real, so it serves `float` and `double` builds.
/// @return `64 * epsilon`, as a `double`, the type EXPECT_NEAR compares in.
constexpr double tolerance() noexcept
{
    return 64 * as<double>(std::numeric_limits<Real>::epsilon());
}

/// @brief A diagonal matrix, row-major.
/// @param diagonal The diagonal entries.
/// @return The `n x n` matrix with @p diagonal on its diagonal.
Values diagonalMatrix(const std::vector<double> &diagonal)
{
    const std::size_t n = diagonal.size();
    Values matrix(n * n, Real{0});
    for (std::size_t i = 0; i < n; ++i)
    {
        matrix[i * n + i] = as<Real>(diagonal[i]);
    }
    return matrix;
}

/// @brief The symmetric matrix with the given eigenpairs, `sum lambda_i q_i
///   q_i^T`, accumulated in `double` and rounded once.
/// @param vectors Orthonormal eigenvectors, each of length `n`.
/// @param values One eigenvalue per vector.
/// @return The `n x n` matrix, row-major.
Values fromEigenpairs(const std::vector<std::vector<double>> &vectors,
                      const std::vector<double> &values)
{
    const std::size_t n = vectors.front().size();
    Values matrix(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            double sum = 0.0;
            for (std::size_t p = 0; p < vectors.size(); ++p)
            {
                sum += values[p] * vectors[p][i] * vectors[p][j];
            }
            matrix[i * n + j] = as<Real>(sum);
        }
    }
    return matrix;
}

/// @brief The columns of the symmetric orthogonal matrix `(1/7) [[2, 3, 6],
///   [3, -6, 2], [6, 2, -3]]`, from `2^2 + 3^2 + 6^2 = 7^2`.
///
/// No vector has two components of equal magnitude, so the canonical sign of
/// each is decided by a clear margin, not by rounding.
/// @return The three orthonormal vectors.
std::vector<std::vector<double>> sevenths()
{
    return {{2.0 / 7, 3.0 / 7, 6.0 / 7},
            {3.0 / 7, -6.0 / 7, 2.0 / 7},
            {6.0 / 7, 2.0 / 7, -3.0 / 7}};
}

/// @brief A random symmetric `n x n` matrix, row-major, entries in `[-1, 1]`.
/// @param n The order.
/// @param seed The generator seed, fixed by the caller so failures reproduce.
/// @return The matrix; equal to its transpose element by element.
Values randomSymmetric(std::size_t n, unsigned seed)
{
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    Values matrix(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
        {
            matrix[i * n + j] = as<Real>(uniform(generator));
            matrix[j * n + i] = matrix[i * n + j];
        }
    }
    return matrix;
}

/// @brief Solves @p matrix and returns the law, recording a test failure if
///   the solver refuses.
/// @param solver The solver; its order is the matrix order.
/// @param matrix The symmetric matrix, row-major.
/// @return The law; NaN-filled if the solve failed, so later checks fail too.
Values lawOf(SymEigenSolver &solver, const Values &matrix)
{
    Values law(solver.order(), std::numeric_limits<Real>::quiet_NaN());
    EXPECT_TRUE(solver.solve(matrix, law));
    return law;
}

/// @brief Expects two vectors to agree element by element.
/// @param actual The computed vector.
/// @param expected The expected vector.
/// @param tol The absolute tolerance per element.
void expectVectorNear(const Values &actual, const std::vector<double> &expected,
                      double tol)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_NEAR(as<double>(actual[i]), expected[i], tol)
            << "component " << i;
    }
}

/// @brief Expects two computed laws to agree element by element.
///
/// A separate name, not an overload: in a `double` build altx::Real is
/// `double`, and the two signatures would be one.
/// @param actual The computed law.
/// @param expected The other computed law.
/// @param tol The absolute tolerance per element.
void expectLawsNear(const Values &actual, const Values &expected, double tol)
{
    expectVectorNear(
        actual, std::vector<double>(expected.begin(), expected.end()), tol);
}

/// @brief Whether @p vector satisfies the canonical sign: its first component
///   of largest magnitude is positive.
/// @param vector The vector; not all zero.
/// @return `true` if canonical.
bool isCanonical(const Values &vector)
{
    std::size_t largest = 0;
    for (std::size_t i = 1; i < vector.size(); ++i)
    {
        if (std::abs(vector[i]) > std::abs(vector[largest]))
        {
            largest = i;
        }
    }
    return vector[largest] > Real{0};
}

/// @brief The Euclidean norm, accumulated in `double`.
/// @param vector The vector.
/// @return `||vector||_2`.
double euclideanNorm(const Values &vector)
{
    double sum = 0.0;
    for (const Real value : vector)
    {
        sum += as<double>(value) * as<double>(value);
    }
    return std::sqrt(sum);
}

/// @brief The product of a row-major `n x n` matrix and a vector, in `double`.
/// @param matrix The matrix.
/// @param vector The vector, of length `n`.
/// @return `matrix * vector`.
std::vector<double> multiply(const Values &matrix, const Values &vector)
{
    const std::size_t n = vector.size();
    std::vector<double> product(n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            product[i] += as<double>(matrix[i * n + j]) * as<double>(vector[j]);
        }
    }
    return product;
}

/// @brief Solves @p matrix and reports whether it was counted as
///   near-degenerate.
/// @param matrix The symmetric matrix, row-major.
/// @param n Its order.
/// @param gap The relative gap of the solver.
/// @return `true` if the near-degeneracy counter moved.
bool countedNearDegenerate(const Values &matrix, std::size_t n, Real gap)
{
    SymEigenSolver solver(n, gap);
    Values law(n);
    EXPECT_TRUE(solver.solve(matrix, law));
    return solver.nearDegenerateCount() == 1;
}

/// @brief Builds a solver that must be rejected and returns the message.
/// @param n The order.
/// @param gap The relative gap.
/// @return The `what()` of the altx::ParameterError thrown; empty, with a test
///   failure recorded, if nothing or something else was thrown.
std::string rejection(std::size_t n, Real gap)
{
    try
    {
        const SymEigenSolver solver(n, gap);
        ADD_FAILURE() << "no exception for order " << n << ", gap " << gap;
    }
    catch (const altx::ParameterError &error)
    {
        return error.what();
    }
    catch (...)
    {
        ADD_FAILURE() << "not an altx::ParameterError";
    }
    return {};
}

// --- Construction ------------------------------------------------------------

/// @brief A new solver reports its order and gap, the default gap is
///   `sqrt(epsilon)`, and both counters start at zero.
TEST(SymEigenSolverTest, ConstructionRecordsOrderAndGap)
{
    EXPECT_EQ(SymEigenSolver::defaultRelativeGap(),
              std::sqrt(std::numeric_limits<Real>::epsilon()));

    const SymEigenSolver by_default(4);
    EXPECT_EQ(by_default.order(), 4U);
    EXPECT_EQ(by_default.relativeGap(), SymEigenSolver::defaultRelativeGap());
    EXPECT_EQ(by_default.nearDegenerateCount(), 0U);
    EXPECT_EQ(by_default.failureCount(), 0U);

    const SymEigenSolver explicit_gap(7, as<Real>(0.25));
    EXPECT_EQ(explicit_gap.order(), 7U);
    EXPECT_EQ(explicit_gap.relativeGap(), as<Real>(0.25));
}

/// @brief A gap of zero is legal -- only exact ties are then counted -- and so
///   is order 1, where there is nothing to choose between.
TEST(SymEigenSolverTest, ZeroGapAndOrderOneAreLegal)
{
    EXPECT_EQ(SymEigenSolver(3, Real{0}).relativeGap(), Real{0});
    EXPECT_EQ(SymEigenSolver(1).order(), 1U);
}

/// @brief Order 0 has no law and is rejected.
TEST(SymEigenSolverTest, OrderZeroIsRejected)
{
    const std::string message =
        rejection(0, SymEigenSolver::defaultRelativeGap());
    EXPECT_NE(message.find('0'), std::string::npos) << message;
}

/// @brief A negative gap is rejected, naming the value.
TEST(SymEigenSolverTest, NegativeGapIsRejected)
{
    const std::string message = rejection(3, as<Real>(-0.5));
    EXPECT_NE(message.find("-0.5"), std::string::npos) << message;
}

/// @brief A non-finite gap is rejected: NaN is not a legal value anywhere, and
///   an infinite gap would count every window.
TEST(SymEigenSolverTest, NonFiniteGapIsRejected)
{
    EXPECT_FALSE(rejection(3, std::numeric_limits<Real>::quiet_NaN()).empty());
    EXPECT_FALSE(rejection(3, std::numeric_limits<Real>::infinity()).empty());
}

// --- canonicalizeSign --------------------------------------------------------

/// @brief A vector whose largest component is already positive is left
///   exactly as it is.
TEST(CanonicalizeSignTest, PositiveLargestIsUnchanged)
{
    const Values original{as<Real>(0.1), as<Real>(-0.3), as<Real>(0.9),
                          as<Real>(-0.2)};
    Values vector = original;
    canonicalizeSign(vector);
    EXPECT_EQ(vector, original);
}

/// @brief A vector whose largest component is negative is negated as a whole.
TEST(CanonicalizeSignTest, NegativeLargestIsNegated)
{
    Values vector{as<Real>(0.1), as<Real>(-0.9), as<Real>(0.3)};
    canonicalizeSign(vector);
    EXPECT_EQ(vector, (Values{as<Real>(-0.1), as<Real>(0.9), as<Real>(-0.3)}));
}

/// @brief The decision is by magnitude, not by the first component: a small
///   negative first component does not flip a vector.
TEST(CanonicalizeSignTest, FirstComponentDoesNotDecide)
{
    const Values original{as<Real>(-0.01), as<Real>(0.7), as<Real>(-0.7071)};
    Values vector = original;
    canonicalizeSign(vector);
    EXPECT_EQ(vector,
              (Values{as<Real>(0.01), as<Real>(-0.7), as<Real>(0.7071)}));
}

/// @brief Components of exactly equal largest magnitude: the lowest index
///   decides.
TEST(CanonicalizeSignTest, TieGoesToLowestIndex)
{
    Values negative_first{as<Real>(0.1), as<Real>(-0.5), as<Real>(0.5)};
    canonicalizeSign(negative_first);
    EXPECT_EQ(negative_first,
              (Values{as<Real>(-0.1), as<Real>(0.5), as<Real>(-0.5)}));

    const Values positive_first{as<Real>(0.1), as<Real>(0.5), as<Real>(-0.5)};
    Values vector = positive_first;
    canonicalizeSign(vector);
    EXPECT_EQ(vector, positive_first);
}

/// @brief `v` and `-v` canonicalise to the very same bits, and canonicalising
///   twice changes nothing.
TEST(CanonicalizeSignTest, IndependentOfInputSignAndIdempotent)
{
    std::mt19937 generator(20261221U);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (std::size_t n = 1; n <= 8; ++n)
    {
        Values vector(n);
        for (Real &value : vector)
        {
            value = as<Real>(uniform(generator));
        }
        Values negated(n);
        std::transform(vector.begin(), vector.end(), negated.begin(),
                       [](Real value) { return -value; });

        canonicalizeSign(vector);
        canonicalizeSign(negated);
        EXPECT_EQ(vector, negated) << "n = " << n;
        EXPECT_TRUE(isCanonical(vector)) << "n = " << n;

        const Values once = vector;
        canonicalizeSign(vector);
        EXPECT_EQ(vector, once) << "n = " << n;
    }
}

/// @brief The zero vector stays zero, and an empty span is not an error.
TEST(CanonicalizeSignTest, ZeroAndEmptyAreHarmless)
{
    Values zeros(4, Real{0});
    canonicalizeSign(zeros);
    EXPECT_EQ(zeros, Values(4, Real{0}));

    Values empty;
    canonicalizeSign(empty);
    EXPECT_TRUE(empty.empty());
}

// --- The law of known matrices -----------------------------------------------

/// @brief A diagonal matrix: the law is the unit vector at the entry of
///   smallest magnitude, which is neither the first nor the most negative.
TEST(SymEigenSolverTest, DiagonalMatrixGivesUnitVector)
{
    SymEigenSolver solver(4);
    const Values law = lawOf(solver, diagonalMatrix({3.0, -1.0, 0.25, 7.0}));
    expectVectorNear(law, std::vector<double>{0.0, 0.0, 1.0, 0.0}, tolerance());
}

/// @brief The selection is by absolute value: with eigenvalues `{-5, 0.5,
///   2}`, the law belongs to `0.5`, not to the signed minimum `-5`. Its
///   largest component, `-6/7`, is negative, so the law is negated.
TEST(SymEigenSolverTest, SmallestAbsoluteNotSmallestSigned)
{
    SymEigenSolver solver(3);
    const Values law =
        lawOf(solver, fromEigenpairs(sevenths(), {-5.0, 0.5, 2.0}));
    expectVectorNear(law, std::vector<double>{-3.0 / 7, 6.0 / 7, -2.0 / 7},
                     tolerance());
}

/// @brief The smallest absolute eigenvalue may sit in the middle of the
///   ascending spectrum `{-4, -0.5, 3}`, and may be negative.
TEST(SymEigenSolverTest, SmallestAbsoluteInMiddleOfSpectrum)
{
    SymEigenSolver solver(3);
    const Values law =
        lawOf(solver, fromEigenpairs(sevenths(), {-4.0, 3.0, -0.5}));
    expectVectorNear(law, std::vector<double>{6.0 / 7, 2.0 / 7, -3.0 / 7},
                     tolerance());
}

/// @brief A 2 x 2 case built from the `(3, 4, 5)` triangle: the law of
///   eigenvalue `0.5` is `+-(0.6, -0.8)`, canonically `(-0.6, 0.8)`.
TEST(SymEigenSolverTest, TwoByTwoIsCanonical)
{
    SymEigenSolver solver(2);
    const Values law =
        lawOf(solver, fromEigenpairs({{0.6, -0.8}, {0.8, 0.6}}, {0.5, 4.0}));
    expectVectorNear(law, std::vector<double>{-0.6, 0.8}, tolerance());
}

/// @brief Order 1: whatever the value, the law is `{1}`, and a single
///   eigenvalue is never near-degenerate.
TEST(SymEigenSolverTest, OrderOneLawIsOne)
{
    SymEigenSolver solver(1);
    for (const double value : {-2.5, 0.0, 3.0})
    {
        expectVectorNear(lawOf(solver, Values{as<Real>(value)}),
                         std::vector<double>{1.0}, tolerance());
    }
    EXPECT_EQ(solver.nearDegenerateCount(), 0U);
    EXPECT_EQ(solver.failureCount(), 0U);
}

/// @brief On an exact tie in absolute value the lower eigenvalue wins, as
///   Python's `L.argmin()` takes the first of equal squares in ascending
///   order: `diag(1, -1, 5)` gives the vector of `-1`, `e_2`.
TEST(SymEigenSolverTest, ExactTieChoosesLowerEigenvalue)
{
    SymEigenSolver solver(3);
    const Values law = lawOf(solver, diagonalMatrix({1.0, -1.0, 5.0}));
    expectVectorNear(law, std::vector<double>{0.0, 1.0, 0.0}, tolerance());
    EXPECT_EQ(solver.nearDegenerateCount(), 1U);
}

/// @brief Random symmetric matrices of every order the algorithm uses, and
///   beyond: the law is a canonical unit vector, an eigenvector to rounding
///   error, and its eigenvalue is the smallest in magnitude that LAPACK finds.
TEST(SymEigenSolverTest, RandomMatricesGiveSmallestAbsoluteEigenvector)
{
    for (std::size_t n = 2; n <= 10; ++n)
    {
        SymEigenSolver solver(n);
        for (unsigned seed = 0; seed < 20; ++seed)
        {
            const Values matrix =
                randomSymmetric(n, as<unsigned>(1000 * n) + seed);
            const Values law = lawOf(solver, matrix);
            ASSERT_EQ(law.size(), n);

            EXPECT_NEAR(euclideanNorm(law), 1.0, tolerance()) << "n " << n;
            EXPECT_TRUE(isCanonical(law)) << "n " << n << ", seed " << seed;

            // The Rayleigh quotient is the eigenvalue; the residual is small.
            const std::vector<double> product = multiply(matrix, law);
            double rayleigh = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                rayleigh += product[i] * as<double>(law[i]);
            }
            const double scale = as<double>(n);  // >= ||matrix||_2
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(product[i], rayleigh * as<double>(law[i]),
                            tolerance() * scale)
                    << "n " << n << ", seed " << seed;
            }

            // The oracle: every eigenvalue, straight from the wrapper.
            Values a = matrix;
            Values w(n);
            const linalg::SyevdWorkspaceSize size =
                linalg::syevdWorkspaceSize<Real>(n);
            Values work(size.reals);
            std::vector<linalg::LapackInt> iwork(size.integers);
            ASSERT_TRUE(
                linalg::syevd<Real>(n, a.data(), w.data(), work, iwork));
            double smallest = std::abs(as<double>(w[0]));
            for (const Real value : w)
            {
                smallest = std::min(smallest, std::abs(as<double>(value)));
            }
            EXPECT_NEAR(std::abs(rayleigh), smallest, tolerance() * scale)
                << "n " << n << ", seed " << seed;
        }
    }
}

// --- Sign stability ----------------------------------------------------------

/// @brief `S` and `-S` share eigenvectors and absolute eigenvalues, so they
///   have the same law -- the canonical sign hides whatever sign LAPACK chose
///   for each.
TEST(SymEigenSolverTest, NegatedMatrixHasSameLaw)
{
    const std::vector<std::vector<double>> spectra{{-5.0, 0.5, 2.0},
                                                   {-4.0, 3.0, -0.5},
                                                   {0.3, 1.0, -2.0},
                                                   {1.5, -0.2, 0.9}};
    SymEigenSolver solver(3);
    for (const std::vector<double> &spectrum : spectra)
    {
        const Values matrix = fromEigenpairs(sevenths(), spectrum);
        Values negated(matrix.size());
        std::transform(matrix.begin(), matrix.end(), negated.begin(),
                       [](Real value) { return -value; });
        expectLawsNear(lawOf(solver, negated), lawOf(solver, matrix),
                       tolerance());
    }
}

/// @brief Flipping the sign of rows and columns, `D S D` with `D` diagonal of
///   `+-1`, flips the same components of every eigenvector: the law of `D S D`
///   is the canonical form of `D` times the law of `S`, for every `D`.
TEST(SymEigenSolverTest, SignSimilarityFlipsLawComponents)
{
    const std::size_t n = 3;
    const Values matrix = fromEigenpairs(sevenths(), {-5.0, 0.5, 2.0});
    SymEigenSolver solver(n);
    const Values law = lawOf(solver, matrix);

    for (unsigned mask = 0; mask < (1U << n); ++mask)
    {
        std::vector<Real> signs(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            signs[i] = ((mask >> i) & 1U) != 0U ? Real{-1} : Real{1};
        }
        Values flipped(n * n);
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                flipped[i * n + j] = signs[i] * matrix[i * n + j] * signs[j];
            }
        }
        Values expected(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            expected[i] = signs[i] * law[i];
        }
        canonicalizeSign(expected);
        expectLawsNear(lawOf(solver, flipped), expected, tolerance());
    }
}

// --- State and reuse ---------------------------------------------------------

/// @brief The input matrix is only read: the caller's buffer is bit for bit
///   what it was, although LAPACK overwrites the matrix it is given.
TEST(SymEigenSolverTest, InputMatrixIsNotModified)
{
    const Values original = randomSymmetric(5, 7U);
    const Values matrix = original;
    SymEigenSolver solver(5);
    Values law(5);
    ASSERT_TRUE(solver.solve(matrix, law));
    EXPECT_EQ(matrix, original);
}

/// @brief The workspace is reused without leaking state: solving `A`, then
///   `B`, then `A` again gives `A`'s law bit for bit, the same as a fresh
///   solver does.
TEST(SymEigenSolverTest, ReuseDoesNotLeakState)
{
    const Values first = randomSymmetric(6, 11U);
    const Values second = randomSymmetric(6, 12U);

    SymEigenSolver reused(6);
    const Values before = lawOf(reused, first);
    const Values between = lawOf(reused, second);
    const Values after = lawOf(reused, first);
    EXPECT_EQ(after, before);
    EXPECT_NE(between, before);

    SymEigenSolver fresh(6);
    EXPECT_EQ(lawOf(fresh, first), before);
}

/// @brief A moved-to solver is a working solver, with the order, gap and
///   counts of the one it came from.
TEST(SymEigenSolverTest, MovedSolverKeepsWorking)
{
    SymEigenSolver original(3, as<Real>(0.5));
    Values law(3);
    ASSERT_TRUE(original.solve(diagonalMatrix({1.0, 1.2, 5.0}), law));
    ASSERT_EQ(original.nearDegenerateCount(), 1U);

    SymEigenSolver moved(std::move(original));
    EXPECT_EQ(moved.order(), 3U);
    EXPECT_EQ(moved.relativeGap(), as<Real>(0.5));
    EXPECT_EQ(moved.nearDegenerateCount(), 1U);
    expectVectorNear(lawOf(moved, diagonalMatrix({4.0, -0.1, 2.0})),
                     std::vector<double>{0.0, 1.0, 0.0}, tolerance());

    SymEigenSolver assigned(5);
    assigned = std::move(moved);
    EXPECT_EQ(assigned.order(), 3U);
    expectVectorNear(lawOf(assigned, diagonalMatrix({-3.0, 2.0, 0.5})),
                     std::vector<double>{0.0, 0.0, 1.0}, tolerance());
}

// --- Failures
// -----------------------------------------------------------------

/// @brief A matrix holding an infinity or a NaN is refused: `false`, the law
///   untouched, one failure counted each, and no near-degeneracy counted.
TEST(SymEigenSolverTest, NonFiniteMatrixFails)
{
    SymEigenSolver solver(3);
    for (const Real bad : {std::numeric_limits<Real>::infinity(),
                           -std::numeric_limits<Real>::infinity(),
                           std::numeric_limits<Real>::quiet_NaN()})
    {
        Values matrix = diagonalMatrix({1.0, 2.0, 3.0});
        matrix[4] = bad;  // the middle of the diagonal
        Values law(3, Real{42});
        EXPECT_FALSE(solver.solve(matrix, law)) << bad;
        EXPECT_EQ(law, Values(3, Real{42})) << bad;
    }
    EXPECT_EQ(solver.failureCount(), 3U);
    EXPECT_EQ(solver.nearDegenerateCount(), 0U);
}

/// @brief A failure leaves the solver usable: the next finite matrix is solved
///   and the failure count does not move.
TEST(SymEigenSolverTest, SolverRecoversAfterFailure)
{
    SymEigenSolver solver(3);
    Values poisoned = diagonalMatrix({1.0, 2.0, 3.0});
    poisoned[0] = std::numeric_limits<Real>::quiet_NaN();
    Values law(3);
    ASSERT_FALSE(solver.solve(poisoned, law));

    expectVectorNear(lawOf(solver, diagonalMatrix({1.0, 2.0, 3.0})),
                     std::vector<double>{1.0, 0.0, 0.0}, tolerance());
    EXPECT_EQ(solver.failureCount(), 1U);
}

// --- Near-degeneracy
// ------------------------------------------------------------

/// @brief Well-separated eigenvalues are not counted at the default gap.
TEST(SymEigenSolverTest, WellSeparatedIsNotCounted)
{
    EXPECT_FALSE(countedNearDegenerate(diagonalMatrix({1.0, 2.0, 10.0}), 3,
                                       SymEigenSolver::defaultRelativeGap()));
    EXPECT_FALSE(
        countedNearDegenerate(fromEigenpairs(sevenths(), {-5.0, 0.5, 2.0}), 3,
                              SymEigenSolver::defaultRelativeGap()));
}

/// @brief The gap is between **absolute** values: `-2` and `2.5` are `0.5`
///   apart in magnitude, within `0.1 * 10`, although `4.5` apart as signed
///   numbers.
TEST(SymEigenSolverTest, GapIsBetweenAbsoluteValues)
{
    EXPECT_TRUE(countedNearDegenerate(diagonalMatrix({-2.0, 2.5, 10.0}), 3,
                                      as<Real>(0.1)));
    EXPECT_FALSE(countedNearDegenerate(diagonalMatrix({-2.0, 3.5, 10.0}), 3,
                                       as<Real>(0.1)));
}

/// @brief The gap is relative to the **largest** absolute eigenvalue, not to
///   the two compared: `1` and `1.5` are close beside `100`, not beside `2`.
///   Only the two smallest are compared: `1.5` and `2` do not matter.
TEST(SymEigenSolverTest, GapIsRelativeToLargestMagnitude)
{
    EXPECT_TRUE(countedNearDegenerate(diagonalMatrix({1.0, 1.5, 100.0}), 3,
                                      as<Real>(0.1)));
    EXPECT_FALSE(countedNearDegenerate(diagonalMatrix({1.0, 1.5, 2.0}), 3,
                                       as<Real>(0.1)));
}

/// @brief Being relative, the verdict does not change when the whole matrix
///   is scaled.
TEST(SymEigenSolverTest, GapIsScaleInvariant)
{
    for (const double scale : {1e-6, 1.0, 1e6})
    {
        EXPECT_TRUE(countedNearDegenerate(
            diagonalMatrix({scale, 1.5 * scale, 100.0 * scale}), 3,
            as<Real>(0.1)))
            << scale;
        EXPECT_FALSE(countedNearDegenerate(
            diagonalMatrix({scale, 1.5 * scale, 2.0 * scale}), 3,
            as<Real>(0.1)))
            << scale;
    }
}

/// @brief With a gap of zero, only an exact tie is counted.
TEST(SymEigenSolverTest, ZeroGapCountsOnlyExactTies)
{
    EXPECT_TRUE(
        countedNearDegenerate(diagonalMatrix({1.0, -1.0, 5.0}), 3, Real{0}));
    EXPECT_FALSE(
        countedNearDegenerate(diagonalMatrix({1.0, 1.5, 5.0}), 3, Real{0}));
}

/// @brief A constant window embeds into a multiple of the all-ones matrix,
///   whose zero eigenvalue is repeated and known only to rounding: it is
///   counted, and it still yields a law -- a unit vector orthogonal to the
///   ones vector.
TEST(SymEigenSolverTest, RankDeficientWindowIsCountedAndSolved)
{
    const std::size_t n = 4;
    SymEigenSolver solver(n);
    const Values law = lawOf(solver, Values(n * n, as<Real>(2.5)));
    EXPECT_EQ(solver.nearDegenerateCount(), 1U);
    EXPECT_NEAR(euclideanNorm(law), 1.0, tolerance());
    double sum = 0.0;
    for (const Real value : law)
    {
        sum += as<double>(value);
    }
    EXPECT_NEAR(sum, 0.0, tolerance() * as<double>(n));
}

/// @brief The zero matrix: every eigenvalue is zero, so it is counted, and the
///   law is still a canonical unit vector.
TEST(SymEigenSolverTest, ZeroMatrixIsCountedAndSolved)
{
    SymEigenSolver solver(3);
    const Values law = lawOf(solver, Values(9, Real{0}));
    EXPECT_EQ(solver.nearDegenerateCount(), 1U);
    EXPECT_NEAR(euclideanNorm(law), 1.0, tolerance());
    EXPECT_TRUE(isCanonical(law));
}

/// @brief The counters accumulate over calls, and resetCounts() zeroes both
///   without touching the order or the gap.
TEST(SymEigenSolverTest, CountersAccumulateAndReset)
{
    SymEigenSolver solver(3, as<Real>(0.1));
    Values law(3);
    for (int i = 0; i < 3; ++i)
    {
        ASSERT_TRUE(solver.solve(diagonalMatrix({1.0, 1.5, 100.0}), law));
    }
    ASSERT_TRUE(solver.solve(diagonalMatrix({1.0, 2.0, 3.0}), law));
    Values poisoned = diagonalMatrix({1.0, 2.0, 3.0});
    poisoned[8] = std::numeric_limits<Real>::infinity();
    for (int i = 0; i < 2; ++i)
    {
        ASSERT_FALSE(solver.solve(poisoned, law));
    }
    EXPECT_EQ(solver.nearDegenerateCount(), 3U);
    EXPECT_EQ(solver.failureCount(), 2U);

    solver.resetCounts();
    EXPECT_EQ(solver.nearDegenerateCount(), 0U);
    EXPECT_EQ(solver.failureCount(), 0U);
    EXPECT_EQ(solver.order(), 3U);
    EXPECT_EQ(solver.relativeGap(), as<Real>(0.1));
}

}  // namespace
