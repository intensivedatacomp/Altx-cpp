/// @file
/// @brief Windowing and the strided embedding, `algo/Embed.hpp`:
///   altx::algo::windowCount, altx::algo::rowCount, altx::algo::embedWindow
///   and altx::algo::embedRows.
///
/// Both phases read one channel of one instance through the same strided
/// lens, but not in the same shape (DevelopmentPlan.md, "Goal of the code";
/// milestone 3, item 15). With `step = (r-1)/(2l-2)`:
///
///   * **Training** embeds a window of `r` points, starting at `w * k`, into
///     the symmetric matrix `S[i][j] = x[w*k + (i+j)*step]`.
///   * **Transforming** needs only `l` samples per position, the row
///     `D[i][j] = x[i*k + j*step]`, which spans `(l-1)*step + 1` points. So a
///     series has at least as many rows as windows.
///
/// What is pinned:
///
///   * **The counts**: every window, or row, that fits is counted, and none
///     that does not; a series too short for one gives zero, not an unsigned
///     wrap-around. The row count deliberately differs from Python's
///     `transform` ("Deliberate divergences from Python").
///   * **The values**, against hand-computed windows. The series used is
///     `x[t] = t`, so an expected value *is* the index that must be read.
///   * **Nothing else is touched**: samples outside the lens are NaN in some
///     tests, and the memory around the output is checked.
///   * **Blocks of rows** equal the same rows of the whole, exactly, since
///     the projection is blocked over the row axis.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "algo/Embed.hpp"
#include "backend/cpu/SymEigenSolver.hpp"
#include "core/RLK.hpp"
#include "core/Real.hpp"

namespace
{

using altx::Real;
using altx::RLK;
namespace algo = altx::algo;

// --- Compile-time properties ------------------------------------------------

static_assert(std::is_same_v<decltype(algo::windowCount(
                                 std::size_t{}, std::declval<const RLK &>())),
                             std::size_t>);
static_assert(std::is_same_v<decltype(algo::rowCount(
                                 std::size_t{}, std::declval<const RLK &>())),
                             std::size_t>);

// Called once per window inside a parallel region: nothing here may throw.
static_assert(noexcept(algo::windowCount(std::size_t{},
                                         std::declval<const RLK &>())));
static_assert(noexcept(algo::rowCount(std::size_t{},
                                      std::declval<const RLK &>())));
static_assert(noexcept(algo::embedWindow(std::declval<std::span<const Real>>(),
                                         std::declval<const RLK &>(),
                                         std::size_t{},
                                         std::declval<std::span<Real>>())));
static_assert(noexcept(algo::embedRows(std::declval<std::span<const Real>>(),
                                       std::declval<const RLK &>(),
                                       std::size_t{}, std::size_t{},
                                       std::declval<std::span<Real>>())));

// --- Helpers -----------------------------------------------------------------

/// @brief A quiet NaN: what outputs start as, and what must not be read.
constexpr Real nan_value = std::numeric_limits<Real>::quiet_NaN();

/// @brief The series `x[t] = t`, where a value names the index it came from.
/// @param length The number of samples.
/// @return The series.
std::vector<Real> indexSeries(std::size_t length)
{
    std::vector<Real> series(length);
    for (std::size_t t = 0; t < length; ++t)
    {
        series[t] = static_cast<Real>(t);
    }
    return series;
}

/// @brief The matrix order or row width of a triplet, as a `std::size_t`.
/// @param rlk The triplet.
/// @return `l`.
std::size_t order(const RLK &rlk) { return static_cast<std::size_t>(rlk.l()); }

/// @brief Embeds one window into a fresh matrix. It starts out as NaN, which
///   equals nothing, so an element left unwritten fails every comparison.
/// @param series The channel.
/// @param rlk The triplet.
/// @param index The window index.
/// @return The `l x l` matrix.
std::vector<Real> window(std::span<const Real> series, const RLK &rlk,
                         std::size_t index)
{
    std::vector<Real> matrix(order(rlk) * order(rlk), nan_value);
    algo::embedWindow(series, rlk, index, matrix);
    return matrix;
}

/// @brief Embeds a block of rows into a fresh matrix that starts out as NaN.
/// @param series The channel.
/// @param rlk The triplet.
/// @param first The first row.
/// @param count The number of rows.
/// @return The `count x l` matrix.
std::vector<Real> rows(std::span<const Real> series, const RLK &rlk,
                       std::size_t first, std::size_t count)
{
    std::vector<Real> block(count * order(rlk), nan_value);
    algo::embedRows(series, rlk, first, count, block);
    return block;
}

/// @brief Counts the positions `0, k, 2k, ...` at which @p span consecutive
///   points fit, by trying each: the definition, against which the closed
///   forms are checked.
/// @param length The number of samples.
/// @param span The points one position covers.
/// @param k The step between positions.
/// @return The count.
std::size_t countByTrying(std::size_t length, std::size_t span, std::size_t k)
{
    std::size_t count = 0;
    for (std::size_t start = 0; start + span <= length; start += k)
    {
        ++count;
    }
    return count;
}

/// @brief Triplets with every mix of unit and longer `step` and `k`, `k` both
///   below and above `r`.
/// @return The triplets.
std::vector<RLK> sampleTriplets()
{
    return {RLK(3, 2, 1), RLK(5, 2, 3), RLK(5, 3, 1),  RLK(5, 3, 2),
            RLK(9, 3, 3), RLK(9, 3, 2), RLK(13, 4, 5), RLK(5, 3, 11)};
}

// --- windowCount ------------------------------------------------------------

/// @brief Window counts worked out by hand, with a unit and a longer step.
TEST(EmbedWindowCountTest, MatchesHandComputedCounts)
{
    EXPECT_EQ(algo::windowCount(6, RLK(5, 3, 1)), 2U);
    EXPECT_EQ(algo::windowCount(10, RLK(5, 3, 2)), 3U);    // 0, 2, 4
    EXPECT_EQ(algo::windowCount(20, RLK(9, 3, 3)), 4U);    // 0, 3, 6, 9
    EXPECT_EQ(algo::windowCount(50, RLK(5, 3, 100)), 1U);  // k > length
}

/// @brief The Python docstring trains on six instances of 50 points with
///   `L = 3, K = 1` and gets 276 laws, 46 from each.
TEST(EmbedWindowCountTest, MatchesThePythonDocstring)
{
    EXPECT_EQ(6 * algo::windowCount(50, RLK(5, 3, 1)), 276U);
}

/// @brief A window that ends exactly on the last sample counts; one that
///   needs one sample more does not.
TEST(EmbedWindowCountTest, IsExactAtTheBoundary)
{
    const RLK rlk(9, 3, 3);
    EXPECT_EQ(algo::windowCount(9, rlk), 1U);
    EXPECT_EQ(algo::windowCount(11, rlk), 1U);
    EXPECT_EQ(algo::windowCount(12, rlk), 2U);
}

/// @brief A series shorter than `r` has no window. `length - r` is negative
///   here, which an unsigned subtraction turns into a huge count.
TEST(EmbedWindowCountTest, IsZeroForASeriesShorterThanTheWindow)
{
    const RLK rlk(5, 3, 1);
    EXPECT_EQ(algo::windowCount(4, rlk), 0U);
    EXPECT_EQ(algo::windowCount(0, rlk), 0U);
}

/// @brief The count equals the number of starting points that fit, for every
///   sample triplet and every short length.
TEST(EmbedWindowCountTest, CountsEveryWindowThatFits)
{
    for (const RLK &rlk : sampleTriplets())
    {
        for (std::size_t length = 0; length < 60; ++length)
        {
            EXPECT_EQ(algo::windowCount(length, rlk),
                      countByTrying(length, static_cast<std::size_t>(rlk.r()),
                                    static_cast<std::size_t>(rlk.k())))
                << "r=" << rlk.r() << " l=" << rlk.l() << " k=" << rlk.k()
                << " length=" << length;
        }
    }
}

// --- rowCount ---------------------------------------------------------------

/// @brief Row counts worked out by hand. A row of `(9, 3, k)` spans five
///   points: three samples, two apart.
TEST(EmbedRowCountTest, MatchesHandComputedCounts)
{
    EXPECT_EQ(algo::rowCount(50, RLK(5, 3, 1)), 48U);
    EXPECT_EQ(algo::rowCount(20, RLK(9, 3, 1)), 16U);
    EXPECT_EQ(algo::rowCount(12, RLK(9, 3, 3)), 3U);  // 0, 3, 6
}

/// @brief A row that ends exactly on the last sample counts, and a series
///   shorter than one row has none.
TEST(EmbedRowCountTest, IsExactAtTheBoundary)
{
    const RLK rlk(9, 3, 3);
    EXPECT_EQ(algo::rowCount(0, rlk), 0U);
    EXPECT_EQ(algo::rowCount(4, rlk), 0U);
    EXPECT_EQ(algo::rowCount(5, rlk), 1U);
    EXPECT_EQ(algo::rowCount(7, rlk), 1U);
    EXPECT_EQ(algo::rowCount(8, rlk), 2U);
}

/// @brief A series long enough to train on always has a row to transform.
///
/// Python's `transform` counts `(length - step*l + 1) // k` rows, which is
/// zero here, and then averages nothing into a NaN. This is why the
/// divergence is deliberate.
TEST(EmbedRowCountTest, IsPositiveWherePythonFindsNoRow)
{
    const RLK rlk(5, 2, 3);
    ASSERT_EQ(algo::windowCount(5, rlk), 1U);
    EXPECT_EQ(algo::rowCount(5, rlk), 1U);
}

/// @brief With a unit step and `k = 1`, Python's formula and this one agree,
///   on `length - l + 1`.
TEST(EmbedRowCountTest, AgreesWithPythonForUnitSteps)
{
    for (int l = 2; l <= 8; ++l)
    {
        const RLK rlk(2 * l - 1, l, 1);
        EXPECT_EQ(algo::rowCount(100, rlk), 101U - order(rlk)) << "l=" << l;
    }
}

/// @brief The count equals the number of starting points that fit, and is
///   never below the number of windows.
TEST(EmbedRowCountTest, CountsEveryRowThatFits)
{
    for (const RLK &rlk : sampleTriplets())
    {
        const auto span = static_cast<std::size_t>((rlk.l() - 1) * rlk.step());
        for (std::size_t length = 0; length < 60; ++length)
        {
            const std::size_t count = algo::rowCount(length, rlk);
            EXPECT_EQ(count, countByTrying(length, span + 1,
                                           static_cast<std::size_t>(rlk.k())))
                << "r=" << rlk.r() << " l=" << rlk.l() << " k=" << rlk.k()
                << " length=" << length;
            EXPECT_GE(count, algo::windowCount(length, rlk));
        }
    }
}

// --- embedWindow ------------------------------------------------------------

/// @brief With `step = 1` the matrix holds consecutive samples; `k` moves the
///   start.
TEST(EmbedWindowTest, MatchesAHandComputedWindow)
{
    const std::vector<Real> series = indexSeries(10);
    const RLK rlk(5, 3, 2);
    EXPECT_EQ(window(series, rlk, 0),
              (std::vector<Real>{0, 1, 2, 1, 2, 3, 2, 3, 4}));
    EXPECT_EQ(window(series, rlk, 2),
              (std::vector<Real>{4, 5, 6, 5, 6, 7, 6, 7, 8}));
}

/// @brief With `step = 2` samples are two apart, while the start still moves
///   by `k`, not by `k * step`.
TEST(EmbedWindowTest, SubSamplesWithTheStep)
{
    const std::vector<Real> series = indexSeries(12);
    EXPECT_EQ(window(series, RLK(9, 3, 3), 1),
              (std::vector<Real>{3, 5, 7, 5, 7, 9, 7, 9, 11}));
}

/// @brief The smallest law dimension, `l = 2`.
TEST(EmbedWindowTest, HandlesTheSmallestDimension)
{
    const std::vector<Real> series = indexSeries(8);
    EXPECT_EQ(window(series, RLK(5, 2, 3), 1), (std::vector<Real>{3, 5, 5, 7}));
}

/// @brief The matrix is symmetric bit for bit, as the eigensolvers assume.
TEST(EmbedWindowTest, IsExactlySymmetric)
{
    std::vector<Real> series(13);
    for (std::size_t t = 0; t < series.size(); ++t)
    {
        series[t] = std::sin(static_cast<Real>(t * t));
    }
    const RLK rlk(13, 4, 5);
    const std::vector<Real> matrix = window(series, rlk, 0);
    const std::size_t l = order(rlk);
    for (std::size_t i = 0; i < l; ++i)
    {
        for (std::size_t j = 0; j < l; ++j)
        {
            EXPECT_EQ(matrix[i * l + j], matrix[j * l + i])
                << "at " << i << ", " << j;
        }
    }
}

/// @brief Only the `2l-1` samples of the window are read: all others are NaN,
///   and none reaches the matrix.
TEST(EmbedWindowTest, ReadsOnlyItsOwnSamples)
{
    std::vector<Real> series(20, nan_value);
    for (const std::size_t t : {3U, 5U, 7U, 9U, 11U})
    {
        series[t] = static_cast<Real>(t);
    }
    EXPECT_EQ(window(series, RLK(9, 3, 3), 1),
              (std::vector<Real>{3, 5, 7, 5, 7, 9, 7, 9, 11}));
}

/// @brief Exactly `l * l` values are written, none before or after.
TEST(EmbedWindowTest, WritesOnlyTheMatrix)
{
    const std::vector<Real> series = indexSeries(5);
    std::vector<Real> buffer(11, Real{-1});
    algo::embedWindow(series, RLK(5, 3, 1), 0,
                      std::span<Real>(buffer).subspan(1, 9));
    EXPECT_EQ(buffer, (std::vector<Real>{-1, 0, 1, 2, 1, 2, 3, 2, 3, 4, -1}));
}

/// @brief The last window counted ends inside the series, for every sample
///   triplet: its bottom-right element is its last sample.
TEST(EmbedWindowTest, LastWindowStaysInsideTheSeries)
{
    for (const RLK &rlk : sampleTriplets())
    {
        const auto r = static_cast<std::size_t>(rlk.r());
        const auto k = static_cast<std::size_t>(rlk.k());
        for (std::size_t length = r; length < 40; ++length)
        {
            const std::vector<Real> series = indexSeries(length);
            const std::size_t last = algo::windowCount(length, rlk) - 1;
            const std::vector<Real> matrix = window(series, rlk, last);
            EXPECT_EQ(matrix.back(), static_cast<Real>(last * k + r - 1));
            EXPECT_LT(matrix.back(), static_cast<Real>(length));
        }
    }
}

// --- embedRows --------------------------------------------------------------

/// @brief All rows of a short series: `k = 3` between rows, `step = 2` inside
///   one.
TEST(EmbedRowsTest, MatchesHandComputedRows)
{
    const std::vector<Real> series = indexSeries(12);
    EXPECT_EQ(rows(series, RLK(9, 3, 3), 0, 3),
              (std::vector<Real>{0, 2, 4, 3, 5, 7, 6, 8, 10}));
}

/// @brief A series shorter than `r` cannot be trained on but can still be
///   transformed.
TEST(EmbedRowsTest, WorksOnASeriesShorterThanTheWindow)
{
    const std::vector<Real> series = indexSeries(4);
    const RLK rlk(5, 3, 1);
    ASSERT_EQ(algo::windowCount(series.size(), rlk), 0U);
    ASSERT_EQ(algo::rowCount(series.size(), rlk), 2U);
    EXPECT_EQ(rows(series, rlk, 0, 2), (std::vector<Real>{0, 1, 2, 1, 2, 3}));
}

/// @brief Any split into blocks gives exactly the rows of the whole, which is
///   what lets the projection run block by block.
TEST(EmbedRowsTest, BlocksEqualTheWhole)
{
    const std::vector<Real> series = indexSeries(40);
    for (const RLK &rlk : sampleTriplets())
    {
        const std::size_t count = algo::rowCount(series.size(), rlk);
        const std::vector<Real> whole = rows(series, rlk, 0, count);
        for (std::size_t block = 1; block <= count; ++block)
        {
            std::vector<Real> joined;
            for (std::size_t first = 0; first < count; first += block)
            {
                const std::vector<Real> part =
                    rows(series, rlk, first, std::min(block, count - first));
                joined.insert(joined.end(), part.begin(), part.end());
            }
            EXPECT_EQ(joined, whole) << "r=" << rlk.r() << " l=" << rlk.l()
                                     << " k=" << rlk.k() << " block=" << block;
        }
    }
}

/// @brief Only the samples of the requested rows are read.
TEST(EmbedRowsTest, ReadsOnlyItsOwnSamples)
{
    std::vector<Real> series(20, nan_value);
    for (const std::size_t t : {3U, 5U, 6U, 7U, 8U, 10U})
    {
        series[t] = static_cast<Real>(t);
    }
    EXPECT_EQ(rows(series, RLK(9, 3, 3), 1, 2),
              (std::vector<Real>{3, 5, 7, 6, 8, 10}));
}

/// @brief Exactly `count * l` values are written, and none for an empty
///   block, even one starting past the last row.
TEST(EmbedRowsTest, WritesOnlyTheBlock)
{
    const std::vector<Real> series = indexSeries(5);
    const RLK rlk(5, 3, 1);
    std::vector<Real> buffer(8, Real{-1});
    const std::span<Real> inner = std::span<Real>(buffer).subspan(1, 6);

    algo::embedRows(series, rlk, 3, 0, inner.first(0));
    EXPECT_EQ(buffer, std::vector<Real>(8, Real{-1}));

    algo::embedRows(series, rlk, 1, 2, inner);
    EXPECT_EQ(buffer, (std::vector<Real>{-1, 1, 2, 3, 2, 3, 4, -1}));
}

// --- The two together -------------------------------------------------------

/// @brief With `k = step`, row `i` of window `w` is row `w + i` of the
///   transform: both phases look through the same lens.
TEST(EmbedTest, WindowsAreMadeOfRows)
{
    const std::vector<Real> series = indexSeries(30);
    const RLK rlk(9, 3, 2);
    ASSERT_EQ(rlk.k(), rlk.step());
    for (std::size_t w = 0; w < algo::windowCount(series.size(), rlk); ++w)
    {
        EXPECT_EQ(window(series, rlk, w), rows(series, rlk, w, order(rlk)))
            << "window " << w;
    }
}

/// @brief The idea of the algorithm, on a series whose law is known: a sine
///   obeys `x[t] - 2 cos(omega * step) x[t + step] + x[t + 2 step] = 0`, so
///   the law of one window annihilates every row of the whole series.
TEST(EmbedTest, LawOfASineAnnihilatesItsRows)
{
    const Real omega = Real{0.5};
    std::vector<Real> series(60);
    for (std::size_t t = 0; t < series.size(); ++t)
    {
        series[t] = std::sin(omega * static_cast<Real>(t));
    }
    const RLK rlk(9, 3, 3);
    const std::size_t l = order(rlk);
    std::vector<Real> law(l, nan_value);
    altx::backend::cpu::SymEigenSolver solver(l);
    ASSERT_TRUE(solver.solve(window(series, rlk, 2), law));

    const Real tolerance = 256 * std::numeric_limits<Real>::epsilon();
    EXPECT_NEAR(law[1] / law[0],
                -2 * std::cos(omega * static_cast<Real>(rlk.step())),
                tolerance);

    const std::size_t count = algo::rowCount(series.size(), rlk);
    const std::vector<Real> data = rows(series, rlk, 0, count);
    for (std::size_t i = 0; i < count; ++i)
    {
        Real projection = 0;
        for (std::size_t j = 0; j < l; ++j)
        {
            projection += data[i * l + j] * law[j];
        }
        EXPECT_NEAR(projection, Real{0}, tolerance) << "row " << i;
    }
}

}  // namespace
