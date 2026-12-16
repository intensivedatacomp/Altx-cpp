/// @file
/// @brief The in-memory data set of `io/DataSet.hpp`: altx::io::DataSet.
///
/// A DataSet is what `/data/train` and `/data/test` of an ALTX file hold --
/// padded series, one class label and one useful length per instance -- as a
/// value type with **no HDF5 in it** (DevelopmentPlan.md, milestone 1, item
/// 10). Keeping it apart from `AltxFile` is what lets the algorithm be tested
/// with hand-built data. What is pinned:
///
///   * **The layout of the file.** The series are one `(tau, m, T)` tensor,
///     instance outermost, padded to the longest instance `T`, never ragged
///     (rule 10 of "The ALTX file"). Classes and lengths are `int32`, as the
///     file stores them (rule 5).
///   * **A DataSet that exists is valid**, as for altx::RLK: the constructor
///     checks the shape, that there is one class and one length per instance,
///     and that every length lies in `[1, T]`. Omitting the lengths means
///     every instance spans all `T` samples -- Python's `train_length=None`.
///   * **NaN is not a legal value** ("Numerical policy"). A NaN or an
///     infinity inside an instance's useful length is rejected with an
///     altx::NonFiniteError naming the first one, in row-major order. The
///     padding beyond the length is not data: it may hold anything when
///     given -- variable-length UEA archives pad with NaN -- and is zero
///     afterwards, so no non-finite value survives construction anywhere.
///   * **Nothing is copied.** The tensor is moved in; the series are the
///     very block that was handed over. A DataSet is move-only, as its
///     tensor is, and moving it cannot throw.
///   * **What the algorithm asks of a data set**: its three extents, the
///     shortest length (for `Parameters::validate()`), and the sorted unique
///     class labels (for `/parameters/class_labels`).
///   * **An empty slice is legal.** Under MPI instances are distributed, so a
///     rank may own none of them; channels and samples must still exist.
///
/// Messages are checked for the offending values, never for exact wording.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/Tensor.hpp"
#include "io/DataSet.hpp"

namespace
{

// --- Compile-time properties ------------------------------------------------

using altx::Real;
using altx::io::DataSet;
using Series = altx::Tensor<Real>;
using Labels = std::vector<std::int32_t>;

// `Real` is the one scalar typedef the build selects with ALTX_SCALAR.
static_assert(std::is_same_v<Real, ALTX_SCALAR>);

// Built from a tensor that is handed over, with or without lengths.
static_assert(std::is_constructible_v<DataSet, Series &&, Labels, Labels>);
static_assert(std::is_constructible_v<DataSet, Series &&, Labels>);
// A tensor is never copied in: an lvalue must be moved explicitly.
static_assert(!std::is_constructible_v<DataSet, Series &, Labels, Labels>);
static_assert(!std::is_constructible_v<DataSet, const Series &, Labels>);

// A data set without data would be an invalid one.
static_assert(!std::is_default_constructible_v<DataSet>);

// It may hold gigabytes: move-only, as its tensor is, and the move is free.
static_assert(!std::is_copy_constructible_v<DataSet>);
static_assert(!std::is_copy_assignable_v<DataSet>);
static_assert(std::is_nothrow_move_constructible_v<DataSet>);
static_assert(std::is_nothrow_move_assignable_v<DataSet>);
static_assert(std::is_nothrow_destructible_v<DataSet>);

// Read-only access. Everything but the label list is a view or a number, so
// none of it allocates and none of it throws.
static_assert(std::is_same_v<decltype(std::declval<const DataSet &>().series()),
                             const Series &>);
static_assert(
    std::is_same_v<decltype(std::declval<const DataSet &>().classes()),
                   std::span<const std::int32_t>>);
static_assert(
    std::is_same_v<decltype(std::declval<const DataSet &>().lengths()),
                   std::span<const std::int32_t>>);
static_assert(
    std::is_same_v<decltype(std::declval<const DataSet &>().instances()),
                   std::size_t>);
static_assert(
    std::is_same_v<decltype(std::declval<const DataSet &>().channels()),
                   std::size_t>);
static_assert(
    std::is_same_v<decltype(std::declval<const DataSet &>().maxLength()),
                   std::size_t>);
static_assert(
    std::is_same_v<decltype(std::declval<const DataSet &>().shortestLength()),
                   std::size_t>);
static_assert(std::is_same_v<
              decltype(std::declval<const DataSet &>().classLabels()), Labels>);
static_assert(noexcept(std::declval<const DataSet &>().series()));
static_assert(noexcept(std::declval<const DataSet &>().classes()));
static_assert(noexcept(std::declval<const DataSet &>().lengths()));
static_assert(noexcept(std::declval<const DataSet &>().instances()));
static_assert(noexcept(std::declval<const DataSet &>().channels()));
static_assert(noexcept(std::declval<const DataSet &>().maxLength()));
static_assert(noexcept(std::declval<const DataSet &>().shortestLength()));

// --- Helpers ----------------------------------------------------------------

/// @brief A quiet NaN of the build's scalar type.
constexpr Real nan_value = std::numeric_limits<Real>::quiet_NaN();
/// @brief Positive infinity of the build's scalar type.
constexpr Real infinity = std::numeric_limits<Real>::infinity();

/// @brief The value patterned() puts at an element, unique to its indices.
/// @param instance The instance index; any.
/// @param channel The channel index; below 10.
/// @param time The time index; below 10.
/// @return `100 * instance + 10 * channel + time`, exact in `float` too.
Real patternAt(std::size_t instance, std::size_t channel, std::size_t time)
{
    return static_cast<Real>((100 * instance) + (10 * channel) + time);
}

/// @brief A `(tau, m, T)` tensor whose every element names its own indices.
/// @param tau The number of instances.
/// @param m The number of channels; below 10.
/// @param length The padded length `T`; below 10.
/// @return The tensor, with patternAt() at every element.
Series patterned(std::size_t tau, std::size_t m, std::size_t length)
{
    Series series{tau, m, length};
    for (std::size_t i = 0; i < tau; i++)
    {
        for (std::size_t c = 0; c < m; c++)
        {
            for (std::size_t t = 0; t < length; t++)
            {
                series(i, c, t) = patternAt(i, c, t);
            }
        }
    }
    return series;
}

/// @brief Builds a data set that must be rejected, and returns the message.
/// @param series The series, moved in.
/// @param classes One label per instance, or a wrong number of them.
/// @param lengths One length per instance, or a wrong number of them.
/// @return The `what()` of the altx::Error thrown; empty, with a test failure
///   recorded, if nothing or something else was thrown.
std::string rejectionOf(Series series, Labels classes, Labels lengths)
{
    try
    {
        const DataSet data(std::move(series), std::move(classes),
                           std::move(lengths));
        ADD_FAILURE() << "accepted, with " << data.instances() << " instances";
    }
    catch (const altx::Error &error)
    {
        return error.what();
    }
    catch (...)
    {
        ADD_FAILURE() << "threw something other than altx::Error";
    }
    return {};
}

/// @brief Where a NonFiniteError says the offending value is.
struct Location
{
    /// @brief The instance index.
    std::size_t instance;
    /// @brief The channel index.
    std::size_t channel;
    /// @brief The time index.
    std::size_t time;
};

/// @brief Builds a data set holding a non-finite value, and returns where the
///   error says it is.
/// @param series The series, moved in.
/// @param classes One label per instance.
/// @param lengths One length per instance.
/// @return The location in the altx::NonFiniteError thrown; all zeros, with a
///   test failure recorded, if nothing or something else was thrown.
Location nonFiniteIn(Series series, Labels classes, Labels lengths)
{
    try
    {
        const DataSet data(std::move(series), std::move(classes),
                           std::move(lengths));
        ADD_FAILURE() << "accepted, with " << data.instances() << " instances";
    }
    catch (const altx::NonFiniteError &error)
    {
        return {error.instance(), error.channel(), error.timeIndex()};
    }
    catch (...)
    {
        ADD_FAILURE() << "threw something other than altx::NonFiniteError";
    }
    return {0, 0, 0};
}

// --- Shape and contents -----------------------------------------------------

/// @brief The extents are those of the `(tau, m, T)` tensor, in that order.
TEST(DataSet, ReportsItsExtents)
{
    const DataSet data(patterned(3, 2, 5), {0, 1, 0}, {5, 5, 5});

    EXPECT_EQ(data.instances(), 3U);
    EXPECT_EQ(data.channels(), 2U);
    EXPECT_EQ(data.maxLength(), 5U);

    ASSERT_EQ(data.series().rank(), 3U);
    EXPECT_EQ(data.series().shape()[0], 3U);
    EXPECT_EQ(data.series().shape()[1], 2U);
    EXPECT_EQ(data.series().shape()[2], 5U);
}

/// @brief The longest instance is the padded width `T`, not the longest
///   useful length: kernels index the series with `T` as the row stride.
TEST(DataSet, MaxLengthIsThePaddedWidth)
{
    const DataSet data(patterned(2, 1, 5), {0, 1}, {3, 4});

    EXPECT_EQ(data.maxLength(), 5U);
}

/// @brief The series are the block that was handed over, not a copy, and
///   every value inside the useful lengths is untouched.
TEST(DataSet, TakesOverTheTensorWithoutCopying)
{
    Series series = patterned(2, 3, 4);
    const Real *const block = series.data();

    const DataSet data(std::move(series), {7, 8}, {4, 4});

    EXPECT_EQ(data.series().data(), block);
    for (std::size_t i = 0; i < 2; i++)
    {
        for (std::size_t c = 0; c < 3; c++)
        {
            for (std::size_t t = 0; t < 4; t++)
            {
                EXPECT_EQ(data.series()(i, c, t), patternAt(i, c, t))
                    << "at (" << i << ", " << c << ", " << t << ")";
            }
        }
    }
}

/// @brief Classes and lengths are kept per instance, in the order given.
TEST(DataSet, KeepsClassesAndLengthsInOrder)
{
    const DataSet data(patterned(4, 1, 6), {3, 1, 3, 2}, {6, 2, 4, 5});

    EXPECT_EQ(Labels(data.classes().begin(), data.classes().end()),
              (Labels{3, 1, 3, 2}));
    EXPECT_EQ(Labels(data.lengths().begin(), data.lengths().end()),
              (Labels{6, 2, 4, 5}));
}

/// @brief Without lengths, every instance spans the full padded length, as
///   Python's `train_length=None` does.
TEST(DataSet, LengthsDefaultToTheFullWidth)
{
    const DataSet data(patterned(3, 2, 7), {0, 0, 1});

    EXPECT_EQ(Labels(data.lengths().begin(), data.lengths().end()),
              (Labels{7, 7, 7}));
    EXPECT_EQ(data.shortestLength(), 7U);
}

/// @brief The shortest length is the minimum over instances, which is what
///   `Parameters::validate()` checks every window against.
TEST(DataSet, FindsTheShortestLength)
{
    const DataSet data(patterned(4, 1, 9), {0, 1, 0, 1}, {9, 6, 3, 8});

    EXPECT_EQ(data.shortestLength(), 3U);
}

/// @brief The class labels are sorted and unique, like `/parameters/
///   class_labels` and Python's `unique()`; any `int32` is a label.
TEST(DataSet, ListsTheClassLabelsSortedAndUnique)
{
    const DataSet data(patterned(6, 1, 3), {2, -1, 2, 7, -1, 2});

    EXPECT_EQ(data.classLabels(), (Labels{-1, 2, 7}));
}

/// @brief One class is a legal training set: one label.
TEST(DataSet, AcceptsASingleClass)
{
    const DataSet data(patterned(3, 1, 3), {5, 5, 5});

    EXPECT_EQ(data.classLabels(), (Labels{5}));
}

/// @brief The padding beyond each instance's length is zero afterwards,
///   whatever it held, and the samples before it are untouched.
TEST(DataSet, ZeroesThePadding)
{
    Series series = patterned(2, 2, 5);
    const DataSet data(std::move(series), {0, 1}, {3, 5});

    for (std::size_t c = 0; c < 2; c++)
    {
        for (std::size_t t = 0; t < 3; t++)
        {
            EXPECT_EQ(data.series()(0, c, t), patternAt(0, c, t))
                << "useful sample (0, " << c << ", " << t << ") changed";
        }
        for (std::size_t t = 3; t < 5; t++)
        {
            EXPECT_EQ(data.series()(0, c, t), Real{0})
                << "padding (0, " << c << ", " << t << ") not zeroed";
        }
        // The full-length instance has no padding.
        for (std::size_t t = 0; t < 5; t++)
        {
            EXPECT_EQ(data.series()(1, c, t), patternAt(1, c, t));
        }
    }
}

/// @brief Non-finite values in the padding are not data: they are accepted,
///   and do not survive construction.
TEST(DataSet, AcceptsNonFiniteValuesInThePadding)
{
    Series series = patterned(2, 1, 4);
    series(0, 0, 2) = nan_value;
    series(0, 0, 3) = infinity;
    series(1, 0, 1) = -infinity;

    const DataSet data(std::move(series), {0, 1}, {2, 1});

    for (const Real value : data.series().values())
    {
        EXPECT_TRUE(std::isfinite(value));
    }
}

/// @brief A rank may own no instances under MPI; channels and samples still
///   exist, and everything per instance is empty.
TEST(DataSet, AcceptsAnEmptySlice)
{
    const DataSet data(Series{0, 2, 5}, {}, {});

    EXPECT_EQ(data.instances(), 0U);
    EXPECT_EQ(data.channels(), 2U);
    EXPECT_EQ(data.maxLength(), 5U);
    EXPECT_TRUE(data.classes().empty());
    EXPECT_TRUE(data.lengths().empty());
    EXPECT_TRUE(data.classLabels().empty());
    EXPECT_EQ(data.shortestLength(), 0U);
}

/// @brief Moving a data set hands over the block, as moving a tensor does.
TEST(DataSet, MovesWithoutCopying)
{
    DataSet source(patterned(2, 1, 3), {4, 9}, {3, 2});
    const Real *const block = source.series().data();

    const DataSet moved(std::move(source));
    EXPECT_EQ(moved.series().data(), block);
    EXPECT_EQ(moved.instances(), 2U);
    EXPECT_EQ(moved.classLabels(), (Labels{4, 9}));

    DataSet assigned(patterned(1, 1, 1), {0});
    DataSet other(patterned(2, 1, 3), {4, 9}, {3, 2});
    const Real *const other_block = other.series().data();
    assigned = std::move(other);
    EXPECT_EQ(assigned.series().data(), other_block);
    EXPECT_EQ(assigned.instances(), 2U);
}

// --- Non-finite values ------------------------------------------------------

/// @brief A NaN inside an instance's length is rejected with its location.
TEST(DataSet, RejectsANaNWithItsLocation)
{
    Series series = patterned(3, 2, 5);
    series(1, 1, 3) = nan_value;

    const Location where = nonFiniteIn(std::move(series), {0, 1, 0}, {5, 5, 5});

    EXPECT_EQ(where.instance, 1U);
    EXPECT_EQ(where.channel, 1U);
    EXPECT_EQ(where.time, 3U);
}

/// @brief Either infinity is rejected as a NaN is.
TEST(DataSet, RejectsAnInfinity)
{
    for (const Real bad : {infinity, -infinity})
    {
        Series series = patterned(2, 3, 4);
        series(0, 2, 1) = bad;

        const Location where = nonFiniteIn(std::move(series), {0, 1}, {4, 4});

        EXPECT_EQ(where.instance, 0U) << bad;
        EXPECT_EQ(where.channel, 2U) << bad;
        EXPECT_EQ(where.time, 1U) << bad;
    }
}

/// @brief The last useful sample is checked: the boundary is the length, not
///   the length minus one.
TEST(DataSet, ChecksTheLastUsefulSample)
{
    Series series = patterned(2, 1, 6);
    series(1, 0, 3) = nan_value;

    const Location where = nonFiniteIn(std::move(series), {0, 1}, {6, 4});

    EXPECT_EQ(where.instance, 1U);
    EXPECT_EQ(where.channel, 0U);
    EXPECT_EQ(where.time, 3U);
}

/// @brief With several bad values, the first in row-major order -- instance,
///   then channel, then time -- is the one reported.
TEST(DataSet, ReportsTheFirstNonFiniteValue)
{
    Series series = patterned(3, 2, 5);
    series(2, 0, 0) = nan_value;
    series(1, 1, 4) = infinity;
    series(1, 1, 2) = nan_value;

    const Location where = nonFiniteIn(std::move(series), {0, 1, 0}, {5, 5, 5});

    EXPECT_EQ(where.instance, 1U);
    EXPECT_EQ(where.channel, 1U);
    EXPECT_EQ(where.time, 2U);
}

// --- Rejected shapes --------------------------------------------------------

/// @brief The series are `(tau, m, T)`: no other rank is accepted, including
///   an empty or moved-from tensor. Python's 2-D single-channel shortcut is
///   the reader's business, not the data set's.
TEST(DataSet, RejectsATensorOfAnotherRank)
{
    EXPECT_NE(rejectionOf(Series{}, {}, {}), "");
    EXPECT_NE(rejectionOf(Series{2, 5}, {0, 1}, {5, 5}), "");
    EXPECT_NE(rejectionOf(Series{2, 1, 1, 5}, {0, 1}, {5, 5}), "");
}

/// @brief The two-argument form rejects another rank too, rather than reading
///   a third extent that does not exist to build the default lengths.
TEST(DataSet, RejectsAnotherRankWithoutLengths)
{
    EXPECT_THROW(DataSet(Series{}, {}), altx::Error);
    EXPECT_THROW(DataSet(Series{2, 5}, {0, 1}), altx::Error);
    EXPECT_THROW(DataSet(Series{2, 1, 1, 5}, {0, 1}), altx::Error);
}

/// @brief Instances may be absent, but channels and samples may not.
TEST(DataSet, RejectsAnEmptyChannelOrTimeAxis)
{
    EXPECT_NE(rejectionOf(Series{3, 0, 5}, {0, 1, 0}, {5, 5, 5}), "");
    EXPECT_NE(rejectionOf(Series{3, 2, 0}, {0, 1, 0}, {1, 1, 1}), "");
}

/// @brief There is exactly one class per instance; the message gives both
///   counts.
TEST(DataSet, RejectsAClassCountThatDiffersFromTheInstances)
{
    const std::string too_few =
        rejectionOf(patterned(4, 1, 3), {0, 1}, {3, 3, 3, 3});
    EXPECT_NE(too_few.find('4'), std::string::npos) << too_few;
    EXPECT_NE(too_few.find('2'), std::string::npos) << too_few;

    const std::string too_many =
        rejectionOf(patterned(4, 1, 3), {0, 1, 0, 1, 0, 1, 0}, {3, 3, 3, 3});
    EXPECT_NE(too_many.find('7'), std::string::npos) << too_many;

    // The two-argument form checks it too.
    try
    {
        const DataSet data(patterned(4, 1, 3), {0, 1, 0});
        ADD_FAILURE() << "accepted three classes for four instances";
    }
    catch (const altx::Error &)
    {
        SUCCEED();
    }
}

/// @brief There is exactly one length per instance; the message gives both
///   counts.
TEST(DataSet, RejectsALengthCountThatDiffersFromTheInstances)
{
    const std::string too_few =
        rejectionOf(patterned(4, 1, 3), {0, 1, 0, 1}, {3});
    EXPECT_NE(too_few.find('4'), std::string::npos) << too_few;
    EXPECT_NE(too_few.find('1'), std::string::npos) << too_few;

    const std::string too_many =
        rejectionOf(patterned(4, 1, 3), {0, 1, 0, 1}, {3, 3, 3, 3, 3, 3, 3});
    EXPECT_NE(too_many.find('7'), std::string::npos) << too_many;
}

/// @brief A length must lie in `[1, T]`: an instance with no samples, a
///   negative length from a corrupt file, and one longer than the padding are
///   all rejected, and the message names the value.
TEST(DataSet, RejectsALengthOutsideThePaddedWidth)
{
    const std::string zero =
        rejectionOf(patterned(3, 1, 5), {0, 1, 0}, {5, 0, 5});
    EXPECT_NE(zero.find('0'), std::string::npos) << zero;

    const std::string negative =
        rejectionOf(patterned(3, 1, 5), {0, 1, 0}, {5, 5, -3});
    EXPECT_NE(negative.find("-3"), std::string::npos) << negative;

    const std::string too_long =
        rejectionOf(patterned(3, 1, 5), {0, 1, 0}, {5, 6, 5});
    EXPECT_NE(too_long.find('6'), std::string::npos) << too_long;
}

/// @brief The full padded width itself is a legal length.
TEST(DataSet, AcceptsTheFullWidthAsALength)
{
    const DataSet data(patterned(2, 1, 5), {0, 1}, {5, 1});

    EXPECT_EQ(data.shortestLength(), 1U);
}

}  // namespace
