/// @file
/// @brief The communicator of `dist/Communicator.hpp` and its serial
///   implementation in `dist/SerialComm.hpp`.
///
/// Distribution is one of the two orthogonal axes (DevelopmentPlan.md, "Two
/// orthogonal axes, not three versions"): every interaction between processes
/// goes through an abstract altx::dist::Communicator, so the single-process
/// build runs the same code path as the MPI build. What is pinned:
///
///   * **An interface, and nothing of MPI.** Communicator is abstract and
///     neither copyable nor movable; its headers do not include `<mpi.h>`.
///     A component holds a `const Communicator &`, and a class written only
///     against the interface -- the FakeComm below -- is a complete
///     implementation.
///   * **Only what the decomposition needs** ("Parallel decomposition"): the
///     rank and the number of ranks; a gather-to-all of a variable-length
///     buffer of laws (`Real`) and of their classes (`int32`), in rank order;
///     an in-place sum of integer counters; and an abort that ends the job,
///     since an exception escaping one rank would hang the others.
///   * **SerialComm is the trivial case**: rank 0 of 1, every collective
///     returns its input, and the local slice is everything.
///   * **The decomposition is a pure function.** altx::dist::blockRange splits
///     `[0, total)` into contiguous slices in rank order whose lengths differ
///     by at most one, the longer ones first. Concatenating them in rank order
///     is therefore the serial order, which is what keeps the law order of an
///     MPI run identical to a serial one. Being pure, it is tested here for
///     many ranks without `mpirun`.
///
/// Messages are checked for the offending values, never for exact wording.

#include <gtest/gtest.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/Real.hpp"
#include "dist/Communicator.hpp"
#include "dist/SerialComm.hpp"

// `<mpi.h>` defines MPI_VERSION. The communicator headers are compiled into
// every configuration, so pulling MPI in through them would break the
// non-MPI builds; only `MpiComm` may include it.
#ifdef MPI_VERSION
#error "dist/Communicator.hpp and dist/SerialComm.hpp must not include <mpi.h>"
#endif

namespace
{

using altx::Real;
using altx::dist::blockRange;
using altx::dist::Communicator;
using altx::dist::IndexRange;
using altx::dist::SerialComm;
using Labels = std::vector<std::int32_t>;
using Counters = std::vector<std::uint64_t>;

// --- Compile-time properties ------------------------------------------------

// An interface, with a virtual destructor so a derived communicator can be
// owned through a pointer to the base.
static_assert(std::is_abstract_v<Communicator>);
static_assert(std::has_virtual_destructor_v<Communicator>);

// The serial communicator is the default: a complete, final implementation
// that needs no arguments.
static_assert(std::is_base_of_v<Communicator, SerialComm>);
static_assert(std::is_final_v<SerialComm>);
static_assert(std::is_default_constructible_v<SerialComm>);

// The rank is an `int`, as MPI and altx::Logger have it, and asking cannot
// fail.
static_assert(
    std::is_same_v<decltype(std::declval<const Communicator &>().rank()), int>);
static_assert(
    std::is_same_v<decltype(std::declval<const Communicator &>().size()), int>);
static_assert(noexcept(std::declval<const Communicator &>().rank()));
static_assert(noexcept(std::declval<const Communicator &>().size()));

// One gather for the laws, one for their classes; both return a new buffer.
static_assert(
    std::is_same_v<decltype(std::declval<const Communicator &>().allGather(
                       std::declval<std::span<const Real>>())),
                   std::vector<Real>>);
static_assert(
    std::is_same_v<decltype(std::declval<const Communicator &>().allGather(
                       std::declval<std::span<const std::int32_t>>())),
                   std::vector<std::int32_t>>);

// Counters are summed in place. Integers only: a floating-point sum would
// depend on the order MPI combines the ranks in.
static_assert(
    std::is_same_v<decltype(std::declval<const Communicator &>().allReduceSum(
                       std::declval<std::span<std::uint64_t>>())),
                   void>);

// Aborting is the last thing a failing rank does; it must not throw.
static_assert(std::is_same_v<
              decltype(std::declval<const Communicator &>().abort(1)), void>);
static_assert(noexcept(std::declval<const Communicator &>().abort(1)));

// The slice of a rank.
static_assert(std::is_same_v<decltype(std::declval<const Communicator &>()
                                          .localRange(std::size_t{1})),
                             IndexRange>);
static_assert(
    std::is_same_v<decltype(blockRange(std::size_t{1}, 0, 1)), IndexRange>);

// A plain pair of indices, built with braces and compared with ==.
static_assert(std::is_aggregate_v<IndexRange>);
static_assert(std::is_trivially_copyable_v<IndexRange>);
static_assert(std::equality_comparable<IndexRange>);
static_assert(std::is_same_v<decltype(IndexRange::begin), std::size_t>);
static_assert(std::is_same_v<decltype(IndexRange::end), std::size_t>);
static_assert(
    std::is_same_v<decltype(std::declval<const IndexRange &>().size()),
                   std::size_t>);
static_assert(noexcept(std::declval<const IndexRange &>().size()));

// --- Helpers ----------------------------------------------------------------

/// @brief A communicator that claims to be any rank of any size, written
///   against the interface alone.
///
/// That it compiles is the proof that the interface is complete and
/// implementable from outside the library; it also lets the non-virtual
/// localRange() be checked for a rank other than 0.
class FakeComm final : public Communicator
{
public:
    /// @brief Pretends to be one rank of a job.
    /// @param rank The rank to report.
    /// @param size The number of ranks to report.
    FakeComm(int rank, int size) : my_rank(rank), my_size(size) {}

    /// @brief The rank given to the constructor.
    /// @return The rank.
    int rank() const noexcept override { return my_rank; }
    /// @brief The size given to the constructor.
    /// @return The number of ranks.
    int size() const noexcept override { return my_size; }
    /// @brief Not exercised; returns the local part only.
    /// @param local This rank's values.
    /// @return A copy of @p local.
    std::vector<Real> allGather(std::span<const Real> local) const override
    {
        return {local.begin(), local.end()};
    }
    /// @brief Not exercised; returns the local part only.
    /// @param local This rank's values.
    /// @return A copy of @p local.
    std::vector<std::int32_t> allGather(
        std::span<const std::int32_t> local) const override
    {
        return {local.begin(), local.end()};
    }
    /// @brief Not exercised; leaves the values as they are.
    /// @param values The counters, unchanged.
    void allReduceSum(std::span<std::uint64_t> values
                      [[maybe_unused]]) const override
    {
    }
    /// @brief Ends the process at once.
    /// @param exit_code The status to exit with.
    [[noreturn]] void abort(int exit_code) const noexcept override
    {
        std::_Exit(exit_code);
    }

private:
    int my_rank;  ///< The rank reported.
    int my_size;  ///< The number of ranks reported.
};

// A polymorphic base: copying or moving one would slice. The traits are false
// for any abstract class, so they are checked on implementations, which
// inherit what the base deletes -- FakeComm declares no copy or move itself.
static_assert(!std::is_copy_constructible_v<FakeComm>);
static_assert(!std::is_copy_assignable_v<FakeComm>);
static_assert(!std::is_move_constructible_v<FakeComm>);
static_assert(!std::is_move_assignable_v<FakeComm>);
static_assert(!std::is_copy_constructible_v<SerialComm>);
static_assert(!std::is_move_constructible_v<SerialComm>);

/// @brief Checks every property of a decomposition of `[0, total)` over
///   @p size ranks, recording a failure for each one broken.
/// @param total The number of indices to split.
/// @param size The number of ranks.
void expectPartition(std::size_t total, int size)
{
    SCOPED_TRACE(testing::Message() << "total " << total << ", size " << size);

    const std::size_t ranks = static_cast<std::size_t>(size);
    const std::size_t shorter = total / ranks;
    const std::size_t longer_count = total % ranks;

    std::size_t expected_begin = 0;
    for (int rank = 0; rank < size; rank++)
    {
        const IndexRange slice = blockRange(total, rank, size);
        const std::size_t index = static_cast<std::size_t>(rank);

        // Contiguous and in rank order: each starts where the previous ended.
        EXPECT_EQ(slice.begin, expected_begin) << "rank " << rank;
        EXPECT_LE(slice.begin, slice.end) << "rank " << rank;
        EXPECT_EQ(slice.size(), slice.end - slice.begin) << "rank " << rank;

        // Balanced: the first `total % size` ranks take one index more.
        const std::size_t expected_size =
            index < longer_count ? shorter + 1 : shorter;
        EXPECT_EQ(slice.size(), expected_size) << "rank " << rank;

        expected_begin = slice.end;
    }
    // Together they cover the range exactly.
    EXPECT_EQ(expected_begin, total);
}

/// @brief Calls blockRange with arguments that must be rejected, and returns
///   the message.
/// @param total The number of indices.
/// @param rank The rank.
/// @param size The number of ranks.
/// @return The `what()` of the altx::Error thrown; empty, with a test failure
///   recorded, if nothing or something else was thrown.
std::string rejectionOf(std::size_t total, int rank, int size)
{
    try
    {
        const IndexRange slice = blockRange(total, rank, size);
        ADD_FAILURE() << "accepted, as [" << slice.begin << ", " << slice.end
                      << ")";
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

// --- IndexRange -------------------------------------------------------------

/// @brief A range is half-open: its size is `end - begin`.
TEST(IndexRange, SizeIsEndMinusBegin)
{
    EXPECT_EQ((IndexRange{3, 8}.size()), 5U);
    EXPECT_EQ((IndexRange{4, 4}.size()), 0U);
}

/// @brief Two ranges are equal when both ends are.
TEST(IndexRange, ComparesBothEnds)
{
    EXPECT_EQ((IndexRange{1, 4}), (IndexRange{1, 4}));
    EXPECT_NE((IndexRange{1, 4}), (IndexRange{0, 4}));
    EXPECT_NE((IndexRange{1, 4}), (IndexRange{1, 5}));
}

// --- blockRange: the decomposition ------------------------------------------

/// @brief A worked example: 10 windows over 4 ranks are 3, 3, 2 and 2.
TEST(BlockRange, MatchesAHandComputedSplit)
{
    EXPECT_EQ(blockRange(10, 0, 4), (IndexRange{0, 3}));
    EXPECT_EQ(blockRange(10, 1, 4), (IndexRange{3, 6}));
    EXPECT_EQ(blockRange(10, 2, 4), (IndexRange{6, 8}));
    EXPECT_EQ(blockRange(10, 3, 4), (IndexRange{8, 10}));
}

/// @brief With fewer indices than ranks, the last ranks get empty slices --
///   placed at the end, not at zero, so the slices stay contiguous.
TEST(BlockRange, GivesEmptySlicesToTheLastRanks)
{
    EXPECT_EQ(blockRange(2, 0, 4), (IndexRange{0, 1}));
    EXPECT_EQ(blockRange(2, 1, 4), (IndexRange{1, 2}));
    EXPECT_EQ(blockRange(2, 2, 4), (IndexRange{2, 2}));
    EXPECT_EQ(blockRange(2, 3, 4), (IndexRange{2, 2}));
}

/// @brief Nothing to split gives every rank an empty slice at zero.
TEST(BlockRange, SplitsNothing)
{
    for (int rank = 0; rank < 3; rank++)
    {
        EXPECT_EQ(blockRange(0, rank, 3), (IndexRange{0, 0})) << rank;
    }
}

/// @brief One rank owns everything.
TEST(BlockRange, OneRankOwnsTheWholeRange)
{
    EXPECT_EQ(blockRange(17, 0, 1), (IndexRange{0, 17}));
}

/// @brief For every size from 1 to 9 and totals around the multiples of it,
///   the slices are contiguous, in rank order, balanced, and cover the range.
TEST(BlockRange, PartitionsEveryRangeEvenly)
{
    const std::vector<std::size_t> totals = {0, 1,  2,  5,   8,
                                             9, 10, 17, 100, 1001};
    for (int size = 1; size <= 9; size++)
    {
        for (const std::size_t total : totals)
        {
            expectPartition(total, size);
        }
    }
}

/// @brief The arithmetic does not overflow for a total near the largest
///   `std::size_t`, where `rank * total` would.
TEST(BlockRange, DoesNotOverflowNearTheLimit)
{
    constexpr std::size_t largest = std::numeric_limits<std::size_t>::max();

    expectPartition(largest, 1);
    expectPartition(largest, 3);
    expectPartition(largest, 7);
    expectPartition(largest - 1, 8);
    EXPECT_EQ(blockRange(largest, 6, 7).end, largest);
}

/// @brief A job has at least one rank, and a rank lies in `[0, size)`; the
///   message names the offending values.
TEST(BlockRange, RejectsAnImpossibleRankOrSize)
{
    EXPECT_NE(rejectionOf(10, 0, 0), "");

    const std::string negative_size = rejectionOf(10, 0, -3);
    EXPECT_NE(negative_size.find("-3"), std::string::npos) << negative_size;

    const std::string negative_rank = rejectionOf(10, -2, 4);
    EXPECT_NE(negative_rank.find("-2"), std::string::npos) << negative_rank;

    const std::string rank_is_size = rejectionOf(10, 4, 4);
    EXPECT_NE(rank_is_size.find('4'), std::string::npos) << rank_is_size;

    const std::string rank_too_large = rejectionOf(10, 7, 4);
    EXPECT_NE(rank_too_large.find('7'), std::string::npos) << rank_too_large;
}

// --- Communicator -----------------------------------------------------------

/// @brief localRange() is blockRange() for the communicator's own rank and
///   size, whatever the implementation.
TEST(Communicator, LocalRangeIsTheBlockOfItsRank)
{
    const FakeComm third_of_four(2, 4);
    const Communicator &comm = third_of_four;

    EXPECT_EQ(comm.localRange(10), (IndexRange{6, 8}));
    EXPECT_EQ(comm.localRange(10), blockRange(10, 2, 4));
}

// --- SerialComm -------------------------------------------------------------

/// @brief The serial communicator is rank 0 of a job of one.
TEST(SerialComm, IsRankZeroOfOne)
{
    const SerialComm serial;
    const Communicator &comm = serial;

    EXPECT_EQ(comm.rank(), 0);
    EXPECT_EQ(comm.size(), 1);
}

/// @brief Gathering from one rank returns that rank's values, in order.
TEST(SerialComm, AllGatherReturnsItsInput)
{
    const SerialComm serial;
    const Communicator &comm = serial;

    const std::vector<Real> laws = {Real{1.5}, Real{-2}, Real{0}, Real{4.25}};
    EXPECT_EQ(comm.allGather(std::span<const Real>(laws)), laws);

    const Labels classes = {3, -1, 3, 7};
    EXPECT_EQ(comm.allGather(std::span<const std::int32_t>(classes)), classes);
}

/// @brief A rank may own no laws; gathering nothing is legal.
TEST(SerialComm, AllGatherAcceptsAnEmptyBuffer)
{
    const SerialComm serial;
    const Communicator &comm = serial;

    EXPECT_TRUE(comm.allGather(std::span<const Real>()).empty());
    EXPECT_TRUE(comm.allGather(std::span<const std::int32_t>()).empty());
}

/// @brief Summing over one rank leaves every counter as it was.
TEST(SerialComm, AllReduceSumLeavesTheCounters)
{
    const SerialComm serial;
    const Communicator &comm = serial;

    Counters counters = {0, 5, 1234567890123ULL,
                         std::numeric_limits<std::uint64_t>::max()};
    const Counters before = counters;
    comm.allReduceSum(counters);
    EXPECT_EQ(counters, before);

    Counters none;
    comm.allReduceSum(none);
    EXPECT_TRUE(none.empty());
}

/// @brief The only rank owns the whole index space.
TEST(SerialComm, LocalRangeIsEverything)
{
    const SerialComm serial;

    EXPECT_EQ(serial.localRange(0), (IndexRange{0, 0}));
    EXPECT_EQ(serial.localRange(1001), (IndexRange{0, 1001}));
}

/// @brief Aborting ends the process with the code given, through the
///   interface as MPI_Abort would; nothing after it runs.
TEST(SerialCommDeathTest, AbortExitsWithTheCode)
{
    // The OpenMP runtime may have started threads; fork-and-exec is the
    // death test style that is safe with them.
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    EXPECT_EXIT(
        {
            const SerialComm serial;
            const Communicator &comm = serial;
            comm.abort(3);
        },
        testing::ExitedWithCode(3), "");
    EXPECT_EXIT(SerialComm().abort(1), testing::ExitedWithCode(1), "");
}

}  // namespace
