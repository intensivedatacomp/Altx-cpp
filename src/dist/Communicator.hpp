/// @file
/// @brief The interface between processes: altx::dist::Communicator, and the
///   decomposition of an index space over ranks, altx::dist::blockRange.
///
/// Distribution is one of the two orthogonal axes (DevelopmentPlan.md, "Two
/// orthogonal axes, not three versions"). Every interaction between processes
/// goes through a Communicator, so the single-process build -- SerialComm --
/// runs the same code path as the MPI build, and no algorithm file mentions
/// MPI. This header is compiled in every configuration and must never include
/// `<mpi.h>`; only `MpiComm` may. tests/unit/test_communicator.cpp pins the
/// rules.

#pragma once

#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/Real.hpp"

namespace altx
{
/// @brief The distribution of the work over processes.
namespace dist
{

/// @brief A half-open range of indices, `[begin, end)`: the slice of an index
///   space that one rank owns.
class IndexRange
{
public:
    /// The first index in the range.
    std::size_t begin;
    /// One past the last index in the range; equal to #begin when empty.
    std::size_t end;
    /// @brief Two ranges are equal when both ends are.
    /// @param other The range to compare with.
    /// @return Whether #begin and #end both match.
    bool operator==(const IndexRange &other) const noexcept = default;
    /// @brief The number of indices in the range.
    /// @return `end - begin`.
    std::size_t size() const noexcept { return end - begin; }
};

/// @brief The slice of `[0, total)` that one rank owns, when the range is
///   split evenly over all ranks.
///
/// The slices are contiguous and in rank order, and their lengths differ by at
/// most one, the longer ones on the lowest ranks. Concatenated in rank order
/// they are therefore the serial order, which keeps the law order of an MPI
/// run identical to that of a serial one (DevelopmentPlan.md, "Parallel
/// decomposition"). No intermediate value exceeds @p total, so any
/// `std::size_t` is safe. A pure function, so the decomposition is tested for
/// many ranks without `mpirun`.
/// @param total The number of indices to split, e.g. the training windows.
/// @param rank The rank whose slice is wanted, in `[0, size)`.
/// @param size The number of ranks; at least 1.
/// @return The slice; empty, at the end of the range, when @p total is less
///   than @p size and @p rank is past the last index.
/// @throws altx::Error If @p size is below 1 or @p rank lies outside
///   `[0, size)`; the message names the value.
inline IndexRange blockRange(std::size_t total, int rank, int size)
{
    if (size < 1)
    {
        throw Error(
            std::format("There must be at least 1 rank, got {}.", size));
    }
    if (rank < 0 || rank > size - 1)
    {
        throw Error(std::format("The rank must be in range [0, {}), got {}.",
                                size, rank));
    }
    std::size_t size_pos = static_cast<std::size_t>(size);
    std::size_t rank_pos = static_cast<std::size_t>(rank);
    std::size_t min_length = total / size_pos;
    std::size_t n_more = total % size_pos;
    std::size_t begin = 0;
    std::size_t end = 0;
    if (rank_pos < n_more)
    {
        begin = rank_pos * (min_length + 1);
        end = begin + min_length + 1;
    }
    else
    {
        begin = (n_more * (min_length + 1)) + (rank_pos - n_more) * min_length;
        end = begin + min_length;
    }
    return IndexRange{begin, end};
}

/// @brief Everything the algorithm needs from the other processes of a job.
///
/// Only what the decomposition uses: the rank and the number of ranks, a
/// gather-to-all of the laws and their classes, an in-place sum of integer
/// counters, and an abort. Components receive a `const Communicator &`.
/// SerialComm is the implementation for a single process; `MpiComm` will be
/// the other, added as a file only to MPI builds.
///
/// Neither copyable nor movable: it is a polymorphic base, and a copy would
/// slice. Implementations inherit that.
class Communicator
{
public:
    /// @brief Not copyable: a polymorphic base would slice.
    Communicator(const Communicator &) = delete;
    /// @brief Not copyable: a polymorphic base would slice.
    /// @return Never; deleted.
    Communicator &operator=(const Communicator &) = delete;
    /// @brief This process's rank.
    /// @return A rank in `[0, size())`; an `int`, as MPI and altx::Logger
    ///   have it.
    virtual int rank() const noexcept = 0;
    /// @brief The number of processes in the job.
    /// @return At least 1.
    virtual int size() const noexcept = 0;
    /// @brief Gathers every rank's laws to every rank.
    /// @param local This rank's values; may be empty, and may differ in length
    ///   between ranks.
    /// @return All ranks' values concatenated in rank order -- rank 0's
    ///   first -- identical on every rank.
    virtual std::vector<Real> allGather(std::span<const Real> local) const = 0;
    /// @brief Gathers every rank's law classes to every rank.
    /// @param local This rank's values; may be empty, and may differ in length
    ///   between ranks.
    /// @return All ranks' values concatenated in rank order, identical on
    ///   every rank.
    virtual std::vector<std::int32_t> allGather(
        std::span<const std::int32_t> local) const = 0;
    /// @brief Sums counters over all ranks, in place.
    ///
    /// Integers only: a floating-point sum would depend on the order in which
    /// the ranks are combined, and the result must not.
    /// @param values This rank's counters on entry; the sums over all ranks on
    ///   return, on every rank. Every rank passes the same number of counters.
    virtual void allReduceSum(std::span<std::uint64_t> values) const = 0;
    /// @brief Ends the whole job at once.
    ///
    /// Called by a rank's entry point when an exception reaches it: a rank
    /// that simply stopped would leave the others waiting in a collective
    /// forever (DevelopmentPlan.md, "Other development choices").
    /// @param exit_code The status the job ends with.
    [[noreturn]] virtual void abort(int exit_code) const noexcept = 0;
    /// @brief This rank's slice of an index space: blockRange() with rank()
    ///   and size().
    /// @param total The number of indices to split.
    /// @return This rank's slice.
    IndexRange localRange(std::size_t total) const
    {
        return blockRange(total, rank(), size());
    }
    /// @brief Virtual, so an implementation can be owned through the base.
    virtual ~Communicator() = default;

protected:
    /// @brief Nothing to set up; implementations do their own.
    Communicator() = default;
};

}  // namespace dist
}  // namespace altx
