/// @file
/// @brief The communicator of a single process: altx::dist::SerialComm.
///
/// The default distribution, compiled into every build. With it, the serial
/// build runs the same code as an MPI one with a single rank
/// (DevelopmentPlan.md, "Two orthogonal axes, not three versions").

#pragma once

#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

#include "core/Real.hpp"
#include "dist/Communicator.hpp"

namespace altx
{
namespace dist
{

/// @brief A job of one process: rank 0 of 1, where every collective
///   operation returns its input.
///
/// `final`: other kinds of distribution derive from Communicator, not from
/// this.
class SerialComm final : public Communicator
{
public:
    /// @brief The only rank.
    /// @return 0.
    int rank() const noexcept override { return 0; }
    /// @brief A job of one.
    /// @return 1.
    int size() const noexcept override { return 1; }
    /// @brief Gathering from one rank is copying its values.
    /// @param local This rank's values.
    /// @return A copy of @p local.
    std::vector<Real> allGather(std::span<const Real> local) const override
    {
        return {local.begin(), local.end()};
    }
    /// @brief Gathering from one rank is copying its values.
    /// @param local This rank's values.
    /// @return A copy of @p local.
    std::vector<std::int32_t> allGather(
        std::span<const std::int32_t> local) const override
    {
        return {local.begin(), local.end()};
    }
    /// @brief Summing over one rank changes nothing.
    /// @param values The counters, left as they are.
    void allReduceSum(std::span<std::uint64_t> values
                      [[maybe_unused]]) const override
    {
    }
    /// @brief Ends the process at once with @p exit_code.
    ///
    /// `std::_Exit`, as `MPI_Abort` does: no static destructors, no `atexit`
    /// handlers -- which would, for instance, let HDF5 finish a half-written
    /// file -- and no flushing. That is safe because altx::Logger flushes
    /// every line it writes; and unlike `std::exit`, it is safe while other
    /// threads, such as an OpenMP team, are still running.
    /// @param exit_code The status the process ends with.
    // LCOV_EXCL_START: SerialCommDeathTest runs this in a child process, and
    // std::_Exit skips the handler that writes gcov's counts, so the run is
    // never recorded.
    [[noreturn]] void abort(int exit_code) const noexcept override
    {
        std::_Exit(exit_code);
    }
    // LCOV_EXCL_STOP
};

}  // namespace dist
}  // namespace altx
