#pragma once

#include <vector>

#include "core/Real.hpp"
#include "dist/Communicator.hpp"

namespace altx
{
namespace dist
{

class SerialComm final : public Communicator
{
public:
    int rank() const noexcept override { return 0; }
    int size() const noexcept override { return 1; }
    std::vector<Real> allGather(std::span<const Real> local) const override
    {
        std::vector<Real> ret;
        ret.assign(local.begin(), local.end());
        return ret;
    }
    std::vector<std::int32_t> allGather(
        std::span<const std::int32_t> local) const override
    {
        std::vector<std::int32_t> ret;
        ret.assign(local.begin(), local.end());
        return ret;
    }
    void allReduceSum(std::span<std::uint64_t> values) const override {}
    [[noreturn]] void abort(int exit_code) const noexcept override
    {
        std::_Exit(exit_code);
    }
};

}  // namespace dist
}  // namespace altx
