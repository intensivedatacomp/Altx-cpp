#pragma once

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
    std::vector<Real> allGather(std::span<const Real> local) const override;
    std::vector<std::int32_t> allGather(
        std::span<const std::int32_t> local) const override;
    void allReduceSum(std::span<std::uint64_t> values) const override;
    [[noreturn]] void abort(int exit_code) const noexcept override;

    ~SerialComm() = default;
};

}  // namespace dist
}  // namespace altx
