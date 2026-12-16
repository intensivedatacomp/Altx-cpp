#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include "core/Real.hpp"

namespace altx
{
namespace dist
{

class IndexRange
{
public:
    std::size_t begin;
    std::size_t end;
    bool operator==(const IndexRange &other) const noexcept = default;
    std::size_t size() const noexcept { return end - begin; }
};

inline IndexRange blockRange(std::size_t total, int rank, int size) {}

class Communicator
{
public:
    Communicator() = default;
    Communicator(const Communicator &) = delete;
    Communicator &operator=(const Communicator &) = delete;
    virtual int rank() const noexcept = 0;
    virtual int size() const noexcept = 0;
    virtual std::vector<Real> allGather(std::span<const Real> local) const = 0;
    virtual std::vector<std::int32_t> allGather(
        std::span<const std::int32_t> local) const = 0;
    virtual void allReduceSum(std::span<std::uint64_t> values) const = 0;
    [[noreturn]] virtual void abort(int exit_code) const noexcept = 0;
    IndexRange localRange(std::size_t total) const {}
    virtual ~Communicator() = default;
};

}  // namespace dist
}  // namespace altx
