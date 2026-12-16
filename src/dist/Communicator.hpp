#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <span>
#include <vector>

#include "core/Exceptions.hpp"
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

inline IndexRange blockRange(std::size_t total, int rank, int size)
{
    if (size < 1)
    {
        throw ParameterError(
            std::format("There must be at least 1 rank, got {}.", size));
    }
    if (rank < 0 || rank > size - 1)
    {
        throw ParameterError(std::format(
            "The rank must be in range [0, {}), got {}.", size, rank));
    }
    std::size_t size_pos = static_cast<std::size_t>(size);
    std::size_t rank_pos = static_cast<std::size_t>(rank);
    std::size_t min_length = total / size_pos;
    std::size_t n_more = total - (min_length * size_pos);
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
    IndexRange localRange(std::size_t total) const
    {
        return blockRange(total, rank(), size());
    }
    virtual ~Communicator() = default;

private:
};

}  // namespace dist
}  // namespace altx
