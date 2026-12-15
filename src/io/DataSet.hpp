#pragma once

#include <cstdint>
#include <vector>

#include "core/Tensor.hpp"

namespace altx
{

using Real = ALTX_SCALAR;

namespace io
{

class DataSet
{
public:
    DataSet(Tensor<Real> series, std::vector<std::int32_t> classes,
            std::vector<std::int32_t> lengths);
    DataSet(Tensor<Real> series, std::vector<std::int32_t> classes);
    DataSet(const DataSet &) = delete;
    DataSet &operator=(const DataSet &) = delete;
    DataSet(DataSet &&other) noexcept = default;
    DataSet &operator=(DataSet &&other) noexcept = default;

    const Tensor<Real> &series() const noexcept;
    std::span<const std::int32_t> classes() const noexcept;
    std::span<const std::int32_t> lengths() const noexcept;
    std::size_t instances() const noexcept;
    std::size_t channels() const noexcept;
    std::size_t maxLength() const noexcept;
    std::size_t shortestLength() const noexcept;
    std::vector<std::int32_t> classLabels() const;
};

}  // namespace io
}  // namespace altx
