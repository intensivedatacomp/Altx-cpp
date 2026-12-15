#pragma once

#include <algorithm>
#include <cstddef>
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
            std::vector<std::int32_t> lengths)
        : my_series(std::move(series)), my_classes(classes), my_lengths(lengths)
    {
    }
    DataSet(Tensor<Real> series, std::vector<std::int32_t> classes)
        : my_series(std::move(series)), my_classes(classes)
    {
        my_lengths.assign(classes.size(), my_series.shape()[2]);
    }
    DataSet(const DataSet &) = delete;
    DataSet &operator=(const DataSet &) = delete;
    DataSet(DataSet &&other) noexcept = default;
    DataSet &operator=(DataSet &&other) noexcept = default;

    const Tensor<Real> &series() const noexcept { return my_series; }
    std::span<const std::int32_t> classes() const noexcept {}
    std::span<const std::int32_t> lengths() const noexcept {}
    std::size_t instances() const noexcept { return my_series.shape()[0]; }
    std::size_t channels() const noexcept { return my_series.shape()[1]; }
    std::size_t maxLength() const noexcept
    {
        return static_cast<std::size_t>(
            *std::max_element(my_lengths.begin(), my_lengths.end()));
    }
    std::size_t shortestLength() const noexcept {}
    std::vector<std::int32_t> classLabels() const {}

private:
    Tensor<Real> my_series;
    std::vector<std::int32_t> my_classes;
    std::vector<std::int32_t> my_lengths;
};

}  // namespace io
}  // namespace altx
