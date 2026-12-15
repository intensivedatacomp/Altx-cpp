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
};

}  // namespace io
}  // namespace altx
