#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <set>
#include <utility>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/Tensor.hpp"

namespace altx
{

using Real = ALTX_SCALAR;

namespace io
{

/// @brief A quiet NaN of the build's scalar type.
constexpr Real nan_value = std::numeric_limits<Real>::quiet_NaN();
/// @brief Positive infinity of the build's scalar type.
constexpr Real infinity = std::numeric_limits<Real>::infinity();

class DataSet
{
public:
    DataSet(Tensor<Real> &&series, std::vector<std::int32_t> classes,
            std::vector<std::int32_t> lengths)
        : my_series(std::move(series)),
          my_classes(std::move(classes)),
          my_lengths(std::move(lengths))
    {
        if (my_series.rank() != 3)
        {
            throw ParameterError(std::format(
                "The rank of the series Tensor must be 3, but got {}.",
                my_series.rank()));
        }
        if (my_series.shape()[1] == 0)
        {
            throw ParameterError(std::format(
                "The number of features cannot be 0 for a time series."));
        }
        if (my_series.shape()[2] == 0)
        {
            throw ParameterError(
                std::format("The length of a time series cannot be 0."));
        }
        if (my_series.shape()[0] != my_classes.size())
        {
            throw ParameterError(
                std::format("The number of instances in series is {}; however "
                            "only {} classes were given.",
                            my_series.shape()[0], my_classes.size()));
        }
        if (my_series.shape()[0] != my_lengths.size())
        {
            throw ParameterError(
                std::format("The number of instances in series is {}; however "
                            "only {} lengths were given.",
                            my_series.shape()[0], my_lengths.size()));
        }
        for (std::size_t i = 0; i < my_lengths.size(); ++i)
        {
            if (my_lengths[i] < 1 ||
                static_cast<std::size_t>(my_lengths[i]) > my_series.shape()[2])
            {
                throw ParameterError(
                    std::format("The lengths must be in range [1, {}], got {}",
                                my_series.shape()[2], my_lengths[i]));
            }
        }
        for (std::size_t i = 0; i < my_series.shape()[0]; ++i)
        {
            for (std::size_t j = 0; j < my_series.shape()[1]; ++j)
            {
                for (std::size_t k = static_cast<std::size_t>(my_lengths[i]);
                     k < my_series.shape()[2]; ++k)
                {
                    my_series.at(i, j, k) = 0U;
                }
            }
        }
        for (std::size_t i = 0; i < my_series.shape()[0]; ++i)
        {
            for (std::size_t j = 0; j < my_series.shape()[1]; ++j)
            {
                for (std::size_t k = 0;
                     k < static_cast<std::size_t>(my_lengths[i]); ++k)
                {
                    if (std::isnan(my_series.at(i, j, k)) ||
                        std::isinf(my_series.at(i, j, k)))
                    {
                        throw NonFiniteError(i, j, k);
                    }
                }
            }
        }
    }
    DataSet(Tensor<Real> series, std::vector<std::int32_t> classes)
        : DataSet(std::move(series), std::move(classes),
                  makeLengthVector(series))
    {
    }
    DataSet(const DataSet &) = delete;
    DataSet &operator=(const DataSet &) = delete;
    DataSet(DataSet &&other) noexcept = default;
    DataSet &operator=(DataSet &&other) noexcept = default;

    const Tensor<Real> &series() const noexcept { return my_series; }
    std::span<const std::int32_t> classes() const noexcept
    {
        return my_classes;
    }
    std::span<const std::int32_t> lengths() const noexcept
    {
        return my_lengths;
    }
    std::size_t instances() const noexcept { return my_series.shape()[0]; }
    std::size_t channels() const noexcept { return my_series.shape()[1]; }
    std::size_t maxLength() const noexcept
    {
        if (my_lengths.empty())
        {
            return my_series.shape()[2];
        }
        return static_cast<std::size_t>(
            *std::max_element(my_lengths.begin(), my_lengths.end()));
    }
    std::size_t shortestLength() const noexcept
    {
        if (my_lengths.empty())
        {
            return 0U;
        }
        return static_cast<std::size_t>(
            *std::min_element(my_lengths.begin(), my_lengths.end()));
    }
    std::vector<std::int32_t> classLabels() const
    {
        std::set<std::int32_t> unique_labels(my_classes.begin(),
                                             my_classes.end());
        std::vector<std::int32_t> ret(unique_labels.begin(),
                                      unique_labels.end());
        return ret;
    }

private:
    Tensor<Real> my_series;
    std::vector<std::int32_t> my_classes;
    std::vector<std::int32_t> my_lengths;
    static std::vector<std::int32_t> makeLengthVector(
        const Tensor<Real> &series)
    {
        std::vector<std::int32_t> length;
        if (series.rank() == 3)
        {
            length.assign(series.shape()[0],
                          static_cast<std::int32_t>(series.shape()[2]));
        }
        return length;
    };
};

}  // namespace io
}  // namespace altx
