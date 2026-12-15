/// @file
/// @brief The in-memory data set: altx::io::DataSet, and the scalar type
///   altx::Real.
///
/// A DataSet holds what `/data/train` or `/data/test` of an ALTX file holds --
/// padded series, one class label and one useful length per instance -- with
/// no HDF5 in it (DevelopmentPlan.md, milestone 1, item 10). Keeping it apart
/// from `AltxFile` lets the algorithm be tested with hand-built data.
/// tests/unit/test_dataset.cpp pins the rules.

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

/// @brief The scalar type of the algorithm, `double` or `float`, chosen at
///   configure time by `ALTX_SCALAR` (DevelopmentPlan.md, "Scalar type").
using Real = ALTX_SCALAR;

namespace io
{

/// @brief A quiet NaN of the build's scalar type.
constexpr Real nan_value = std::numeric_limits<Real>::quiet_NaN();
/// @brief Positive infinity of the build's scalar type.
constexpr Real infinity = std::numeric_limits<Real>::infinity();

/// @brief A set of instances: padded series, a class label and a useful length
///   for each.
///
/// The series are one `(tau, m, T)` tensor -- instances, channels, samples --
/// padded to the width `T`, never ragged (rule 10 of "The ALTX file").
/// Classes and lengths are `int32`, as the file stores them (rule 5).
///
/// A DataSet that exists is valid, as an altx::RLK is: the constructor checks
/// the shape, the counts and the lengths, rejects any NaN or infinity inside a
/// useful length, and zeroes the padding, so no non-finite value remains
/// anywhere ("Numerical policy"). An empty slice, `tau == 0`, is legal: under
/// MPI a rank may own no instances. Move-only, as its tensor is.
class DataSet
{
public:
    /// @brief Takes over the series, and checks them against the classes and
    ///   lengths.
    /// @param series The `(tau, m, T)` series. Bound by reference, so that
    ///   the two-argument constructor can read it before it is taken; it is
    ///   moved from, even if the constructor throws.
    /// @param classes The class label of each instance; any `int32`.
    /// @param lengths The useful length of each instance, in `[1, T]`;
    ///   samples beyond it are padding.
    /// @throws altx::ParameterError If the rank is not 3, `m` or `T` is 0,
    ///   the number of classes or lengths differs from `tau`, or a length lies
    ///   outside `[1, T]`.
    /// @throws altx::NonFiniteError If a NaN or an infinity lies inside a
    ///   useful length; the first one, by instance, channel, then time.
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
    /// @brief As the three-argument constructor, with every instance spanning
    ///   the full width `T`, as Python's `train_length=None` does.
    /// @param series The `(tau, m, T)` series; moved in.
    /// @param classes The class label of each instance.
    /// @throws altx::ParameterError As for the three-argument constructor.
    /// @throws altx::NonFiniteError As for the three-argument constructor.
    DataSet(Tensor<Real> series, std::vector<std::int32_t> classes)
        : DataSet(std::move(series), std::move(classes),
                  makeLengthVector(series))
    {
    }
    /// @brief Not copyable: the series may be gigabytes.
    DataSet(const DataSet &) = delete;
    /// @brief Not copyable: the series may be gigabytes.
    /// @return Never; deleted.
    DataSet &operator=(const DataSet &) = delete;
    /// @brief Takes over the series, classes and lengths of @p other,
    ///   allocating nothing.
    /// @param other The data set to move from.
    DataSet(DataSet &&other) noexcept = default;
    /// @brief Releases this data set, then takes over @p other's.
    /// @param other The data set to move from.
    /// @return `*this`.
    DataSet &operator=(DataSet &&other) noexcept = default;

    /// @brief The series, with the padding zeroed.
    /// @return The `(tau, m, T)` tensor; the very block that was handed in.
    const Tensor<Real> &series() const noexcept { return my_series; }
    /// @brief The class label of each instance, in order.
    /// @return A view of `tau` labels, valid as long as the data set.
    std::span<const std::int32_t> classes() const noexcept
    {
        return my_classes;
    }
    /// @brief The useful length of each instance, in order.
    /// @return A view of `tau` lengths, each in `[1, T]`, valid as long as the
    ///   data set.
    std::span<const std::int32_t> lengths() const noexcept
    {
        return my_lengths;
    }
    /// @brief The number of instances.
    /// @return `tau`; 0 for an empty slice.
    std::size_t instances() const noexcept { return my_series.shape()[0]; }
    /// @brief The number of channels.
    /// @return `m`, at least 1.
    std::size_t channels() const noexcept { return my_series.shape()[1]; }
    /// @brief The padded width of the series.
    /// @return `T`, the third extent of series(), at least 1.
    std::size_t maxLength() const noexcept
    {
        if (my_lengths.empty())
        {
            return my_series.shape()[2];
        }
        return static_cast<std::size_t>(
            *std::max_element(my_lengths.begin(), my_lengths.end()));
    }
    /// @brief The shortest useful length, which `Parameters::validate()`
    ///   checks every window against.
    /// @return The minimum of lengths(); 0 for an empty slice.
    std::size_t shortestLength() const noexcept
    {
        if (my_lengths.empty())
        {
            return 0U;
        }
        return static_cast<std::size_t>(
            *std::min_element(my_lengths.begin(), my_lengths.end()));
    }
    /// @brief The distinct class labels, as `/parameters/class_labels` holds
    ///   them.
    /// @return The labels, sorted ascending and unique; empty for an empty
    ///   slice.
    std::vector<std::int32_t> classLabels() const
    {
        std::set<std::int32_t> unique_labels(my_classes.begin(),
                                             my_classes.end());
        std::vector<std::int32_t> ret(unique_labels.begin(),
                                      unique_labels.end());
        return ret;
    }

private:
    /// The `(tau, m, T)` series, padding zeroed.
    Tensor<Real> my_series;
    /// The class label of each instance.
    std::vector<std::int32_t> my_classes;
    /// The useful length of each instance.
    std::vector<std::int32_t> my_lengths;
    /// @brief The default lengths: `T` for every instance.
    /// @param series The series, read before the constructor takes it.
    /// @return `tau` copies of `T`; empty if the rank is not 3, which the
    ///   constructor then rejects.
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
