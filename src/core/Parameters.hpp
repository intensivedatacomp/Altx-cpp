#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/RLK.hpp"

namespace altx
{

enum class Device
{
    Cpu,
    Gpu
};

enum class Statistic
{
    Mean,
    Variance,
    ExcessKurtosis,
    Moment,
    MeanAll
};

class ExtractionMethod
{
public:
    ExtractionMethod() = delete;
    static ExtractionMethod parse(std::string_view method);
    Statistic statistic() const noexcept;
    int order() const noexcept;
    std::optional<double> quantile() const noexcept;
    std::string toString() const;
    bool operator==(const ExtractionMethod &other) const noexcept = default;

private:
    ExtractionMethod(Statistic stat, std::optional<double> quantile, int order);
    Statistic my_statistic;
    std::optional<double> my_quantile;
    int my_order;
};

class Parameters
{
public:
    std::vector<int> window_lengths, law_dimensions, window_steps;
    std::vector<ExtractionMethod> extraction_methods;
    Device device;
    bool save_laws, save_input, save_multiplied;
    bool operator==(const Parameters &other) const noexcept = default;
    std::vector<RLK> validate(std::size_t shortest_length) const;
};

}  // namespace altx
