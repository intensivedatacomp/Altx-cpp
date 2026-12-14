#include "core/Parameters.hpp"

#include <charconv>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/RLK.hpp"

namespace altx
{

ExtractionMethod::ExtractionMethod(Statistic stat, double quantile, int order)
    : my_statistic(stat),
      my_quantile(quantile),
      my_order(order){

      };

ExtractionMethod ExtractionMethod::parse(std::string_view method)
{
    std::cout << "****" << method << "******************" << std::endl;
    std::size_t found = method.find(":");
    Statistic stat;
    std::string_view statistic_str = method.substr(0, found);
    double quantile = 0;
    int order = 0;
    if (found != std::string::npos)
    {
        std::string_view statistic_str = method.substr(0, found);
        std::cout << "****" << statistic_str << "******************"
                  << std::endl;
        std::string_view quantile_str =
            method.substr(found + 1, method.size() - found);
        auto [ptr, ec] = std::from_chars(
            quantile_str.data(), quantile_str.data() + quantile_str.size(),
            quantile);
        if (ec == std::errc() &&
            ptr == quantile_str.data() + quantile_str.size())
        {
            if (0 <= quantile && quantile <= 1)
            {
                std::cout << "*" << quantile << "*" << std::endl;
                if (statistic_str == "mean")
                {
                    stat = Statistic::Mean;
                }
                else if (statistic_str == "var")
                {
                    stat = Statistic::Variance;
                }
                else if (statistic_str == "excess_kurtosis")
                {
                    stat = Statistic::ExcessKurtosis;
                }
                else if (statistic_str.ends_with("_moment"))
                {
                    stat = Statistic::Moment;
                }
                else
                {
                    throw ParameterError(std::format(
                        "Unknown extraction method {}", statistic_str));
                }
            }
            else
            {
                throw ParameterError(std::format(
                    "The quantile value has to be in range [0, 1], but got {}.",
                    quantile_str));
            }
            std::cout << "****" << quantile << "******************"
                      << std::endl;
        }
        else
        {
            throw ParameterError(std::format(
                "The quantile value \"{}\" cannot be converted to double.",
                quantile_str));
        }
    }
    else
    {
        statistic_str = method;
    }
    return ExtractionMethod{stat, quantile, order};
};

Statistic ExtractionMethod::statistic() const noexcept { return my_statistic; };

int ExtractionMethod::order() const noexcept { return my_order; };

std::optional<double> ExtractionMethod::quantile() const noexcept
{
    return my_quantile;
};

std::string ExtractionMethod::toString() const {

};

std::vector<RLK> Parameters::validate(std::size_t shortest_length) const {}

}  // namespace altx
