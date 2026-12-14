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

ExtractionMethod ExtractionMethod::parse(std::string_view method)
{
    std::cout << "****" << method << "******************" << std::endl;
    std::size_t found = method.find(":");
    if (found != std::string::npos)
    {
        std::string_view statistic = method.substr(0, found);
        std::cout << "****" << statistic << "******************" << std::endl;
        std::string_view quantile_str =
            method.substr(found + 1, method.size() - found);
        double quantile;
        auto [ptr, ec] = std::from_chars(
            quantile_str.data(), quantile_str.data() + quantile_str.size(),
            quantile);
        if (ec == std::errc())
        {
            if (0 <= quantile && quantile <= 1)
            {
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
};

Statistic ExtractionMethod::statistic() const noexcept {

};

int ExtractionMethod::order() const noexcept {

};

std::optional<double> ExtractionMethod::quantile() const noexcept {

};

std::string ExtractionMethod::toString() const {

};

std::vector<RLK> Parameters::validate(std::size_t shortest_length) const {}

}  // namespace altx
