#include "core/Parameters.hpp"

#include <pthread.h>

#include <charconv>
#include <cmath>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/RLK.hpp"

namespace altx
{

static const double DEFAULT_QUANTILE = 0.05;

ExtractionMethod::ExtractionMethod(Statistic stat,
                                   std::optional<double> quantile, int order)
    : my_statistic(stat),
      my_quantile(quantile),
      my_order(order){

      };

ExtractionMethod ExtractionMethod::parse(std::string_view method)
{
    std::size_t found = method.find(":");
    Statistic stat;
    std::string_view statistic_str = method.substr(0, found);
    double quantile_value = 0;
    std::optional<double> quantile;
    int order = 0;
    if (found != std::string::npos)
    {
        std::string_view quantile_str =
            method.substr(found + 1, method.size() - found);
        auto [ptr, ec] = std::from_chars(
            quantile_str.data(), quantile_str.data() + quantile_str.size(),
            quantile_value);
        if (ec == std::errc() &&
            ptr == quantile_str.data() + quantile_str.size())
        {
            if (!(0 <= quantile_value && quantile_value <= 1))
            {
                throw ParameterError(std::format(
                    "The quantile value has to be in range [0, 1], but got {}.",
                    quantile_str));
            }
        }
        else
        {
            throw ParameterError(std::format(
                "The quantile value \"{}\" cannot be converted to double.",
                quantile_str));
        }
        if (statistic_str == "mean_all")
        {
            throw ParameterError(
                "Extraction method mean_all does not take a quantile value.");
        }
    }
    else
    {
        statistic_str = method;
        quantile_value = DEFAULT_QUANTILE;
    }

    if (statistic_str == "mean")
    {
        stat = Statistic::Mean;
        quantile = quantile_value;
    }
    else if (statistic_str == "mean_all")
    {
        stat = Statistic::MeanAll;
    }
    else if (statistic_str == "var")
    {
        stat = Statistic::Variance;
        quantile = quantile_value;
    }
    else if (statistic_str == "excess_kurtosis")
    {
        stat = Statistic::ExcessKurtosis;
        quantile = quantile_value;
    }
    else if (statistic_str.ends_with("_moment"))
    {
        quantile = quantile_value;
        std::size_t found_order = statistic_str.find("_");
        if (found_order <= 2)
        {
            throw ParameterError(std::format(
                "The format of the extraction method \"{}\" is incorrect",
                statistic_str));
        }
        std::string_view order_str = statistic_str.substr(0, found_order - 2);
        std::string_view ordinal_str = statistic_str.substr(found_order - 2, 2);
        std::cout << "*" << statistic_str << "*" << ordinal_str << "*"
                  << std::endl;
        auto [order_ptr, order_ec] = std::from_chars(
            order_str.data(), order_str.data() + order_str.size(), order);

        if (order_ec == std::errc() &&
            order_ptr == order_str.data() + order_str.size())
        {
            if (order <= 0)
            {
                throw ParameterError(std::format(
                    "The order of the moment cannot be negative, got {}",
                    order));
            }
            if ((order == 1 && ordinal_str != "st") ||
                (order == 2 && ordinal_str != "nd") ||
                (order == 3 && ordinal_str != "rd") ||
                (order > 20 && order % 10 == 1 && order % 100 != 11 &&
                 ordinal_str != "st") ||
                (order > 20 && order % 10 == 2 && order % 100 != 12 &&
                 ordinal_str != "nd") ||
                (order > 20 && order % 10 == 3 && order % 100 != 13 &&
                 ordinal_str != "rd") ||
                (order > 20 && order % 10 != 1 && order % 10 != 2 &&
                 order % 10 != 3 && ordinal_str != "th") ||
                (ordinal_str != "st" && ordinal_str != "nd" &&
                 ordinal_str != "rd" && ordinal_str != "th"))
            {
                throw ParameterError(std::format(
                    "The order has to be given as a valid cardinal, got {}",
                    statistic_str));
            }
        }
        else
        {
            throw ParameterError(
                std::format("The order value \"{}\" cannot be "
                            "converted to int.",
                            order_str));
        }
        stat = Statistic::Moment;
    }
    else
    {
        throw ParameterError(
            std::format("Unknown extraction method {}", statistic_str));
    }
    return ExtractionMethod{stat, quantile, order};
};

Statistic ExtractionMethod::statistic() const noexcept { return my_statistic; };

int ExtractionMethod::order() const noexcept { return my_order; };

std::optional<double> ExtractionMethod::quantile() const noexcept
{
    return my_quantile;
};

std::string ExtractionMethod::toString() const
{
    std::string statistic_str;
    switch (my_statistic)
    {
        case Statistic::Mean:
            statistic_str = "mean";
            break;
        case Statistic::MeanAll:
            statistic_str = "mean_all";
            break;
        case Statistic::Variance:
            statistic_str = "var";
            break;
        case Statistic::ExcessKurtosis:
            statistic_str = "excess_kurtosis";
            break;
        case Statistic::Moment:
            if (my_order == 1 ||
                (my_order > 20 && my_order % 100 != 11 && my_order % 10 == 1))
            {
                statistic_str = std::format("{}st", my_order);
            }
            else if (my_order == 2 || (my_order > 20 && my_order % 100 != 12 &&
                                       my_order % 10 == 2))
            {
                statistic_str = std::format("{}nd", my_order);
            }
            else if (my_order == 3 || (my_order > 20 && my_order % 100 != 13 &&
                                       my_order % 10 == 3))
            {
                statistic_str = std::format("{}rd", my_order);
            }
            else
            {
                statistic_str = std::format("{}th", my_order);
            }

            statistic_str += "_moment";
            break;
    }
    if (my_quantile.has_value())
    {
        return std::format("{}:{}", statistic_str, my_quantile.value());
    }
    else
    {
        return statistic_str;
    }
};

std::vector<RLK> Parameters::validate(std::size_t shortest_length) const
{
    std::vector<RLK> res =
        broadcastRLK(window_lengths, law_dimensions, window_steps);
    requireFitsLength(res, shortest_length);
    std::set<std::string> used_methods;
    for (std::size_t i = 0; i < extraction_methods.size(); i++)
    {
        std::string ex_met_txt = extraction_methods[i].toString();
        if (used_methods.find(ex_met_txt) != used_methods.end())
        {
            throw ParameterError(
                std::format("Extraction method {} is repeated.", ex_met_txt));
        }
        else
        {
            used_methods.insert(ex_met_txt);
        }
    }
    return res;
};

}  // namespace altx
