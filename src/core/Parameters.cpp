/// @file
/// @brief Out-of-line members of altx::ExtractionMethod and altx::Parameters,
///   declared in Parameters.hpp, and the helpers only they use.
///
/// The helpers sit in an anonymous namespace: they are details of parsing and
/// writing a method, not part of the interface, so the header does not show
/// them and no other translation unit can reach them.

#include "core/Parameters.hpp"

#include <algorithm>
#include <charconv>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/RLK.hpp"

namespace altx
{

/// The tail of every moment's name, after the order and its ordinal suffix.
constexpr std::string_view moment_suffix = "_moment";

namespace
{

/// The quantile the Python implementation assumes when none is given.
constexpr double DEFAULT_QUANTILE = 0.05;

/// @brief The English ordinal suffix of a positive number.
///
/// The one place the rule lives: parse() compares against it and toString()
/// writes it, so the two cannot disagree.
/// @param number The number, at least 1.
/// @return `st`, `nd` or `rd` for a last digit of 1, 2 or 3, except when the
///   last two digits are 11, 12 or 13; `th` otherwise. A view of a string
///   literal, so it never dangles.
std::string_view ordinalSuffix(int number) noexcept
{
    if (10 <= number && number <= 20)
    {
        return "th";
    }
    if (number == 1 || (number % 10 == 1 && number % 100 != 11))
    {
        return "st";
    }
    else if (number == 2 || (number % 10 == 2 && number % 100 != 12))
    {
        return "nd";
    }
    else if (number == 3 || (number % 10 == 3 && number % 100 != 13))
    {
        return "rd";
    }
    return "th";
}
}  // namespace
ExtractionMethod::ExtractionMethod(Statistic stat,
                                   std::optional<double> quantile, int order)
    : my_statistic(stat), my_quantile(quantile), my_order(order)
{
}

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
            // Written as a negation, not `q < 0 || q > 1`: every comparison
            // with NaN is false, so this form rejects NaN as well as the
            // infinities, which from_chars accepts as numbers.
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
    else if (statistic_str.ends_with(moment_suffix))
    {
        quantile = quantile_value;
        // The name is `<digits><suffix>_moment`, the suffix two letters, so
        // the order and its suffix are cut from the end, where the position is
        // known, rather than found by searching. ends_with() above guarantees
        // the subtraction cannot wrap; the check below needs at least one
        // digit before the suffix.
        std::size_t suffix_start = statistic_str.size() - moment_suffix.size();
        if (suffix_start <= 2)
        {
            throw ParameterError(std::format(
                "The format of the extraction method \"{}\" is incorrect",
                statistic_str));
        }
        std::string_view order_str = statistic_str.substr(0, suffix_start - 2);
        std::string_view ordinal_str =
            statistic_str.substr(suffix_start - 2, 2);
        auto [order_ptr, order_ec] = std::from_chars(
            order_str.data(), order_str.data() + order_str.size(), order);

        if (order_ec == std::errc() &&
            order_ptr == order_str.data() + order_str.size())
        {
            if (order <= 0)
            {
                throw ParameterError(std::format(
                    "The order of the moment has to be positive, got {}",
                    order));
            }
            if (ordinal_str != ordinalSuffix(order))
            {
                throw ParameterError(std::format(
                    "The order has to be given as a valid ordinal, got {}",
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
            std::format("Unknown extraction method \"{}\".", statistic_str));
    }
    return ExtractionMethod{stat, quantile, order};
}

Statistic ExtractionMethod::statistic() const noexcept { return my_statistic; }

int ExtractionMethod::order() const noexcept { return my_order; }

std::optional<double> ExtractionMethod::quantile() const noexcept
{
    return my_quantile;
}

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
            statistic_str = std::format("{}{}{}", my_order,
                                        ordinalSuffix(my_order), moment_suffix);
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
}

std::vector<RLK> Parameters::validate(std::size_t shortest_length) const
{
    std::vector<RLK> res =
        broadcastRLK(window_lengths, law_dimensions, window_steps);
    requireFitsLength(res, shortest_length);
    for (std::vector<ExtractionMethod>::const_iterator it =
             extraction_methods.begin();
         it != extraction_methods.end(); ++it)
    {
        // Search only the methods before this one, with operator==: a repeat
        // is a repeat of the parsed values, whatever the spelling. Quadratic,
        // but the list is a handful of command line options.
        if (std::find(extraction_methods.begin(), it, *it) != it)
        {
            throw ParameterError(std::format(
                "Extraction method {} is repeated.", it->toString()));
        }
    }
    return res;
}

}  // namespace altx
