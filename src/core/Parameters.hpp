/// @file
/// @brief The program parameters: altx::Parameters, its `validate()`, and the
///   altx::ExtractionMethod values it holds.
///
/// `argparse` fills one Parameters object in `apps/altx_main.cpp`, and nothing
/// below `main` reads `argv` (DevelopmentPlan.md, "The parser fills
/// `Parameters`; nothing else reads argv"). The same object is what
/// `/parameters` in an ALTX file serialises and what a reader rebuilds from
/// it, so the semantic checks live here, in Parameters::validate(), and run on
/// both paths ("Validation happens once, in one place").
///
/// The extraction methods are parsed here rather than in `apps/` for the same
/// reason: `/parameters` records them in their command line spelling,
/// `--extract mean:0.05`, and a reader must turn that text back into values
/// ("Extraction methods on the command line"). tests/unit/test_parameters.cpp
/// pins the rules.

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/RLK.hpp"

namespace altx
{

/// @brief Where the compute backend runs, as `--device cpu|gpu` selects it.
///
/// Both backends live in one binary and are chosen at run time
/// (DevelopmentPlan.md, "The backend seam"); whether this build can serve
/// `Gpu` is decided outside `core/`, which knows nothing of HIP.
enum class Device
{
    Cpu,  ///< The CPU backend, serial or OpenMP; the default.
    Gpu   ///< The HIP backend.
};

/// @brief The statistic that reduces a class's block of squared projections
///   along the window axis, after a quantile along the law axis.
///
/// These are the five methods of the Python `ExtractMethods.extract`.
enum class Statistic
{
    Mean,            ///< `mean`: the mean of the quantiles.
    Variance,        ///< `var`: the sample variance of the quantiles.
    ExcessKurtosis,  ///< `excess_kurtosis`: the excess kurtosis of the
                     ///< quantiles.
    Moment,  ///< `<n>th_moment`: the `n`-th central moment of the quantiles.
    MeanAll  ///< `mean_all`: the mean of the whole block; no quantile.
};

/// @brief One feature extraction method: a statistic, the quantile it is
///   taken over, and for a moment its order.
///
/// Like altx::RLK, an ExtractionMethod that exists is valid: the only way to
/// make one is parse(), which enforces the rules. It holds the parsed values,
/// not the text it came from, so it is a small, trivially copyable value type,
/// and two spellings of one method -- `mean` and `mean:0.05` -- compare equal.
class ExtractionMethod
{
public:
    /// @brief Deleted: a method without a statistic would be an invalid one.
    ExtractionMethod() = delete;
    /// @brief Parses the command line spelling of a method.
    ///
    /// The spelling is `<name>` or `<name>:<quantile>`, where `<name>` is one
    /// of `mean`, `var`, `excess_kurtosis`, `<n><suffix>_moment` or
    /// `mean_all`, case-sensitive. A missing quantile defaults to `0.05`, as in
    /// Python, except for `mean_all`, which takes none.
    /// @param method The spelling, e.g. `mean:0.05` or `4th_moment`.
    /// @return The method it names.
    /// @throws altx::ParameterError if the name is unknown; if the quantile is
    ///   not a number with nothing around it, or lies outside `[0, 1]`, which
    ///   includes NaN and infinity; if `mean_all` is given a quantile; or if a
    ///   moment's order is not a positive `int` followed by an ordinal suffix.
    ///   The message names the offending text.
    [[nodiscard]] static ExtractionMethod parse(std::string_view method);
    /// @brief The statistic this method computes.
    /// @return The statistic.
    Statistic statistic() const noexcept;
    /// @brief The order `n` of a moment.
    /// @return `n >= 1` for Statistic::Moment, 0 for every other statistic.
    int order() const noexcept;
    /// @brief The quantile taken along the law axis before the statistic.
    /// @return A value in `[0, 1]`, or no value for Statistic::MeanAll.
    std::optional<double> quantile() const noexcept;
    /// @brief The canonical spelling, the exact inverse of parse().
    ///
    /// The quantile is always written out, in the shortest form that parses
    /// back to the same `double`, and a moment carries the English ordinal of
    /// its order (`1st`, `2nd`, `11th`, `21st`). This is the text recorded in
    /// `/parameters`.
    /// @return A spelling for which `parse(toString()) == *this`.
    std::string toString() const;
    /// @brief Two methods are equal when the statistic, the quantile and the
    ///   order all are.
    /// @param other The method to compare with.
    /// @return Whether all three values match.
    bool operator==(const ExtractionMethod &other) const noexcept = default;

private:
    /// @brief Holds values parse() has already validated.
    /// @param stat The statistic.
    /// @param quantile The quantile; empty only for Statistic::MeanAll.
    /// @param order The moment order; 0 unless `stat` is Statistic::Moment.
    ExtractionMethod(Statistic stat, std::optional<double> quantile, int order);
    Statistic my_statistic;             ///< The statistic computed.
    std::optional<double> my_quantile;  ///< The quantile, absent for MeanAll.
    int my_order;                       ///< The moment order, or 0.
    /// @brief The English ordinal suffix of a positive number.
    ///
    /// The one place the rule lives: parse() compares against it and
    /// toString() writes it, so the two cannot disagree.
    /// @param number The number, at least 1.
    /// @return `st`, `nd` or `rd` for a last digit of 1, 2 or 3, except when
    ///   the last two digits are 11, 12 or 13; `th` otherwise.
    static std::string_view get_ordinal_ending(int number) noexcept;
};

/// @brief Every parameter of a run, as a command line or a `/parameters`
///   group gives it.
///
/// An aggregate, so that tests and file readers build it with designated
/// initialisers; the defaults are those of the Python `Altx.__init__` --
/// `R = None`, `L = 5`, `K = 1`. The fields hold what was given, unbroadcast
/// and unchecked; validate() derives the triplets without writing them back.
class Parameters
{
public:
    /// The window lengths `R`; empty means `r = 2l-1` for each `l`.
    std::vector<int> window_lengths{};
    /// The law dimensions `L`; a single value broadcasts.
    std::vector<int> law_dimensions{5};
    /// The window steps `K`; a single value broadcasts.
    std::vector<int> window_steps{1};
    /// The feature extraction methods, in the order of the feature columns;
    /// may be empty, since `train` needs none.
    std::vector<ExtractionMethod> extraction_methods{};
    /// The backend to run on.
    Device device = Device::Cpu;
    /// Whether to write `/laws`; the `train` subcommand turns it on.
    bool save_laws = false;
    /// Whether to write `/data`, the input data.
    bool save_input = false;
    /// Whether to write `/multiplied`, a debugging aid for small inputs only.
    bool save_multiplied = false;
    /// @brief Two parameter sets are equal when every field is.
    /// @param other The parameter set to compare with.
    /// @return Whether all fields match.
    bool operator==(const Parameters &other) const noexcept = default;
    /// @brief Checks the semantic rules and derives the `(r, l, k)` triplets.
    ///
    /// Broadcasts the lists with altx::broadcastRLK, checks every window
    /// against the shortest instance with altx::requireFitsLength, and rejects
    /// a repeated extraction method. Runs on a command line and on a file
    /// alike, and changes nothing.
    /// @param shortest_length The length of the shortest instance.
    /// @return One triplet per position of the broadcast lists, in order.
    /// @throws altx::ParameterError if any rule is broken.
    [[nodiscard]] std::vector<RLK> validate(std::size_t shortest_length) const;
};

}  // namespace altx
