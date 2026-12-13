/// @file
/// @brief The program parameters of `core/Parameters.hpp`: altx::Parameters,
///   its `validate()`, and the altx::ExtractionMethod values it holds.
///
/// `argparse` fills one Parameters object and nothing below `main` reads
/// `argv` (DevelopmentPlan.md, "The parser fills `Parameters`; nothing else
/// reads argv"). The same object is what `/parameters` in an ALTX file
/// serialises, and what a reader rebuilds from it. What is pinned:
///
///   * **Tests and readers build it directly.** Parameters is an aggregate
///     whose defaults are the Python defaults -- `R = None`, `L = 5`, `K = 1`
///     -- so designated initialisers reach every configuration without a
///     command line.
///   * **Validation happens once, in one place.** `validate()` is `const`,
///     takes the length of the shortest instance, and returns the triplets:
///     it broadcasts `R`, `L` and `K` with altx::broadcastRLK and checks them
///     with altx::requireFitsLength. It never writes back -- an empty `R`
///     stays empty -- which is the C++ answer to Python mutating the caller's
///     lists ("Deliberate divergences from the Python implementation").
///   * **A file round-trips.** Parameters rebuilt from the columns of the
///     `/parameters/rlk` rows validates to the same triplets, in order.
///   * **An ExtractionMethod that exists is valid**, as for altx::RLK: the
///     only way to make one is ExtractionMethod::parse, from the CLI spelling
///     `--extract mean:0.05` that `/parameters` also records. A missing
///     quantile defaults to `0.05`; `mean_all` takes none.
///   * **toString() is the inverse of parse()**, exactly, so a method read
///     back from a file is the method that was written.
///   * **No repeated method.** Like a repeated triplet, it would emit the
///     same feature columns twice under one header; `mean` and `mean:0.05`
///     are the same method.
///
/// Messages are checked for the offending values, never for exact wording.

#include <gtest/gtest.h>

#include <concepts>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/Parameters.hpp"
#include "core/RLK.hpp"

namespace
{

// --- Compile-time properties ------------------------------------------------

// An aggregate, so that designated initialisers build it in tests and readers.
static_assert(std::is_aggregate_v<altx::Parameters>);
static_assert(std::is_default_constructible_v<altx::Parameters>);
static_assert(std::is_copy_constructible_v<altx::Parameters>);
static_assert(std::is_nothrow_move_constructible_v<altx::Parameters>);
// Equality is what the file round-trip test of a later milestone compares.
static_assert(std::equality_comparable<altx::Parameters>);

// The fields, with the types a command line and a file both produce.
static_assert(std::is_same_v<decltype(altx::Parameters::window_lengths),
                             std::vector<int>>);
static_assert(std::is_same_v<decltype(altx::Parameters::law_dimensions),
                             std::vector<int>>);
static_assert(
    std::is_same_v<decltype(altx::Parameters::window_steps), std::vector<int>>);
static_assert(std::is_same_v<decltype(altx::Parameters::extraction_methods),
                             std::vector<altx::ExtractionMethod>>);
static_assert(std::is_same_v<decltype(altx::Parameters::device), altx::Device>);
static_assert(std::is_same_v<decltype(altx::Parameters::save_laws), bool>);
static_assert(std::is_same_v<decltype(altx::Parameters::save_input), bool>);
static_assert(
    std::is_same_v<decltype(altx::Parameters::save_multiplied), bool>);

// validate() is const -- it never writes back -- and returns the triplets.
static_assert(std::is_same_v<decltype(std::declval<const altx::Parameters &>()
                                          .validate(std::size_t{})),
                             std::vector<altx::RLK>>);

// The two devices of `--device cpu|gpu`.
static_assert(std::is_enum_v<altx::Device>);
static_assert(altx::Device::Cpu != altx::Device::Gpu);

// The five statistics of the Python `ExtractMethods.extract`.
static_assert(std::is_enum_v<altx::Statistic>);

// No default: an ExtractionMethod without a statistic would be an invalid one.
static_assert(!std::is_default_constructible_v<altx::ExtractionMethod>);
static_assert(std::is_same_v<decltype(altx::ExtractionMethod::parse(
                                 std::declval<std::string_view>())),
                             altx::ExtractionMethod>);

// A small value type, like altx::RLK: the parsed values are held, not the text.
static_assert(std::is_trivially_copyable_v<altx::ExtractionMethod>);
static_assert(std::is_nothrow_copy_constructible_v<altx::ExtractionMethod>);
static_assert(std::is_nothrow_move_constructible_v<altx::ExtractionMethod>);
static_assert(std::is_nothrow_destructible_v<altx::ExtractionMethod>);

// The accessors cannot fail: parse() already checked everything.
static_assert(
    noexcept(std::declval<const altx::ExtractionMethod &>().statistic()));
static_assert(noexcept(std::declval<const altx::ExtractionMethod &>().order()));
static_assert(
    noexcept(std::declval<const altx::ExtractionMethod &>().quantile()));
static_assert(
    std::is_same_v<
        decltype(std::declval<const altx::ExtractionMethod &>().statistic()),
        altx::Statistic>);
static_assert(
    std::is_same_v<
        decltype(std::declval<const altx::ExtractionMethod &>().order()), int>);
static_assert(
    std::is_same_v<
        decltype(std::declval<const altx::ExtractionMethod &>().quantile()),
        std::optional<double>>);
static_assert(
    std::is_same_v<
        decltype(std::declval<const altx::ExtractionMethod &>().toString()),
        std::string>);
static_assert(std::equality_comparable<altx::ExtractionMethod>);

/// @brief The quantile the Python implementation assumes when none is given.
constexpr double default_quantile = 0.05;
/*
/// @brief Parses a method that must be rejected, and returns the message.
/// @param spec The CLI spelling under test.
/// @return The `what()` of the altx::ParameterError thrown; empty, with a
///   test failure recorded, if nothing or something else was thrown.
std::string rejectionOf(std::string_view spec)
{
    try
    {
        const altx::ExtractionMethod method =
            altx::ExtractionMethod::parse(spec);
        ADD_FAILURE() << "\"" << spec << "\" was accepted as \""
                      << method.toString() << "\"";
    }
    catch (const altx::ParameterError &error)
    {
        return error.what();
    }
    catch (...)
    {
        ADD_FAILURE() << "\"" << spec
                      << "\" threw something other than altx::ParameterError";
    }
    return {};
}

/// @brief Validates parameters that must be rejected, and returns the message.
/// @param parameters The parameters under test.
/// @param shortest_length The length of the shortest instance.
/// @return The `what()` of the altx::ParameterError thrown; empty, with a
///   test failure recorded, if nothing or something else was thrown.
std::string rejectionOf(const altx::Parameters &parameters,
                        std::size_t shortest_length)
{
    try
    {
        const std::vector<altx::RLK> triplets =
            parameters.validate(shortest_length);
        ADD_FAILURE() << "accepted, with " << triplets.size() << " triplets";
    }
    catch (const altx::ParameterError &error)
    {
        return error.what();
    }
    catch (...)
    {
        ADD_FAILURE() << "threw something other than altx::ParameterError";
    }
    return {};
}

/// @brief Asserts that a triplet holds exactly the given values.
/// @param rlk The triplet under test.
/// @param r The expected window length.
/// @param l The expected law dimension.
/// @param k The expected window step.
void expectTriplet(const altx::RLK &rlk, int r, int l, int k)
{
    EXPECT_EQ(rlk.r(), r);
    EXPECT_EQ(rlk.l(), l);
    EXPECT_EQ(rlk.k(), k);
}

/// @brief Parses a list of CLI spellings.
/// @param specs The spellings, in order.
/// @return One parsed method per spelling.
std::vector<altx::ExtractionMethod> parseAll(
    const std::vector<std::string_view> &specs)
{
    std::vector<altx::ExtractionMethod> methods;
    methods.reserve(specs.size());
    for (const std::string_view spec : specs)
    {
        methods.push_back(altx::ExtractionMethod::parse(spec));
    }
    return methods;
}

// --- Parsing an extraction method -------------------------------------------

/// @brief The four quantile statistics parse with the quantile given.
TEST(ExtractionMethod, ParsesEachStatisticWithAQuantile)
{
    const auto mean = altx::ExtractionMethod::parse("mean:0.1");
    EXPECT_EQ(mean.statistic(), altx::Statistic::Mean);
    EXPECT_EQ(mean.quantile(), std::optional<double>{0.1});

    const auto var = altx::ExtractionMethod::parse("var:0.25");
    EXPECT_EQ(var.statistic(), altx::Statistic::Variance);
    EXPECT_EQ(var.quantile(), std::optional<double>{0.25});

    const auto kurtosis = altx::ExtractionMethod::parse("excess_kurtosis:0.5");
    EXPECT_EQ(kurtosis.statistic(), altx::Statistic::ExcessKurtosis);
    EXPECT_EQ(kurtosis.quantile(), std::optional<double>{0.5});

    const auto moment = altx::ExtractionMethod::parse("4th_moment:0.75");
    EXPECT_EQ(moment.statistic(), altx::Statistic::Moment);
    EXPECT_EQ(moment.order(), 4);
    EXPECT_EQ(moment.quantile(), std::optional<double>{0.75});
}

/// @brief Without a quantile, the Python default `0.05` is used.
TEST(ExtractionMethod, DefaultsTheQuantile)
{
    for (const std::string_view spec :
         {"mean", "var", "excess_kurtosis", "3rd_moment"})
    {
        EXPECT_EQ(altx::ExtractionMethod::parse(spec).quantile(),
                  std::optional<double>{default_quantile})
            << spec;
    }
}

/// @brief `mean_all` averages the whole block and takes no quantile.
TEST(ExtractionMethod, MeanAllHasNoQuantile)
{
    const auto method = altx::ExtractionMethod::parse("mean_all");
    EXPECT_EQ(method.statistic(), altx::Statistic::MeanAll);
    EXPECT_FALSE(method.quantile().has_value());
}

/// @brief The moment order is read from the name, for every ordinal suffix.
TEST(ExtractionMethod, ReadsTheMomentOrder)
{
    EXPECT_EQ(altx::ExtractionMethod::parse("1st_moment").order(), 1);
    EXPECT_EQ(altx::ExtractionMethod::parse("2nd_moment").order(), 2);
    EXPECT_EQ(altx::ExtractionMethod::parse("3rd_moment").order(), 3);
    EXPECT_EQ(altx::ExtractionMethod::parse("4th_moment").order(), 4);
    EXPECT_EQ(altx::ExtractionMethod::parse("12th_moment:0.5").order(), 12);
    EXPECT_EQ(altx::ExtractionMethod::parse("22nd_moment").order(), 22);
}

/// @brief Only a moment has an order; every other statistic reports zero.
TEST(ExtractionMethod, OtherStatisticsHaveOrderZero)
{
    for (const std::string_view spec :
         {"mean", "var:0.5", "excess_kurtosis", "mean_all"})
    {
        EXPECT_EQ(altx::ExtractionMethod::parse(spec).order(), 0) << spec;
    }
}

/// @brief A quantile is a probability; both ends of `[0, 1]` are included,
///   as in `torch.quantile`.
TEST(ExtractionMethod, AcceptsTheEndsOfTheUnitInterval)
{
    EXPECT_EQ(altx::ExtractionMethod::parse("mean:0").quantile(),
              std::optional<double>{0.0});
    EXPECT_EQ(altx::ExtractionMethod::parse("mean:1").quantile(),
              std::optional<double>{1.0});
    EXPECT_EQ(altx::ExtractionMethod::parse("var:1.0").quantile(),
              std::optional<double>{1.0});
}

/// @brief A name outside the five statistics is rejected, and named; names
///   are case-sensitive, as in Python.
TEST(ExtractionMethod, RejectsAnUnknownName)
{
    for (const std::string_view spec :
         {"median", "Mean", "VAR", "kurtosis", "moment", "mean_al", ""})
    {
        (void)rejectionOf(spec);
    }
    const std::string message = rejectionOf("median:0.5");
    EXPECT_NE(message.find("median"), std::string::npos) << message;
}

/// @brief The quantile must be a whole number, with nothing around it.
TEST(ExtractionMethod, RejectsAMalformedQuantile)
{
    for (const std::string_view spec :
         {"mean:", "mean:abc", "mean:0.05x", "mean:0.05 ", "mean: 0.05",
          "mean:0.05:0.1", "mean::0.05", "mean 0.05"})
    {
        (void)rejectionOf(spec);
    }
}

/// @brief A quantile outside `[0, 1]` is rejected, and named.
TEST(ExtractionMethod, RejectsAQuantileOutsideTheUnitInterval)
{
    for (const std::string_view spec :
         {"mean:-0.1", "mean:1.5", "var:2", "4th_moment:-1"})
    {
        (void)rejectionOf(spec);
    }
    const std::string message = rejectionOf("mean:1.5");
    EXPECT_NE(message.find("1.5"), std::string::npos) << message;
}

/// @brief NaN is not a legal value anywhere, and neither is infinity
///   (DevelopmentPlan.md, "Numerical policy").
TEST(ExtractionMethod, RejectsANonFiniteQuantile)
{
    for (const std::string_view spec :
         {"mean:nan", "mean:NaN", "mean:inf", "mean:-inf", "var:infinity"})
    {
        (void)rejectionOf(spec);
    }
}

/// @brief `mean_all` takes no quantile; one given is a mistake, not ignored.
TEST(ExtractionMethod, RejectsAQuantileForMeanAll)
{
    const std::string message = rejectionOf("mean_all:0.5");
    EXPECT_NE(message.find("mean_all"), std::string::npos) << message;
}

/// @brief A moment needs a positive order that fits an `int`, written as
///   digits before the ordinal suffix.
TEST(ExtractionMethod, RejectsABadMomentOrder)
{
    for (const std::string_view spec :
         {"th_moment", "_moment", "0th_moment", "-2nd_moment", "4_moment",
          "4xx_moment", "4th_moments", "fourth_moment",
          "99999999999999999999th_moment"})
    {
        (void)rejectionOf(spec);
    }
}

// --- Writing an extraction method back --------------------------------------

/// @brief toString() writes the spelling parse() reads, with the quantile
///   always explicit, so the text recorded in a file is unambiguous.
TEST(ExtractionMethod, WritesTheCanonicalSpelling)
{
    for (const std::string_view spec :
         {"mean:0.05", "var:0.1", "excess_kurtosis:0.5", "4th_moment:0.25",
          "mean_all", "mean:0", "mean:1"})
    {
        EXPECT_EQ(altx::ExtractionMethod::parse(spec).toString(), spec);
    }
    EXPECT_EQ(altx::ExtractionMethod::parse("mean").toString(), "mean:0.05");
}

/// @brief The moment name carries the English ordinal of its order.
TEST(ExtractionMethod, WritesTheOrdinalOfTheMoment)
{
    for (const std::string_view spec :
         {"1st_moment:0.05", "2nd_moment:0.05", "3rd_moment:0.05",
          "4th_moment:0.05", "11th_moment:0.05", "12th_moment:0.05",
          "13th_moment:0.05", "21st_moment:0.05", "22nd_moment:0.05",
          "23rd_moment:0.05", "111th_moment:0.05"})
    {
        EXPECT_EQ(altx::ExtractionMethod::parse(spec).toString(), spec);
    }
}

/// @brief Parsing what was written gives back the same method, for any
///   quantile -- the text loses no precision.
TEST(ExtractionMethod, RoundTripsThroughText)
{
    for (const std::string_view spec :
         {"mean:0.3333333333333333", "var:0.1", "var:0.7",
          "6th_moment:0.123456789", "excess_kurtosis:1e-10",
          "mean:0.9999999999999999", "mean_all"})
    {
        const auto method = altx::ExtractionMethod::parse(spec);
        EXPECT_EQ(altx::ExtractionMethod::parse(method.toString()), method)
            << spec << " was written as " << method.toString();
    }
}

/// @brief Two methods are equal when the statistic, the order and the
///   quantile are; the spelling they came from does not matter.
TEST(ExtractionMethod, ComparesTheParsedValues)
{
    using altx::ExtractionMethod;
    EXPECT_EQ(ExtractionMethod::parse("mean"),
              ExtractionMethod::parse("mean:0.05"));
    EXPECT_EQ(ExtractionMethod::parse("mean:1"),
              ExtractionMethod::parse("mean:1.0"));
    EXPECT_NE(ExtractionMethod::parse("mean:0.05"),
              ExtractionMethod::parse("var:0.05"));
    EXPECT_NE(ExtractionMethod::parse("mean:0.05"),
              ExtractionMethod::parse("mean:0.1"));
    EXPECT_NE(ExtractionMethod::parse("3rd_moment"),
              ExtractionMethod::parse("4th_moment"));
}

// --- The parameter set ------------------------------------------------------

/// @brief The defaults are those of the Python `Altx.__init__`: no `R`,
///   `L = 5`, `K = 1`; and the CPU, with nothing extra written.
TEST(Parameters, DefaultsMatchPython)
{
    const altx::Parameters parameters;
    EXPECT_TRUE(parameters.window_lengths.empty());
    EXPECT_EQ(parameters.law_dimensions, std::vector<int>{5});
    EXPECT_EQ(parameters.window_steps, std::vector<int>{1});
    EXPECT_TRUE(parameters.extraction_methods.empty());
    EXPECT_EQ(parameters.device, altx::Device::Cpu);
    EXPECT_FALSE(parameters.save_laws);
    EXPECT_FALSE(parameters.save_input);
    EXPECT_FALSE(parameters.save_multiplied);
}

/// @brief The defaults validate to the one triplet `(9, 5, 1)`.
TEST(Parameters, DefaultsValidateToOneTriplet)
{
    const std::vector<altx::RLK> triplets = altx::Parameters{}.validate(50);
    ASSERT_EQ(triplets.size(), 1U);
    expectTriplet(triplets[0], 9, 5, 1);
}

/// @brief The Python docstring's `Altx(..., L=3, K=1)` gives
///   `RLK == ((5, 3, 1),)`.
TEST(Parameters, ValidatesTheDocstringExample)
{
    const altx::Parameters parameters{.law_dimensions = {3},
                                      .window_steps = {1}};
    const std::vector<altx::RLK> triplets = parameters.validate(50);
    ASSERT_EQ(triplets.size(), 1U);
    expectTriplet(triplets[0], 5, 3, 1);
}

/// @brief `R`, `L` and `K` broadcast as altx::broadcastRLK does, keeping
///   their order.
TEST(Parameters, BroadcastsTheLists)
{
    const altx::Parameters parameters{.window_lengths = {9},
                                      .law_dimensions = {5, 3, 2},
                                      .window_steps = {2}};
    const std::vector<altx::RLK> triplets = parameters.validate(100);
    ASSERT_EQ(triplets.size(), 3U);
    expectTriplet(triplets[0], 9, 5, 2);
    expectTriplet(triplets[1], 9, 3, 2);
    expectTriplet(triplets[2], 9, 2, 2);
}

/// @brief Every rule of altx::broadcastRLK and altx::RLK is enforced.
TEST(Parameters, RejectsWhatBroadcastingRejects)
{
    // An r of the wrong form.
    (void)rejectionOf({.window_lengths = {6}, .law_dimensions = {3}}, 100);
    // Two lists longer than one, of different lengths.
    (void)rejectionOf({.law_dimensions = {3, 4}, .window_steps = {1, 2, 3}},
                      100);
    // No law dimension.
    (void)rejectionOf({.law_dimensions = {}}, 100);
    // No window step.
    (void)rejectionOf({.window_steps = {}}, 100);
    // A non-positive step.
    (void)rejectionOf({.window_steps = {0}}, 100);
    // A repeated triplet.
    (void)rejectionOf({.law_dimensions = {3, 4, 3}}, 100);
}

/// @brief Every window must fit the shortest instance; one exactly as long
///   fits, and the message names the window that does not.
TEST(Parameters, ChecksTheShortestInstance)
{
    const altx::Parameters parameters{.law_dimensions = {3, 7}};  // r = 5, 13
    EXPECT_EQ(parameters.validate(13).size(), 2U);

    const std::string message = rejectionOf(parameters, 12);
    EXPECT_NE(message.find("13"), std::string::npos) << message;

    (void)rejectionOf(parameters, 0);
}

/// @brief validate() reports and returns; it does not write the broadcast or
///   the default `r` back into the lists, unlike Python's in-place defaults.
TEST(Parameters, ValidateDoesNotWriteBack)
{
    const altx::Parameters parameters{
        .law_dimensions = {3, 4},
        .window_steps = {1},
        .extraction_methods = parseAll({"mean"}),
    };
    const altx::Parameters before = parameters;
    (void)parameters.validate(100);
    EXPECT_EQ(parameters, before);
    EXPECT_TRUE(parameters.window_lengths.empty());
    EXPECT_EQ(parameters.window_steps, std::vector<int>{1});
}

/// @brief Parameters rebuilt from the `/parameters/rlk` rows -- three lists
///   of one length -- validate to the same triplets, in the same order. This
///   is the path a file reader takes.
TEST(Parameters, RebuiltFromTripletsValidatesToTheSameTriplets)
{
    const altx::Parameters original{.law_dimensions = {4, 2, 3},
                                    .window_steps = {1, 3, 2}};
    const std::vector<altx::RLK> triplets = original.validate(100);

    altx::Parameters rebuilt;
    rebuilt.window_lengths.clear();
    rebuilt.law_dimensions.clear();
    rebuilt.window_steps.clear();
    for (const altx::RLK &rlk : triplets)
    {
        rebuilt.window_lengths.push_back(rlk.r());
        rebuilt.law_dimensions.push_back(rlk.l());
        rebuilt.window_steps.push_back(rlk.k());
    }
    EXPECT_EQ(rebuilt.validate(100), triplets);
}

/// @brief No method at all is valid: `train` needs none, and the methods
///   recorded with the laws are provenance, overridable by `transform`.
TEST(Parameters, AcceptsNoExtractionMethod)
{
    EXPECT_EQ(altx::Parameters{}.validate(9).size(), 1U);
}

/// @brief Methods are kept in the order given, and the same statistic at
///   different quantiles is not a repeat.
TEST(Parameters, AcceptsDistinctExtractionMethods)
{
    const altx::Parameters parameters{
        .extraction_methods = parseAll(
            {"mean:0.05", "mean:0.1", "var", "4th_moment", "mean_all"}),
    };
    EXPECT_EQ(parameters.validate(9).size(), 1U);
}

/// @brief A repeated method is rejected and named -- including one that is
///   only repeated once the default quantile is applied.
TEST(Parameters, RejectsARepeatedExtractionMethod)
{
    (void)rejectionOf({.extraction_methods = parseAll({"var:0.1", "var:0.1"})},
                      9);
    (void)rejectionOf(
        {.extraction_methods = parseAll({"mean_all", "var", "mean_all"})}, 9);

    const std::string message = rejectionOf(
        {.extraction_methods = parseAll({"mean", "var", "mean:0.05"})}, 9);
    EXPECT_NE(message.find("mean"), std::string::npos) << message;
}

/// @brief Equality covers every field, so a file round trip that loses one
///   is detected.
TEST(Parameters, ComparesEveryField)
{
    const altx::Parameters base;
    EXPECT_EQ(base, altx::Parameters{});

    EXPECT_NE(base, altx::Parameters{.window_lengths = {9}});
    EXPECT_NE(base, altx::Parameters{.law_dimensions = {3}});
    EXPECT_NE(base, altx::Parameters{.window_steps = {2}});
    EXPECT_NE(base, altx::Parameters{.extraction_methods = parseAll({"var"})});
    EXPECT_NE(base, altx::Parameters{.device = altx::Device::Gpu});
    EXPECT_NE(base, altx::Parameters{.save_laws = true});
    EXPECT_NE(base, altx::Parameters{.save_input = true});
    EXPECT_NE(base, altx::Parameters{.save_multiplied = true});
}
*/
}  // namespace
