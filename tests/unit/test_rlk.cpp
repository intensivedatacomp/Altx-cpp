/// @file
/// @brief The `(r, l, k)` triplet of `core/RLK.hpp` and its validation rules.
///
/// A triplet fixes one run of the algorithm: a window of length `r` slides
/// with step `k` over every channel, and is sub-sampled with stride
/// `step = (r-1)/(2l-2)` into a symmetric `l x l` matrix (DevelopmentPlan.md,
/// "Goal of the code"). The Python `__init__` mixes type coercion,
/// broadcasting and the mathematical rules; here the rules belong to the
/// triplet, and broadcasting to one free function ("Validation happens once,
/// in one place"). What is pinned:
///
///   * **An `RLK` that exists is valid.** The constructor is the only way to
///     make one and it throws altx::ParameterError, so kernels can trust
///     `step() >= 1` without checking. Every value is positive, `l >= 2`,
///     `(r-1) % (2l-2) == 0`, and `r >= 2l-1`, which is `step >= 1` -- Python
///     accepts `r = 1` and fails later on a zero slice step.
///   * **No overflow.** `2l-2` and the default `r = 2l-1` do not fit an `int`
///     for every `int` `l`; such a triplet is rejected, not wrapped.
///   * **Broadcasting.** `R`, `L` and `K` broadcast to a common length, and a
///     list of length 1 stands for a scalar -- a command line cannot tell
///     `-L 3` from a one-element list. An empty `R` means `r = 2l-1`, the
///     Python default. This accepts every input Python accepts, with the same
///     result, and some that Python rejects (an `R` list against a scalar `L`).
///   * **Order is kept.** The order of the result is the order of the
///     `/parameters/rlk` rows and of the feature columns, so it is never
///     sorted; and a repeated triplet, which would duplicate feature columns
///     under the same header, is rejected.
///   * **The length check** -- Python's `R > min(train_length)` -- is a
///     separate function, because it needs the data and `Parameters` runs it.
///
/// Messages are checked for the offending values, never for exact wording.

#include <gtest/gtest.h>

#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/RLK.hpp"

namespace
{

// --- Compile-time properties ------------------------------------------------

// No default: an RLK without values would be an invalid one.
static_assert(!std::is_default_constructible_v<altx::RLK>);
static_assert(std::is_constructible_v<altx::RLK, int, int, int>);

// A small value type: copied freely, into kernels and across threads.
static_assert(std::is_trivially_copyable_v<altx::RLK>);
static_assert(std::is_nothrow_copy_constructible_v<altx::RLK>);
static_assert(std::is_nothrow_copy_assignable_v<altx::RLK>);
static_assert(std::is_nothrow_move_constructible_v<altx::RLK>);
static_assert(std::is_nothrow_destructible_v<altx::RLK>);

// The accessors cannot fail: the constructor already checked everything.
static_assert(noexcept(std::declval<const altx::RLK &>().r()));
static_assert(noexcept(std::declval<const altx::RLK &>().l()));
static_assert(noexcept(std::declval<const altx::RLK &>().k()));
static_assert(noexcept(std::declval<const altx::RLK &>().step()));
static_assert(
    std::is_same_v<decltype(std::declval<const altx::RLK &>().r()), int>);
static_assert(
    std::is_same_v<decltype(std::declval<const altx::RLK &>().l()), int>);
static_assert(
    std::is_same_v<decltype(std::declval<const altx::RLK &>().k()), int>);
static_assert(
    std::is_same_v<decltype(std::declval<const altx::RLK &>().step()), int>);

// Equality is what the duplicate check and the file reader compare with.
static_assert(std::equality_comparable<altx::RLK>);
static_assert(noexcept(std::declval<const altx::RLK &>() ==
                       std::declval<const altx::RLK &>()));

static_assert(std::is_same_v<decltype(altx::broadcastRLK(
                                 std::declval<std::span<const int>>(),
                                 std::declval<std::span<const int>>(),
                                 std::declval<std::span<const int>>())),
                             std::vector<altx::RLK>>);

/// @brief The largest `int`, the edge every overflow test sits on.
constexpr int int_max = std::numeric_limits<int>::max();

/// @brief Broadcasts three lists, accepting braced lists in the tests.
/// @param r_values The `R` list; empty means `r = 2l-1`.
/// @param l_values The `L` list.
/// @param k_values The `K` list.
/// @return What altx::broadcastRLK returns.
std::vector<altx::RLK> broadcast(const std::vector<int> &r_values,
                                 const std::vector<int> &l_values,
                                 const std::vector<int> &k_values)
{
    return altx::broadcastRLK(r_values, l_values, k_values);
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

/// @brief Constructs a triplet that must be rejected, and returns the message.
/// @param r The window length.
/// @param l The law dimension.
/// @param k The window step.
/// @return The `what()` of the altx::ParameterError thrown; empty, with a
///   test failure recorded, if nothing or something else was thrown.
std::string rejectionOf(int r, int l, int k)
{
    try
    {
        const altx::RLK rlk(r, l, k);
        ADD_FAILURE() << "RLK(" << r << ", " << l << ", " << k
                      << ") was accepted with step " << rlk.step();
    }
    catch (const altx::ParameterError &error)
    {
        return error.what();
    }
    catch (...)
    {
        ADD_FAILURE() << "RLK(" << r << ", " << l << ", " << k
                      << ") threw something other than altx::ParameterError";
    }
    return {};
}

// --- The triplet ------------------------------------------------------------

/// @brief The values given are the values held, and `step` is derived.
TEST(RLK, HoldsItsValuesAndDerivesTheStep)
{
    const altx::RLK rlk(9, 3, 2);
    expectTriplet(rlk, 9, 3, 2);
    EXPECT_EQ(rlk.step(), 2);
}

/// @brief `r = 2l-1` is the smallest window, and its step is one.
TEST(RLK, SmallestWindowHasStepOne)
{
    EXPECT_EQ(altx::RLK(5, 3, 1).step(), 1);
    EXPECT_EQ(altx::RLK(3, 2, 1).step(), 1);
    EXPECT_EQ(altx::RLK(9, 5, 7).step(), 1);
}

/// @brief The Python docstring's `RLK == ((5, 3, 1),)` is a valid triplet.
TEST(RLK, AcceptsTheDocstringExample)
{
    expectTriplet(altx::RLK(5, 3, 1), 5, 3, 1);
}

/// @brief Every `r` of the form `step*(2l-2)+1` is accepted.
TEST(RLK, AcceptsEveryROfTheRequiredForm)
{
    for (int l = 2; l <= 8; ++l)
    {
        for (int step = 1; step <= 6; ++step)
        {
            const int r = step * (2 * l - 2) + 1;
            const altx::RLK rlk(r, l, 1);
            EXPECT_EQ(rlk.step(), step) << "r = " << r << ", l = " << l;
        }
    }
}

/// @brief An `r` between two valid ones is rejected, and the message names it.
TEST(RLK, RejectsROfTheWrongForm)
{
    // For l = 3 the valid r are 5, 9, 13, ...
    for (const int r : {6, 7, 8, 10, 12})
    {
        const std::string message = rejectionOf(r, 3, 1);
        EXPECT_NE(message.find(std::to_string(r)), std::string::npos)
            << message;
    }
}

/// @brief `r < 2l-1` is rejected, including `r = 1`, which passes the
/// divisibility test and which Python accepts.
TEST(RLK, RejectsAWindowShorterThanTheEmbedding)
{
    rejectionOf(1, 3, 1);
    rejectionOf(1, 2, 1);
    rejectionOf(3, 3, 1);
}

/// @brief `r`, `l` and `k` must each be positive; Python lets zero through.
TEST(RLK, RejectsNonPositiveValues)
{
    for (const int bad : {0, -1, -5, std::numeric_limits<int>::min()})
    {
        rejectionOf(bad, 3, 1);
        rejectionOf(5, bad, 1);
        rejectionOf(5, 3, bad);
    }
}

/// @brief `l = 1` would divide by `2l-2 = 0`; a law needs `l >= 2`.
TEST(RLK, RejectsLawDimensionOne)
{
    rejectionOf(1, 1, 1);
    rejectionOf(5, 1, 1);
}

/// @brief A rejected `k` is named in the message.
TEST(RLK, NamesTheOffendingStep)
{
    const std::string message = rejectionOf(5, 3, -7);
    EXPECT_NE(message.find("-7"), std::string::npos) << message;
}

/// @brief The largest triplets that fit an `int` are accepted without
/// overflow.
TEST(RLK, AcceptsTripletsAtTheIntLimit)
{
    // int_max - 1 is even, so l = 2 divides it.
    const altx::RLK widest(int_max, 2, int_max);
    EXPECT_EQ(widest.step(), (int_max - 1) / 2);
    EXPECT_EQ(widest.k(), int_max);

    // 2l - 2 == int_max - 1 exactly: the largest l whose 2l-2 fits.
    const int l = (int_max - 1) / 2 + 1;
    EXPECT_EQ(altx::RLK(int_max, l, 1).step(), 1);
}

/// @brief A triplet whose `2l-2` does not fit an `int` is rejected, not
/// wrapped. Under the sanitizer presets, signed overflow would also abort.
TEST(RLK, RejectsLawDimensionsWhoseEmbeddingOverflows)
{
    const int first_overflowing_l = (int_max - 1) / 2 + 2;
    rejectionOf(int_max, first_overflowing_l, 1);
    rejectionOf(int_max, int_max, 1);
    rejectionOf(1, int_max, 1);
}

/// @brief Equality compares all three values.
TEST(RLK, ComparesAllThreeValues)
{
    const altx::RLK base(9, 3, 1);
    EXPECT_EQ(base, altx::RLK(9, 3, 1));
    EXPECT_NE(base, altx::RLK(5, 3, 1));
    EXPECT_NE(base, altx::RLK(9, 5, 1));
    EXPECT_NE(base, altx::RLK(9, 3, 2));
}

/// @brief Copies are equal to the original, and assignment replaces a value.
TEST(RLK, CopiesAndAssigns)
{
    const altx::RLK original(13, 4, 2);
    altx::RLK copy = original;
    EXPECT_EQ(copy, original);
    copy = altx::RLK(5, 3, 1);
    expectTriplet(copy, 5, 3, 1);
    expectTriplet(original, 13, 4, 2);
}

// --- Broadcasting -----------------------------------------------------------

/// @brief Three scalars make one triplet.
TEST(BroadcastRLK, ThreeScalarsMakeOneTriplet)
{
    const std::vector<altx::RLK> result = broadcast({9}, {3}, {2});
    ASSERT_EQ(result.size(), 1U);
    expectTriplet(result[0], 9, 3, 2);
}

/// @brief An empty `R` means `r = 2l-1` for each `l`, the Python default.
TEST(BroadcastRLK, EmptyRDefaultsToTheSmallestWindow)
{
    const std::vector<altx::RLK> docstring = broadcast({}, {3}, {1});
    ASSERT_EQ(docstring.size(), 1U);
    expectTriplet(docstring[0], 5, 3, 1);

    const std::vector<altx::RLK> several = broadcast({}, {2, 5, 4}, {1});
    ASSERT_EQ(several.size(), 3U);
    expectTriplet(several[0], 3, 2, 1);
    expectTriplet(several[1], 9, 5, 1);
    expectTriplet(several[2], 7, 4, 1);
}

/// @brief A scalar `K` is repeated against a list `L`.
TEST(BroadcastRLK, ScalarKAgainstListL)
{
    const std::vector<altx::RLK> result = broadcast({}, {3, 4}, {2});
    ASSERT_EQ(result.size(), 2U);
    expectTriplet(result[0], 5, 3, 2);
    expectTriplet(result[1], 7, 4, 2);
}

/// @brief A scalar `L` is repeated against a list `K`.
TEST(BroadcastRLK, ScalarLAgainstListK)
{
    const std::vector<altx::RLK> result = broadcast({}, {3}, {1, 2, 3});
    ASSERT_EQ(result.size(), 3U);
    expectTriplet(result[0], 5, 3, 1);
    expectTriplet(result[1], 5, 3, 2);
    expectTriplet(result[2], 5, 3, 3);
}

/// @brief Lists of equal length pair up element by element.
TEST(BroadcastRLK, EqualLengthListsPairUp)
{
    const std::vector<altx::RLK> result =
        broadcast({5, 13, 7}, {3, 4, 2}, {1, 2, 3});
    ASSERT_EQ(result.size(), 3U);
    expectTriplet(result[0], 5, 3, 1);
    expectTriplet(result[1], 13, 4, 2);
    expectTriplet(result[2], 7, 2, 3);
}

/// @brief A scalar `R` is repeated against a list `L`, as in Python.
TEST(BroadcastRLK, ScalarRAgainstListL)
{
    // 13 = 3*(2*3-2)+1 = 2*(2*4-2)+1.
    const std::vector<altx::RLK> result = broadcast({13}, {3, 4}, {1});
    ASSERT_EQ(result.size(), 2U);
    expectTriplet(result[0], 13, 3, 1);
    expectTriplet(result[1], 13, 4, 1);
}

/// @brief A list `R` against a scalar `L` broadcasts too, where Python
/// raises: a command line cannot tell a scalar from a one-element list.
TEST(BroadcastRLK, ListRAgainstScalarL)
{
    const std::vector<altx::RLK> result = broadcast({5, 9}, {3}, {1});
    ASSERT_EQ(result.size(), 2U);
    expectTriplet(result[0], 5, 3, 1);
    expectTriplet(result[1], 9, 3, 1);
}

/// @brief The given order is the result's order; it is never sorted.
TEST(BroadcastRLK, KeepsTheGivenOrder)
{
    const std::vector<altx::RLK> result = broadcast({}, {5, 3, 4}, {1});
    ASSERT_EQ(result.size(), 3U);
    EXPECT_EQ(result[0].l(), 5);
    EXPECT_EQ(result[1].l(), 3);
    EXPECT_EQ(result[2].l(), 4);
}

/// @brief Two lists longer than one, of different lengths, are rejected.
TEST(BroadcastRLK, RejectsMismatchedLengths)
{
    EXPECT_THROW((void)broadcast({}, {3, 4}, {1, 2, 3}), altx::ParameterError);
    EXPECT_THROW((void)broadcast({5, 9, 13}, {3, 4}, {1}),
                 altx::ParameterError);
    EXPECT_THROW((void)broadcast({5, 9}, {3}, {1, 2, 3}), altx::ParameterError);
}

/// @brief The message for mismatched lengths names both lengths.
TEST(BroadcastRLK, NamesTheMismatchedLengths)
{
    try
    {
        (void)broadcast({}, {3, 4}, {1, 2, 3, 4, 5});
        FAIL() << "lengths 2 and 5 were accepted";
    }
    catch (const altx::ParameterError &error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find('2'), std::string::npos) << message;
        EXPECT_NE(message.find('5'), std::string::npos) << message;
    }
}

/// @brief `L` and `K` must have at least one value; only `R` has a default.
TEST(BroadcastRLK, RejectsEmptyLOrK)
{
    EXPECT_THROW((void)broadcast({}, {}, {1}), altx::ParameterError);
    EXPECT_THROW((void)broadcast({5}, {3}, {}), altx::ParameterError);
    EXPECT_THROW((void)broadcast({}, {}, {}), altx::ParameterError);
}

/// @brief Every element is validated as a triplet, wherever it sits.
TEST(BroadcastRLK, RejectsAnInvalidElement)
{
    EXPECT_THROW((void)broadcast({5, 6}, {3}, {1}), altx::ParameterError);
    EXPECT_THROW((void)broadcast({}, {3, 1}, {1}), altx::ParameterError);
    EXPECT_THROW((void)broadcast({}, {3, 4}, {1, 0}), altx::ParameterError);
}

/// @brief The default `r = 2l-1` overflows for a huge `l`; it is rejected.
TEST(BroadcastRLK, RejectsADefaultRThatOverflows)
{
    EXPECT_THROW((void)broadcast({}, {int_max}, {1}), altx::ParameterError);
    EXPECT_THROW((void)broadcast({}, {(int_max / 2) + 2}, {1}),
                 altx::ParameterError);
}

/// @brief With an empty `R`, a non-positive `l` is rejected before `2l-1` is
///   computed from it: the default must not overflow on the way to the error.
TEST(BroadcastRLK, RejectsANonPositiveLWithDefaultR)
{
    for (const int bad : {1, 0, -1, std::numeric_limits<int>::min()})
    {
        EXPECT_THROW((void)broadcast({}, {bad}, {1}), altx::ParameterError)
            << "l = " << bad;
    }
}

/// @brief The largest `l` whose default `r = 2l-1` still fits is accepted.
TEST(BroadcastRLK, AcceptsTheLargestDefaultR)
{
    const int l = (int_max / 2) + 1;  // 2l - 1 == int_max
    const std::vector<altx::RLK> result = broadcast({}, {l}, {1});
    ASSERT_EQ(result.size(), 1U);
    EXPECT_EQ(result[0].r(), int_max);
    EXPECT_EQ(result[0].step(), 1);
}

/// @brief A repeated triplet is rejected; the same `l` with another `r` or
/// `k` is not a repeat.
TEST(BroadcastRLK, RejectsRepeatedTriplets)
{
    EXPECT_THROW((void)broadcast({}, {3, 3}, {1}), altx::ParameterError);
    EXPECT_THROW((void)broadcast({}, {3, 4, 3}, {2}), altx::ParameterError);
    // Three lists of one length: no value is broadcast, nothing is defaulted.
    EXPECT_THROW((void)broadcast({5, 5}, {3, 3}, {1, 1}), altx::ParameterError);

    EXPECT_EQ(broadcast({5, 9}, {3, 3}, {1}).size(), 2U);
    EXPECT_EQ(broadcast({}, {3, 3}, {1, 2}).size(), 2U);
}

// --- The length check -------------------------------------------------------

/// @brief A window as long as the shortest instance fits.
TEST(RequireFitsLength, AcceptsAWindowEqualToTheShortestInstance)
{
    const std::vector<altx::RLK> triplets = broadcast({5, 9}, {3}, {1});
    EXPECT_NO_THROW(altx::requireFitsLength(triplets, 9));
    EXPECT_NO_THROW(altx::requireFitsLength(triplets, 50));
}

/// @brief A window longer than the shortest instance is rejected, and the
/// message names both.
TEST(RequireFitsLength, RejectsAWindowLongerThanTheShortestInstance)
{
    const std::vector<altx::RLK> triplets = broadcast({5, 13}, {3}, {1});
    try
    {
        altx::requireFitsLength(triplets, 11);
        FAIL() << "r = 13 was accepted for length 11";
    }
    catch (const altx::ParameterError &error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("13"), std::string::npos) << message;
        EXPECT_NE(message.find("11"), std::string::npos) << message;
    }
}

/// @brief An instance of length zero fits nothing.
TEST(RequireFitsLength, RejectsEverythingForLengthZero)
{
    const std::vector<altx::RLK> triplets = broadcast({}, {2}, {1});
    EXPECT_THROW(altx::requireFitsLength(triplets, 0), altx::ParameterError);
}

/// @brief A length beyond the range of `int` is compared correctly.
TEST(RequireFitsLength, ComparesLengthsBeyondIntRange)
{
    const std::vector<altx::RLK> triplets = broadcast({int_max}, {2}, {1});
    const auto huge = static_cast<std::size_t>(int_max) + 1;
    EXPECT_NO_THROW(altx::requireFitsLength(triplets, huge));
    EXPECT_NO_THROW(
        altx::requireFitsLength(triplets, static_cast<std::size_t>(int_max)));
    EXPECT_THROW(altx::requireFitsLength(triplets,
                                         static_cast<std::size_t>(int_max) - 1),
                 altx::ParameterError);
}

/// @brief No triplets, nothing to check.
TEST(RequireFitsLength, AcceptsAnEmptyList)
{
    EXPECT_NO_THROW(altx::requireFitsLength(std::span<const altx::RLK>{}, 0));
}

}  // namespace
