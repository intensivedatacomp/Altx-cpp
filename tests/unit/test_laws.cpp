/// @file
/// @brief The laws of one `(r, l, k)` triplet in host memory: altx::Laws of
///   `core/Laws.hpp`.
///
/// A Laws holds what one `/laws/NNN` group of an ALTX file holds: the triplet,
/// the `(m, l, n_laws)` tensor `P` and the class of each law. It is what a
/// backend downloads to and uploads from, what a file is written from, and
/// what the ranks exchange. What is pinned:
///
///   * **One that exists is valid**, as with altx::RLK and
///     altx::io::DataSet: rank 3, at least one channel, `l` as in the triplet,
///     one class per law, every component finite.
///   * **No laws is legal**, `n_laws == 0`: under MPI a rank may own no
///     windows.
///   * **Move-only, and taking over the buffer** rather than copying it.
///
/// Messages are checked for the offending values, never for exact wording.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/Laws.hpp"
#include "core/RLK.hpp"
#include "core/Real.hpp"
#include "core/Tensor.hpp"

namespace
{

using altx::Laws;
using altx::Real;
using altx::RLK;
using altx::Tensor;
using Labels = std::vector<std::int32_t>;

// --- Compile-time properties ------------------------------------------------

// Never without a triplet, and never copied by accident; a move is free.
static_assert(!std::is_default_constructible_v<Laws>);
static_assert(!std::is_copy_constructible_v<Laws>);
static_assert(!std::is_copy_assignable_v<Laws>);
static_assert(std::is_nothrow_move_constructible_v<Laws>);
static_assert(std::is_nothrow_move_assignable_v<Laws>);

// Read-only access that cannot fail.
static_assert(
    std::is_same_v<decltype(std::declval<const Laws &>().rlk()), RLK>);
static_assert(std::is_same_v<decltype(std::declval<const Laws &>().vectors()),
                             const Tensor<Real> &>);
static_assert(std::is_same_v<decltype(std::declval<const Laws &>().classes()),
                             std::span<const std::int32_t>>);
static_assert(std::is_same_v<decltype(std::declval<const Laws &>().channels()),
                             std::size_t>);
static_assert(std::is_same_v<decltype(std::declval<const Laws &>().count()),
                             std::size_t>);
static_assert(noexcept(std::declval<const Laws &>().rlk()));
static_assert(noexcept(std::declval<const Laws &>().vectors()));
static_assert(noexcept(std::declval<const Laws &>().classes()));
static_assert(noexcept(std::declval<const Laws &>().channels()));
static_assert(noexcept(std::declval<const Laws &>().count()));

// --- Helpers ----------------------------------------------------------------

/// @brief Constructs a Laws that must be rejected, and returns the message.
/// @param rlk The triplet.
/// @param vectors The tensor of laws.
/// @param classes The class of each law.
/// @return The `what()` of the altx::Error thrown; empty, with a test failure
///   recorded, if nothing or something else was thrown.
std::string rejectionOf(const RLK &rlk, Tensor<Real> vectors, Labels classes)
{
    try
    {
        const Laws laws(rlk, std::move(vectors), std::move(classes));
        ADD_FAILURE() << "accepted, with " << laws.count() << " laws";
    }
    catch (const altx::Error &error)
    {
        return error.what();
    }
    catch (...)
    {
        ADD_FAILURE() << "threw something other than altx::Error";
    }
    return {};
}

/// @brief Whether a message mentions a value.
/// @param message The message.
/// @param value The text to look for.
/// @return Whether @p value occurs in @p message.
bool mentions(const std::string &message, const std::string &value)
{
    return message.find(value) != std::string::npos;
}

// --- Valid laws -------------------------------------------------------------

/// @brief What goes in comes out: 2 channels, `l = 3`, 4 laws.
TEST(Laws, HoldsWhatItWasGiven)
{
    Tensor<Real> vectors{2, 3, 4};
    vectors(1, 2, 3) = Real{0.5};
    const Laws laws(RLK(5, 3, 1), std::move(vectors), Labels{7, -1, 7, 0});

    EXPECT_EQ(laws.rlk(), RLK(5, 3, 1));
    EXPECT_EQ(laws.channels(), 2U);
    EXPECT_EQ(laws.count(), 4U);
    EXPECT_EQ(laws.vectors()(1, 2, 3), Real{0.5});
    // In the order of the laws: neither sorted nor made unique.
    EXPECT_EQ(Labels(laws.classes().begin(), laws.classes().end()),
              (Labels{7, -1, 7, 0}));
}

/// @brief The tensor is taken over, not copied: it may be large.
TEST(Laws, TakesOverTheBuffer)
{
    Tensor<Real> vectors{1, 3, 2};
    const Real *const block = vectors.data();
    Laws laws(RLK(5, 3, 1), std::move(vectors), Labels{0, 1});
    EXPECT_EQ(laws.vectors().data(), block);

    const Laws moved(std::move(laws));
    EXPECT_EQ(moved.vectors().data(), block);
    EXPECT_EQ(moved.count(), 2U);
}

/// @brief A rank may own no windows, and so no laws; the number of channels is
///   still known.
TEST(Laws, MayBeEmpty)
{
    const Laws laws(RLK(5, 3, 1), Tensor<Real>{2, 3, 0}, Labels{});
    EXPECT_EQ(laws.count(), 0U);
    EXPECT_EQ(laws.channels(), 2U);
    EXPECT_TRUE(laws.classes().empty());
}

// --- Rejections -------------------------------------------------------------

/// @brief The tensor must be `(m, l, n_laws)`; the message gives the rank.
TEST(Laws, RejectsAnotherRank)
{
    EXPECT_TRUE(mentions(
        rejectionOf(RLK(5, 3, 1), Tensor<Real>{3, 4}, Labels{0, 0, 0, 0}),
        "2"));
    EXPECT_FALSE(rejectionOf(RLK(5, 3, 1), Tensor<Real>{}, Labels{}).empty());
}

/// @brief There is no such thing as laws of no channels.
TEST(Laws, RejectsZeroChannels)
{
    EXPECT_FALSE(
        rejectionOf(RLK(5, 3, 1), Tensor<Real>{0, 3, 2}, Labels{0, 0}).empty());
}

/// @brief The second extent is the `l` of the triplet. Python's layout,
///   `(l, n_laws, m)`, is caught by this unless the extents coincide.
TEST(Laws, RejectsADimensionThatIsNotL)
{
    const std::string message =
        rejectionOf(RLK(5, 3, 1), Tensor<Real>{1, 14, 2}, Labels{0, 0});
    EXPECT_TRUE(mentions(message, "14")) << message;
    EXPECT_TRUE(mentions(message, "3")) << message;
}

/// @brief One class per law, no fewer and no more.
TEST(Laws, RejectsAnotherNumberOfClasses)
{
    const std::string fewer =
        rejectionOf(RLK(5, 3, 1), Tensor<Real>{1, 3, 12}, Labels(11, 0));
    EXPECT_TRUE(mentions(fewer, "12")) << fewer;
    EXPECT_TRUE(mentions(fewer, "11")) << fewer;
    EXPECT_FALSE(
        rejectionOf(RLK(5, 3, 1), Tensor<Real>{1, 3, 0}, Labels{0}).empty());
}

/// @brief NaN and infinity are not legal values, wherever they are, and the
///   laws may come from a file. The message gives channel, component and law.
TEST(Laws, RejectsNonFiniteComponents)
{
    for (const Real bad : {std::numeric_limits<Real>::quiet_NaN(),
                           std::numeric_limits<Real>::infinity(),
                           -std::numeric_limits<Real>::infinity()})
    {
        Tensor<Real> vectors{12, 3, 35};
        vectors(11, 2, 34) = bad;
        const std::string message =
            rejectionOf(RLK(5, 3, 1), std::move(vectors), Labels(35, 0));
        EXPECT_TRUE(mentions(message, "11")) << message;
        EXPECT_TRUE(mentions(message, "2")) << message;
        EXPECT_TRUE(mentions(message, "34")) << message;
    }
}

}  // namespace
