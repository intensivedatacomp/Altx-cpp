/// @file
/// @brief The `(r, l, k)` triplet that fixes one run of the algorithm, and the
///   rules that make it valid.
///
/// A window of length `r` slides with step `k` over every channel, and is
/// sub-sampled with stride `step = (r-1)/(2l-2)` into a symmetric `l x l`
/// matrix whose smallest-eigenvalue eigenvector is a law (DevelopmentPlan.md,
/// "Goal of the code"). An altx::RLK can only be built through a constructor
/// that enforces these rules, so a kernel holding one never re-checks them.
///
/// Broadcasting the `R`, `L` and `K` lists of a command line or a file into
/// triplets is altx::broadcastRLK; the comparison against the shortest
/// instance, which needs the data, is altx::requireFitsLength. Both are called
/// by `Parameters::validate()` ("Validation happens once, in one place"). The
/// rules accept a superset of Python's, or reject earlier what Python fails on
/// later; the plan lists each difference. tests/unit/test_rlk.cpp pins them.

#pragma once

#include <algorithm>
#include <cstddef>
#include <format>
#include <limits>
#include <span>
#include <vector>

#include "core/Exceptions.hpp"
namespace altx
{

/// @brief One valid `(r, l, k)` triplet: window length, law dimension and
///   window step.
///
/// Every value is positive, `l >= 2`, `(r-1) % (2l-2) == 0` and `r >= 2l-1`,
/// so step() is at least 1; and `2l-1` fits an `int`, so no arithmetic on a
/// triplet overflows. A small, trivially copyable value type with no default
/// constructor: an RLK without values would be an invalid one.
class RLK
{
public:
    /// @brief Builds a triplet, rejecting any that breaks the rules above.
    /// @param r The window length; of the form `step*(2l-2)+1`, `step >= 1`.
    /// @param l The law dimension, the side of the embedded matrix; `>= 2`.
    /// @param k The step between consecutive windows; positive.
    /// @throws altx::ParameterError if a rule is broken, or if `2l-2` would
    ///   not fit an `int`. The message names the offending values.
    RLK(int r, int l, int k) : my_r(r), my_l(l), my_k(k)
    {
        if (r <= 0)
        {
            throw ParameterError(
                std::format("The given r {} is not positive.", r));
        }
        if (l <= 0)
        {
            throw ParameterError(
                std::format("The given l {} is not positive.", l));
        }
        if (k <= 0)
        {
            throw ParameterError(
                std::format("The given k {} is not positive.", k));
        }
        if (l < 2)
        {
            throw ParameterError(std::format("l {} must be larger than 1.", l));
        }
        if (std::numeric_limits<int>::max() / 2 <= l - 2)
        {
            throw ParameterError(
                std::format("The given l {} is too large, 2*l-2 would overflow "
                            "stored as int.",
                            l));
        }
        if ((r - 1) % (l - 2 + l) != 0)
        {
            throw ParameterError(
                std::format("Every r should have the form step*(2*l-2)+1, got "
                            "l: {} and r: {}.",
                            l, r));
        }
        if (r < l - 1 + l)
        {
            throw ParameterError(std::format(
                "The given r {} is smaller than 2*l-1 {}.", r, l - 1 + l));
        }
    }
    /// @brief The window length.
    /// @return `r`, at least `2l-1`.
    [[nodiscard]] int r() const noexcept { return my_r; }
    /// @brief The law dimension.
    /// @return `l`, at least 2.
    [[nodiscard]] int l() const noexcept { return my_l; }
    /// @brief The step between consecutive windows.
    /// @return `k`, at least 1.
    [[nodiscard]] int k() const noexcept { return my_k; }
    /// @brief The stride at which a window is sub-sampled into the embedding.
    /// @return `(r-1)/(2l-2)`, exact and at least 1.
    [[nodiscard]] int step() const noexcept
    {
        return (my_r - 1) / (my_l - 2 + my_l);
    }

    /// @brief Two triplets are equal when all three values are.
    /// @param other The triplet to compare with.
    /// @return Whether `r`, `l` and `k` all match.
    bool operator==(const RLK &other) const noexcept = default;

private:
    int my_r;  ///< The window length.
    int my_l;  ///< The law dimension.
    int my_k;  ///< The window step.
};

/// @brief Broadcasts the `R`, `L` and `K` lists into validated triplets.
///
/// The lists broadcast to their common length, and a list of length 1 stands
/// for a scalar -- a command line cannot tell `-L 3` from a one-element list.
/// An empty `R` means `r = 2l-1` for each `l`, the Python default. The order
/// of the result is the order of the input, never sorted: it is the order of
/// the `/parameters/rlk` rows and of the feature columns.
/// @param R The window lengths; may be empty.
/// @param L The law dimensions; not empty.
/// @param K The window steps; not empty.
/// @return One triplet per position of the broadcast lists.
/// @throws altx::ParameterError if `L` or `K` is empty, if two lists longer
///   than 1 differ in length, if a triplet is invalid (see RLK::RLK) or its
///   default `r = 2l-1` would overflow, or if a triplet is repeated.
[[nodiscard]] inline std::vector<RLK> broadcastRLK(std::span<const int> R,
                                                   std::span<const int> L,
                                                   std::span<const int> K)
{
    std::vector<RLK> ret;
    if (L.size() == 0)
    {
        throw ParameterError("The given L vector is empty.");
    }
    if (K.size() == 0)
    {
        throw ParameterError("The given K vector is empty.");
    }
    std::vector<int> r_vals;
    std::vector<int> l_vals;
    std::vector<int> k_vals;
    const std::size_t res_len =
        std::max(R.size(), std::max(L.size(), K.size()));
    if (((R.size() > 1 && L.size() > 1) && R.size() != L.size()) ||
        ((R.size() > 1 && K.size() > 1) && R.size() != K.size()) ||
        ((L.size() > 1 && K.size() > 1) && L.size() != K.size()))
    {
        throw ParameterError(std::format(
            "The lengths of R, L, and K have to be same if they are longer "
            "than 1, got len(R): {}, len(L): {}, len(K): {}",
            R.size(), L.size(), K.size()));
    }
    if (R.size() == 1)
    {
        r_vals.resize(res_len, R[0]);
    }
    else
    {
        r_vals.assign(R.begin(), R.end());
    }
    if (L.size() == 1)
    {
        l_vals.resize(res_len, L[0]);
    }
    else
    {
        l_vals.assign(L.begin(), L.end());
    }
    if (K.size() == 1)
    {
        k_vals.resize(res_len, K[0]);
    }
    else
    {
        k_vals.assign(K.begin(), K.end());
    }
    if (R.size() == 0)
    {
        r_vals.resize(res_len);
        for (std::size_t i = 0; i < res_len; i++)
        {
            if (l_vals[i] < 2)
            {
                throw ParameterError(std::format(
                    "l must be at least 2, but got {}.", l_vals[i]));
            }
            if (std::numeric_limits<int>::max() / 2 <= l_vals[i] - 2)
            {
                throw ParameterError(std::format(
                    "The given l {} is too large, 2*l-1 would overflow "
                    "stored as int.",
                    l_vals[i]));
            }
            r_vals[i] = l_vals[i] - 1 + l_vals[i];
        }
    }
    for (std::size_t i = 0; i < res_len; i++)
    {
        RLK rlk(r_vals[i], l_vals[i], k_vals[i]);
        if (std::find(ret.begin(), ret.end(), rlk) != ret.end())
        {
            throw ParameterError(std::format(
                "Parameter configuration (R, L, K)=({}, {}, {}) is repeated.",
                r_vals[i], l_vals[i], k_vals[i]));
        }
        ret.push_back(rlk);
    }
    return ret;
}

/// @brief Checks that every window fits the shortest instance.
///
/// Python's `R > min(train_length)`. Separate from broadcastRLK because it
/// needs the data.
/// @param triplets The triplets to check.
/// @param shortest_length The length of the shortest instance.
/// @throws altx::ParameterError naming the first `r` longer than
///   `shortest_length`.
inline void requireFitsLength(std::span<const RLK> triplets,
                              std::size_t shortest_length)
{
    for (std::size_t i = 0; i < triplets.size(); i++)
    {
        if (static_cast<std::size_t>(triplets[i].r()) > shortest_length)
        {
            throw ParameterError(
                std::format("R {} is greater than the shortest length: {}",
                            triplets[i].r(), shortest_length));
        }
    }
}

}  // namespace altx
