#pragma once

#include <algorithm>
#include <cstddef>
#include <format>
// #include <iostream>
#include <limits>
#include <span>
#include <vector>

#include "core/Exceptions.hpp"
namespace altx
{

class RLK
{
public:
    RLK(int r, int l, int k) : my_r(r), my_l(l), my_k(k)
    {
        if (r <= 0)
        {
            throw ParameterError(std::format("The given r {} is negative.", r));
        }
        if (l <= 0)
        {
            throw ParameterError(std::format("The given l {} is negative.", l));
        }
        if (k <= 0)
        {
            throw ParameterError(std::format("The given k {} is negative.", k));
        }
        if (l < 2)
        {
            throw ParameterError(std::format("l {} must be larger than 1.", l));
        }
        if (std::numeric_limits<int>::max() - 1 <= l)
        {
            throw ParameterError(
                std::format("The given l {} is too large, it cannot be the "
                            "maximum value of int.",
                            l));
        }
        if (std::numeric_limits<int>::max() / 2 <= l - 2)
        {
            throw ParameterError(
                std::format("The given l {} is too large, 2*l would overflow "
                            "stored as int.",
                            l));
        }
        if (std::numeric_limits<int>::max() - l - l < -2)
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
    [[nodiscard]] int r() const noexcept { return my_r; }
    [[nodiscard]] int l() const noexcept { return my_l; }
    [[nodiscard]] int k() const noexcept { return my_k; }
    [[nodiscard]] int step() const noexcept
    {
        return (my_r - 1) / (2 * my_l - 2);
    }

    bool operator==(const RLK &other) const noexcept
    {
        return my_r == other.r() && my_l == other.l() && my_k == other.k();
    }

private:
    int my_r;
    int my_l;
    int my_k;
};

inline std::vector<RLK> broadcastRLK(std::span<const int> R,
                                     std::span<const int> L,
                                     std::span<const int> K)
{
    std::vector<RLK> ret;
    if (L.size() == 0)
    {
        throw ParameterError(std::format("The given L vector is empty."));
    }
    if (K.size() == 0)
    {
        throw ParameterError(std::format("The given K vector is empty."));
    }
    if (R.size() == L.size() && L.size() == K.size())
    {
        // ret.resize(R.size());
        for (std::size_t i = 0; i < R.size(); i++)
        {
            RLK rlk(R[i], L[i], K[i]);
            if (std::find(ret.begin(), ret.end(), rlk) == ret.end())
            {
                ret.push_back(rlk);
            }
            else
            {
                throw altx::ParameterError(std::format(
                    "The RLK triplet ({}, {}, {}) was given multiple times.",
                    rlk.r(), rlk.l(), rlk.k()));
            }
        }
        return ret;
    }
    std::vector<int> r_vals;
    std::vector<int> l_vals;
    std::vector<int> k_vals;
    const unsigned long res_len =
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
            if (std::numeric_limits<int>::max() / 2 <= l_vals[i] - 2 ||
                std::numeric_limits<int>::max() - l_vals[i] - l_vals[i] < -2)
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
        if (std::find(ret.begin(), ret.end(), rlk) == ret.end())
        {
            ret.push_back(rlk);
        }
        else
        {
            throw altx::ParameterError(std::format(
                "The RLK triplet ({}, {}, {}) was given multiple times.",
                rlk.r(), rlk.l(), rlk.k()));
        }
    }
    return ret;
}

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
