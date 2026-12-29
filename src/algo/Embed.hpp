
#pragma once

#include <cstddef>
#include <span>

#include "core/RLK.hpp"
#include "core/Real.hpp"

namespace altx
{
namespace algo
{

inline std::size_t windowCount(std::size_t length, const RLK &rlk) noexcept
{
    std::size_t r = static_cast<std::size_t>(rlk.r());
    std::size_t k = static_cast<std::size_t>(rlk.k());
    if (r > length)
    {
        return 0;
    }
    return (length - r) / k + 1;
}

inline std::size_t rowCount(std::size_t length, const RLK &rlk) noexcept
{
    std::size_t r = static_cast<std::size_t>(rlk.r());
    std::size_t l = static_cast<std::size_t>(rlk.l());
    std::size_t k = static_cast<std::size_t>(rlk.k());
    std::size_t step = (r - 1) / (2 * l - 2);
    if (length < step * (l - 1) + 1)
    {
        return 0;
    }
    return (length - step * (l - 1) - 1) / k + 1;
}

inline void embedWindow(std::span<const Real> series, const RLK &rlk,
                        std::size_t window, std::span<Real> matrix) noexcept
{
}

inline void embedRows(std::span<const Real> series, const RLK &rlk,
                      std::size_t first, std::size_t count,
                      std::span<Real> rows) noexcept
{
}

}  // namespace algo
}  // namespace altx
