#pragma once

#include <span>
#include <vector>
// #include <cstddef>

namespace altx
{

class RLK
{
public:
    RLK(int r, int l, int k)
        : my_r(static_cast<int>(r)),
          my_l(static_cast<int>(l)),
          my_k(static_cast<int>(k))
    {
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

std::vector<RLK> broadcastRLK(std::span<const int> R, std::span<const int> L,
                              std::span<const int> K)
{
    std::vector<RLK> ret;
    return ret;
}

void requireFitsLength(std::span<const RLK> triplets,
                       std::size_t shortest_length)
{
}

}  // namespace altx
