#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/RLK.hpp"
#include "core/Real.hpp"
#include "core/Tensor.hpp"

namespace altx
{
class Laws
{
public:
    Laws(const RLK &rlk, Tensor<Real> vectors,
         std::vector<std::int32_t> classes)
        : my_rlk(rlk),
          my_classes(std::move(classes)),
          my_vectors(std::move(vectors))
    {
        if (my_vectors.rank() != 3)
        {
            throw Error(
                std::format("Non-empty tensors must have rank 3, got {}.",
                            my_vectors.rank()));
        }
        if (my_vectors.shape()[0] == 0)
        {
            throw Error("There must be at least 1 channel.");
        }
        if (my_vectors.shape()[1] != static_cast<std::size_t>(my_rlk.l()))
        {
            throw Error(std::format("vectors.shape[1] ({}) must be l ({}).",
                                    my_vectors.shape()[1], my_rlk.l()));
        }
        if (my_vectors.shape()[2] != my_classes.size())
        {
            throw Error(
                std::format("There must be exactly 1 class for each law, got "
                            "{} laws and {} classes",
                            my_vectors.shape()[2], my_classes.size()));
        }
        for (std::size_t i = 0; i < my_vectors.shape()[0]; ++i)
        {
            for (std::size_t j = 0; j < my_vectors.shape()[1]; ++j)
            {
                for (std::size_t k = 0; k < my_vectors.shape()[2]; ++k)
                {
                    if (!std::isfinite(my_vectors(i, j, k)))
                    {
                        throw NonFiniteError(i, j, k);
                    }
                }
            }
        }
    }
    Laws(const Laws &) = delete;
    Laws &operator=(const Laws &) = delete;
    Laws(Laws &&other) noexcept = default;
    Laws &operator=(Laws &&other) noexcept = default;
    RLK rlk() const noexcept { return my_rlk; }
    const Tensor<Real> &vectors() const noexcept { return my_vectors; }
    std::span<const std::int32_t> classes() const noexcept
    {
        return my_classes;
    }
    std::size_t channels() const noexcept { return my_vectors.shape()[0]; }
    std::size_t count() const noexcept { return my_vectors.shape()[2]; }

private:
    RLK my_rlk;
    std::vector<std::int32_t> my_classes;
    Tensor<Real> my_vectors;
};
}  // namespace altx
