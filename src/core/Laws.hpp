/// @file
/// @brief The laws of one `(r, l, k)` triplet in host memory: altx::Laws.
///
/// A Laws holds what one `/laws/NNN` group of an ALTX file holds: the triplet,
/// the tensor `P` and the class of each law (DevelopmentPlan.md, "The ALTX
/// file"). It is the value that a backend uploads from and downloads to, that
/// a file is written from, and that the ranks exchange ("The backend seam").
/// It lives in `core/` so that `io/` can use it without knowing of backends.
/// tests/unit/test_laws.cpp pins the rules.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <utility>
#include <vector>

#include "core/Exceptions.hpp"
#include "core/RLK.hpp"
#include "core/Real.hpp"
#include "core/Tensor.hpp"

namespace altx
{

/// @brief The laws extracted for one triplet, each with its class label.
///
/// The laws are one `(m, l, n_laws)` tensor -- channels, components, laws --
/// with the channel outermost, so that the laws of a channel are a contiguous
/// `l x n_laws` matrix for BLAS (rule 2 of "The ALTX file"). A law index is
/// shared by all channels, and so is its class.
///
/// A Laws that exists is valid, as an altx::RLK is: the constructor checks the
/// shape, the number of classes and that every component is finite, since the
/// laws may come from a file ("Numerical policy"). No laws at all,
/// `n_laws == 0`, is legal: under MPI a rank may own no windows. Move-only, as
/// its tensor is.
class Laws
{
public:
    /// @brief Takes over the laws, and checks them against the triplet and the
    ///   classes.
    /// @param rlk The triplet the laws were extracted with.
    /// @param vectors The `(m, l, n_laws)` laws; moved in, not copied.
    /// @param classes The class label of each law, in the order of the laws;
    ///   any `int32`, neither sorted nor unique.
    /// @throws altx::Error If the rank is not 3, `m` is 0, the second extent is
    ///   not the `l` of @p rlk, the number of classes differs from `n_laws`, or
    ///   a component is NaN or infinite; the message names the first such
    ///   component.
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
                        throw Error(
                            std::format("Non finite value found at m: {}, l: "
                                        "{}, n_law: {}.",
                                        i, j, k));
                    }
                }
            }
        }
    }
    /// @brief Not copyable: the laws may be large.
    Laws(const Laws &) = delete;
    /// @brief Not copyable: the laws may be large.
    /// @return Never; deleted.
    Laws &operator=(const Laws &) = delete;
    /// @brief Takes over the laws and classes of @p other, allocating nothing.
    /// @param other The laws to move from; afterwards only to be destroyed or
    ///   assigned to.
    Laws(Laws &&other) noexcept = default;
    /// @brief Releases these laws, then takes over @p other's.
    /// @param other The laws to move from; afterwards only to be destroyed or
    ///   assigned to.
    /// @return `*this`.
    Laws &operator=(Laws &&other) noexcept = default;
    /// @brief The triplet the laws were extracted with.
    /// @return A copy of the triplet.
    RLK rlk() const noexcept { return my_rlk; }
    /// @brief The laws, `P` in the file.
    /// @return The `(m, l, n_laws)` tensor; the very block that was handed in.
    const Tensor<Real> &vectors() const noexcept { return my_vectors; }
    /// @brief The class label of each law, in order.
    /// @return A view of `n_laws` labels, valid as long as this object.
    std::span<const std::int32_t> classes() const noexcept
    {
        return my_classes;
    }
    /// @brief The number of channels.
    /// @return `m`, at least 1.
    std::size_t channels() const noexcept { return my_vectors.shape()[0]; }
    /// @brief The number of laws per channel.
    /// @return `n_laws`; 0 for an empty slice.
    std::size_t count() const noexcept { return my_vectors.shape()[2]; }

private:
    /// The triplet.
    RLK my_rlk;
    /// The class label of each law.
    std::vector<std::int32_t> my_classes;
    /// The `(m, l, n_laws)` laws.
    Tensor<Real> my_vectors;
};
}  // namespace altx
