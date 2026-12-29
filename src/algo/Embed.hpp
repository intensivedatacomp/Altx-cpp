/// @file
/// @brief Windowing and the strided embedding: which samples of a series each
///   phase of the algorithm reads.
///
/// With `step = (r-1)/(2l-2)`, both phases sub-sample a channel `x` with
/// stride `step` at positions `k` apart, but in different shapes
/// (DevelopmentPlan.md, "Goal of the code"; milestone 3, item 15):
///
///   * **Training** embeds the `r` points of window `w` into the symmetric
///     `l x l` matrix `S[i][j] = x[w*k + (i+j)*step]`: altx::algo::windowCount
///     and altx::algo::embedWindow.
///   * **Transforming** takes `l` samples per position, the row
///     `D[i][j] = x[i*k + j*step]`, which spans only `(l-1)*step + 1` points:
///     altx::algo::rowCount and altx::algo::embedRows.
///
/// Every function works on one channel of one instance, cut by the caller to
/// the valid length of the instance, so padding is never read. Nothing here
/// throws or allocates, being called once per window inside a parallel region.
/// tests/unit/test_embed.cpp pins the behaviour.

#pragma once

#include <cassert>
#include <csetjmp>
#include <cstddef>
#include <span>

#include "core/RLK.hpp"
#include "core/Real.hpp"

namespace altx
{
/// @brief The parts of the algorithm that every backend shares.
namespace algo
{

/// @brief The number of training windows in a series: the starting points
///   `0, k, 2k, ...` at which `r` points fit.
///
/// Exact, unlike Python's `_nol`, which is an upper bound for sizing a buffer.
/// The totals must be known in advance to split the windows between threads
/// and ranks (DevelopmentPlan.md, "Parallel decomposition").
/// @param length The number of samples in the series.
/// @param rlk The triplet.
/// @return `(length - r) / k + 1`, or 0 if @p length is below `r`.
inline std::size_t windowCount(std::size_t length, const RLK &rlk) noexcept
{
    const std::size_t r = static_cast<std::size_t>(rlk.r());
    const std::size_t k = static_cast<std::size_t>(rlk.k());
    if (r > length)
    {
        return 0;
    }
    return (length - r) / k + 1;
}

/// @brief The number of rows a series is transformed into, `nol_tilde`: the
///   starting points `0, k, 2k, ...` at which `(l-1)*step + 1` points fit.
///
/// Never below windowCount(), since a row spans fewer points than a window.
/// This is the formula of Python's `multiply_only`; the `_multiply` it differs
/// from may drop rows at the end (DevelopmentPlan.md, "Deliberate divergences
/// from Python").
/// @param length The number of samples in the series.
/// @param rlk The triplet.
/// @return `(length - (l-1)*step - 1) / k + 1`, or 0 if not even one row fits.
inline std::size_t rowCount(std::size_t length, const RLK &rlk) noexcept
{
    const std::size_t l = static_cast<std::size_t>(rlk.l());
    const std::size_t k = static_cast<std::size_t>(rlk.k());
    const std::size_t step = static_cast<std::size_t>(rlk.step());
    if (length < step * (l - 1) + 1)
    {
        return 0;
    }
    return (length - step * (l - 1) - 1) / k + 1;
}

/// @brief Embeds one training window into its symmetric matrix,
///   `S[i][j] = x[window*k + (i+j)*step]`.
///
/// Equal elements are copies of the same sample, so the matrix is symmetric
/// bit for bit, and its layout, row- or column-major, does not matter.
/// @param series One channel, cut to the valid length of the instance.
/// @param rlk The triplet.
/// @param window The index of the window; it starts at sample `window * k`.
/// @param matrix Receives the `l x l` matrix, contiguous.
/// @pre `window < windowCount(series.size(), rlk)` and
///   `matrix.size() == l * l`. Only the first is checked, by `assert` in debug
///   builds.
inline void embedWindow(std::span<const Real> series, const RLK &rlk,
                        std::size_t window, std::span<Real> matrix) noexcept
{
    const std::size_t l = static_cast<std::size_t>(rlk.l());
    const std::size_t k = static_cast<std::size_t>(rlk.k());
    const std::size_t step = static_cast<std::size_t>(rlk.step());
    assert(window < windowCount(series.size(), rlk));
    assert(matrix.size() == l * l);
    for (std::size_t i = 0; i < l; ++i)
    {
        for (std::size_t j = 0; j < l; ++j)
        {
            matrix[i * l + j] = series[window * k + (i + j) * step];
        }
    }
}

/// @brief Embeds a block of consecutive rows for the transform,
///   `D[i][j] = x[(first+i)*k + j*step]`.
///
/// A block rather than all rows, because the projection is blocked over the
/// row axis (DevelopmentPlan.md, "The projection is a thin-k GEMM, and `M` may
/// not fit"). The block is row-major and contiguous, with leading dimension
/// `l`, ready for altx::backend::cpu::linalg::gemm.
/// @param series One channel, cut to the valid length of the instance.
/// @param rlk The triplet.
/// @param first The index of the first row, counted in the whole series.
/// @param count The number of rows; zero writes nothing.
/// @param rows Receives the `count x l` block; row `first` comes first.
/// @pre `first + count <= rowCount(series.size(), rlk)` and
///   `rows.size() == count * l`. Only the first is checked, by `assert` in
///   debug builds.
inline void embedRows(std::span<const Real> series, const RLK &rlk,
                      std::size_t first, std::size_t count,
                      std::span<Real> rows) noexcept
{
    const std::size_t l = static_cast<std::size_t>(rlk.l());
    const std::size_t k = static_cast<std::size_t>(rlk.k());
    const std::size_t step = static_cast<std::size_t>(rlk.step());
    assert(first + count <= rowCount(series.size(), rlk));
    assert(rows.size() == l * count);
    for (std::size_t i = 0; i < count; ++i)
    {
        const std::size_t row_idx = first + i;
        for (std::size_t j = 0; j < l; ++j)
        {
            rows[i * l + j] = series[row_idx * k + j * step];
        }
    }
}

}  // namespace algo
}  // namespace altx
