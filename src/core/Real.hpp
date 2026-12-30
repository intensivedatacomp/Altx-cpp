/// @file
/// @brief The scalar type of the algorithm, altx::Real.
///
/// One typedef, chosen at configure time, so exactly one instantiation exists
/// per binary; only the BLAS wrapper is templated on the scalar type
/// (DevelopmentPlan.md, "Scalar type"). It lives in `core/` because every
/// layer -- `io/`, `backend/`, `dist/` -- needs it, and `core/` depends on
/// none of them.

#pragma once

/// @brief Adaptive Law-Based Transformation for time series: everything this
///   project defines. The core value types are directly in it.
namespace altx
{
/// @brief The scalar type of the algorithm, `double` or `float`, chosen at
///   configure time by `ALTX_SCALAR` (DevelopmentPlan.md, "Scalar type").
using Real = ALTX_SCALAR;
}  // namespace altx
