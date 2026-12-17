#pragma once

#include <cmath>
#include <type_traits>

namespace altx
{
namespace backend
{
namespace cpu
{
namespace linalg
{

template <typename T>
concept blas_scalar = requires {
    requires std::is_same<T, float>::value || std::is_same<T, double>::value;
};

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
