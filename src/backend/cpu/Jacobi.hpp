#pragma once

#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace altx
{
namespace backend
{
namespace cpu
{
namespace linalg
{

template <typename T>
struct JacobiRotation
{
    T c;
    T s;
    T t;
};

template <typename T>
JacobiRotation<T> jacobiRotation(T app, T aqq, T apq) noexcept
{
    if (apq == 0.0)
    {
        return JacobiRotation{T{1.0}, T{0.0}, T{0.0}};
    }
    T tau = (aqq - app) / (2 * apq);
    T t = (tau >= 0 ? 1 : -1) / (std::abs(tau) + std::hypot(1.0, tau));
    T c = 1.0 / std::hypot(1.0, t);
    T s = t * c;
    return JacobiRotation{c, s, t};
}

template <typename T>
bool jacobiEigen(std::size_t n, T *a, T *w, T *v) noexcept
{
}

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
