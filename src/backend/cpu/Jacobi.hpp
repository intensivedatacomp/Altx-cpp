#pragma once

#include <unistd.h>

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
    if (apq == T{0.0})
    {
        return JacobiRotation{T{1.0}, T{0.0}, T{0.0}};
    }
    T tau = (aqq - app) / (2 * apq);
    T t = (tau >= 0 ? 1 : -1) / (std::abs(tau) + std::hypot(T{1.0}, tau));
    T c = T{1.0} / std::hypot(T{1.0}, t);
    T s = t * c;
    return JacobiRotation{c, s, t};
}

template <typename T>
bool jacobiEigen(std::size_t n, T *a, T *w, T *v) noexcept
{
    if (n == 0)
    {
        return true;
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            v[i * n + j] = i == j ? T{1.0} : T{0.0};
        }
    }
    std::size_t maxiter = 1;
    std::size_t iter = 0;
    for (iter = 0; iter < maxiter; ++iter)
    {
        for (std::size_t p = 0; p < n - 1; ++p)
        {
            for (std::size_t q = p + 1; q < n; ++q)
            {
                if (a[p * n + q] == T{0.0})
                {
                    continue;
                }
                JacobiRotation<T> rot =
                    jacobiRotation(a[p * n + p], a[q * n + q], a[p * n + q]);
                for (std::size_t r = 0; r < n; ++r)
                {
                    v[r * n + p] = rot.c * v[r * n + p] - rot.s * v[r * n + q];
                    v[r * n + q] = rot.s * v[r * n + p] + rot.c * v[r * n + q];
                }
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        w[i] = v[i * n + i];
    }
    return iter < maxiter;
}

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
