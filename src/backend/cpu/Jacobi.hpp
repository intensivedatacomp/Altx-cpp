#pragma once

#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <ctime>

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

namespace
{
template <typename T>
bool isConverged(std::size_t n, T *a)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
        {
            if (i != j && a[i * n + j] > T{1e-5})
            {
                return false;
            }
        }
    }
    return true;
}
}  // namespace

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
    std::size_t maxiter = 10;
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
                for (std::size_t r = 0; r < n; ++r)
                {
                    if (r == p)
                    {
                        a[p * n + p] -= rot.t * a[p * n + q];
                    }
                    else if (r == q)
                    {
                        a[q * n + q] += rot.t * a[p * n + q];
                    }
                    else
                    {
                        a[r * n + p] =
                            rot.c * a[r * n + p] - rot.s * a[r * n + q];
                        a[r * n + q] =
                            rot.s * a[r * n + p] + rot.c * a[r * n + q];
                    }
                }
                a[p * n + q] = T{0.0};
                a[q * n + p] = T{0.0};
            }
        }
        if (isConverged(n, a))
        {
            break;
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        w[i] = a[i * n + i];
    }
    return iter < maxiter;
}

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
