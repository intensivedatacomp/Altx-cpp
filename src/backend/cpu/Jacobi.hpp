#pragma once

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <ctime>
#include <limits>

namespace altx
{
namespace backend
{
namespace cpu
{
namespace linalg
{

constexpr int relative_tolerance = 100;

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
    T running_avg = T{0.0};
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
        {
            running_avg += a[i * n + j] / static_cast<T>(n);
            T epsilon = std::numeric_limits<T>::epsilon();
            if (i != j && std::abs(a[i * n + j] / running_avg) >
                              relative_tolerance * epsilon)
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
            if (!std::isfinite(a[i * n + j]))
            {
                return false;
            }
        }
    }
    std::size_t max_sweeps = 10;
    std::size_t sweep_iter = 0;
    for (sweep_iter = 0; sweep_iter < max_sweeps; ++sweep_iter)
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
                    T vpr = v[p * n + r];
                    T vqr = v[q * n + r];
                    v[p * n + r] = rot.c * vpr - rot.s * vqr;
                    v[q * n + r] = rot.s * vpr + rot.c * vqr;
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
                        T arp = a[r * n + p];
                        T arq = a[r * n + q];
                        a[r * n + p] = rot.c * arp - rot.s * arq;
                        a[p * n + r] = rot.c * arp - rot.s * arq;
                        a[r * n + q] = rot.s * arp + rot.c * arq;
                        a[q * n + r] = rot.s * arp + rot.c * arq;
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
    if (sweep_iter >= max_sweeps)
    {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        w[i] = a[i * n + i];
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        T *smallest_it = std::min_element(w + i, w + n);
        std::size_t smallest_idx = static_cast<std::size_t>(smallest_it - w);
        if (i != smallest_idx)
        {
            std::swap(w[i], w[smallest_idx]);
            std::swap_ranges(&v[i * n], &v[i * n + n], &v[smallest_idx * n]);
        }
    }

    return true;
}

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
