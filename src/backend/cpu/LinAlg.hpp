#pragma once

#include <cblas.h>
#include <lapacke.h>
#include <openblas_config.h>

#include <cmath>
#include <ctime>
#include <span>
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

enum class Transpose
{
    no,
    yes
};

struct SyevdWorkspaceSize
{
    std::size_t reals;
    std::size_t integers;
};

using LapackInt = lapack_int;

template <blas_scalar T>
void gemm(Transpose trans_a, Transpose trans_b, std::size_t m, std::size_t n,
          std::size_t k, T alpha, const T *a, std::size_t lda, const T *b,
          std::size_t ldb, T beta, T *c, std::size_t ldc) noexcept
{
    CBLAS_TRANSPOSE tr_a =
        trans_a == Transpose::yes ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tr_b =
        trans_b == Transpose::yes ? CblasTrans : CblasNoTrans;
    if constexpr (std::is_same<T, float>::value)
    {
        cblas_sgemm(CblasRowMajor, tr_a, tr_b, static_cast<int>(m),
                    static_cast<int>(n), static_cast<int>(k), alpha, a,
                    static_cast<int>(lda), b, static_cast<int>(ldb), beta, c,
                    static_cast<int>(ldc));
    }
    else
    {
        cblas_dgemm(CblasRowMajor, tr_a, tr_b, static_cast<int>(m),
                    static_cast<int>(n), static_cast<int>(k), alpha, a,
                    static_cast<int>(lda), b, static_cast<int>(ldb), beta, c,
                    static_cast<int>(ldc));
    }
}

template <blas_scalar T>
SyevdWorkspaceSize syevdWorkspaceSize(std::size_t n)
{
}

template <blas_scalar T>
bool syevd(std::size_t n, T *a, T *w, std::span<T> work,
           std::span<LapackInt> iwork) noexcept
{
}

}  // namespace linalg
}  // namespace cpu
}  // namespace backend
}  // namespace altx
