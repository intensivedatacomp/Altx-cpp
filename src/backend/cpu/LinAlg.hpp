#pragma once

#include <cblas.h>
#include <lapacke.h>
#include <sys/stat.h>

#include <cmath>
#include <concepts>
#include <cstddef>
#include <ctime>
#include <span>

namespace altx
{
namespace backend
{
namespace cpu
{
namespace linalg
{

template <typename T>
concept blas_scalar =
    requires { requires std::same_as<T, float> || std::same_as<T, double>; };

using LapackInt = lapack_int;

/*
extern "C"
{
    void LAPACKE_ssyevd(char *jobz, char *uplo, LapackInt *n, float *a,
                        LapackInt *lda, float *w, float *work, LapackInt *lwork,
                        LapackInt *iwork, LapackInt *liwork, LapackInt *info);
}
*/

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

template <blas_scalar T>
void gemm(Transpose trans_a, Transpose trans_b, std::size_t m, std::size_t n,
          std::size_t k, T alpha, const T *a, std::size_t lda, const T *b,
          std::size_t ldb, T beta, T *c, std::size_t ldc) noexcept
{
    CBLAS_TRANSPOSE tr_a =
        trans_a == Transpose::yes ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE tr_b =
        trans_b == Transpose::yes ? CblasTrans : CblasNoTrans;
    if constexpr (std::same_as<T, float>)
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
    LapackInt N = static_cast<LapackInt>(n);
    LapackInt lda = N;
    LapackInt info;
    LapackInt lwork = -1;
    LapackInt liwork = -1;
    LapackInt iwork;
    T w;
    T a;
    T work;
    if constexpr (std::same_as<T, float>)
    {
        LAPACK_ssyevd("V", "U", &N, &a, &lda, &w, &work, &lwork, &iwork,
                      &liwork, &info);
    }
    else
    {
        LAPACK_dsyevd("V", "U", &N, &a, &lda, &w, &work, &lwork, &iwork,
                      &liwork, &info);
    }
    return SyevdWorkspaceSize{static_cast<std::size_t>(work),
                              static_cast<std::size_t>(iwork)};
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
