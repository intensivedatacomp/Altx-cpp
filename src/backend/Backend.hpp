/// @file
/// @brief The seam between the algorithm and where it is computed:
///   altx::backend::Backend, and the handles it gives out.
///
/// The compute backend is one of the two orthogonal axes (DevelopmentPlan.md,
/// "The backend seam"). It is chosen at run time, and the algorithm sees only a
/// `const Backend &`. The seam is crossed a few thousand times per run, with
/// millions of operations behind each call, so a virtual call costs nothing
/// that can be measured. This header is compiled in every configuration and
/// must never include MPI, HIP or BLAS headers. tests/unit/test_backend.cpp
/// pins the interface.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "core/Laws.hpp"
#include "core/Parameters.hpp"
#include "core/RLK.hpp"
#include "core/Real.hpp"
#include "core/Tensor.hpp"
#include "dist/Communicator.hpp"
#include "io/DataSet.hpp"

namespace altx
{
/// @brief Where the arithmetic is done: the interface to a compute backend, and
///   the backends themselves.
namespace backend
{

/// @brief The laws of one triplet, in the memory of the backend that made them.
///
/// An opaque handle: it tells the shape of the laws and nothing of where they
/// are, which is what keeps them on the device between Backend::extractLaws()
/// and Backend::project(). Backend::download() gives the laws themselves. A
/// handle is valid only with the backend that handed it out.
class LawStore
{
public:
    /// @brief Not movable: a polymorphic base would slice.
    /// @param other Unused; deleted.
    LawStore(LawStore &&other) = delete;
    /// @brief Not copyable: a polymorphic base would slice.
    LawStore(const LawStore &) = delete;
    /// @brief Not copyable: a polymorphic base would slice.
    /// @return Never; deleted.
    LawStore &operator=(const LawStore &) = delete;
    /// @brief Not movable: a polymorphic base would slice.
    /// @param other Unused; deleted.
    /// @return Never; deleted.
    LawStore &operator=(LawStore &&other) = delete;
    /// @brief The triplet the laws were extracted with.
    /// @return A copy of the triplet.
    virtual RLK rlk() const noexcept = 0;
    /// @brief The number of channels.
    /// @return `m`, at least 1.
    virtual std::size_t channels() const noexcept = 0;
    /// @brief The number of laws per channel.
    /// @return `n_laws`; 0 is legal, as in altx::Laws.
    virtual std::size_t count() const noexcept = 0;
    /// @brief Virtual, so a handle can be owned through the base.
    virtual ~LawStore() = default;

protected:
    /// @brief Nothing to set up; implementations do their own.
    LawStore() = default;
};

/// @brief One instance projected onto every law: the matrix `M` of
///   each channel, which need not exist.
///
/// `M` may be gigabytes for a single instance, so this is a handle that tells
/// only the shape. A backend may evaluate it lazily, a block of rows at a time
/// inside Backend::extractFeatures() (DevelopmentPlan.md, "The projection is a
/// thin-k GEMM, and `M` may not fit"). It may therefore refer to the data set
/// and the laws it was made from, **which must outlive it**. A handle is valid
/// only with the backend that handed it out.
class Projection
{
public:
    /// @brief Not copyable: a polymorphic base would slice.
    Projection(const Projection &) = delete;
    /// @brief Not movable: a polymorphic base would slice.
    /// @param other Unused; deleted.
    Projection(Projection &&other) = delete;
    /// @brief Not copyable: a polymorphic base would slice.
    /// @return Never; deleted.
    Projection &operator=(const Projection &) = delete;
    /// @brief Not movable: a polymorphic base would slice.
    /// @param other Unused; deleted.
    /// @return Never; deleted.
    Projection &operator=(Projection &&other) = delete;
    /// @brief The number of channels.
    /// @return `m`, at least 1.
    virtual std::size_t channels() const noexcept = 0;
    /// @brief The number of rows of `M`: the positions at which the instance is
    ///   embedded.
    /// @return altx::algo::rowCount() of the instance, at least 1.
    virtual std::size_t rows() const noexcept = 0;
    /// @brief The number of columns of `M`.
    /// @return LawStore::count() of the laws projected onto.
    virtual std::size_t laws() const noexcept = 0;
    /// @brief Virtual, so a handle can be owned through the base.
    virtual ~Projection() = default;

protected:
    /// @brief Nothing to set up; implementations do their own.
    Projection() = default;
};

/// @brief What training on one triplet yields: the laws, and two counters to
///   report.
///
/// Both count eigenproblems, one per channel of a window, and are 64 bits wide
/// so that altx::dist::Communicator::allReduceSum() can sum them over ranks.
struct Extraction
{
    /// The laws; never null when Backend::extractLaws() returns.
    std::unique_ptr<LawStore> laws;
    /// Eigenproblems that were not solved. Their windows gave no law.
    std::uint64_t failures = 0;
    /// Solved eigenproblems whose two smallest `|lambda|` were too close to
    /// choose between reliably (DevelopmentPlan.md, "Near-degenerate
    /// eigenvalues"). That alone does not discard a window.
    std::uint64_t near_degenerate = 0;
};

/// @brief Where the arithmetic happens: the three compute stages, and the
///   transfers between them.
///
/// extractLaws(), project() and extractFeatures() compute; upload() and
/// download() are the only ways into and out of the backend's memory. A run
/// that trains and transforms in one process needs neither.
///
/// Every method is `const` and may be called from several threads at once,
/// since the transform parallelises over instances outside the backend. An
/// implementation with state of its own, such as a device queue, must guard it.
///
/// A handle from another backend is rejected with altx::Error.
class Backend
{
public:
    /// @brief Not copyable: a polymorphic base would slice.
    Backend(const Backend &) = delete;
    /// @brief Not movable: a polymorphic base would slice.
    /// @param other Unused; deleted.
    Backend(Backend &&other) = delete;
    /// @brief Not copyable: a polymorphic base would slice.
    /// @return Never; deleted.
    Backend &operator=(const Backend &) = delete;
    /// @brief Not movable: a polymorphic base would slice.
    /// @param other Unused; deleted.
    /// @return Never; deleted.
    Backend &operator=(Backend &&other) = delete;

    /// @brief Extracts the laws of a slice of the training windows.
    ///
    /// The windows of all instances form one index space: those of instance 0
    /// in order, then those of instance 1, and so on, with
    /// altx::algo::windowCount() windows each. An index stands for the window
    /// in every channel, and gives one law index. A window that fails in any
    /// channel gives no law in any, and the others close up in order, so slices
    /// taken in rank order and concatenated are the serial result.
    /// @param train The training data.
    /// @param rlk The triplet.
    /// @param windows The slice of the index space; may be empty.
    /// @return The laws, each with the class of its instance, and the counters.
    /// @throws altx::Error If @p windows reaches past the last window.
    virtual Extraction extractLaws(const io::DataSet &train, const RLK &rlk,
                                   dist::IndexRange windows) const = 0;
    /// @brief Projects one instance onto every law, or prepares to: see
    ///   Projection.
    /// @param data The data set holding the instance; must outlive the result.
    /// @param instance The index of the instance.
    /// @param laws Laws this backend handed out; must outlive the result.
    /// @return The projection; never null.
    /// @throws altx::Error If @p instance is out of range, the data and
    ///   the laws differ in the number of channels, or the instance is too
    ///   short for a single row.
    virtual std::unique_ptr<Projection> project(const io::DataSet &data,
                                                std::size_t instance,
                                                const LawStore &laws) const = 0;
    /// @brief Reduces a projection to features: squares it, splits the laws by
    ///   class, takes the quantile over the laws and the statistic over the
    ///   rows.
    /// @param projection A projection this backend handed out.
    /// @param class_labels The classes, in the order of the feature columns.
    ///   Given rather than derived from the laws, since a class without laws
    ///   would silently shift the columns.
    /// @param methods The extraction methods, in the order of the columns.
    /// @return The features, `(classes, methods, channels)`; flattened, the
    ///   order of the columns of this triplet in the file.
    /// @throws altx::Error If a class has no laws.
    /// @throws altx::NumericalError If a feature is not finite.
    virtual Tensor<Real> extractFeatures(
        const Projection &projection,
        std::span<const std::int32_t> class_labels,
        std::span<const ExtractionMethod> methods) const = 0;
    /// @brief Brings laws from host memory into the backend's.
    /// @param laws The laws. By value, so that a backend on the host can take
    ///   over the buffer.
    /// @return The handle; never null.
    virtual std::unique_ptr<LawStore> upload(Laws laws) const = 0;
    /// @brief Copies laws to host memory: to write them to a file, or to
    ///   exchange them between ranks.
    /// @param laws Laws this backend handed out; left as they are.
    /// @return The laws, in the same order.
    virtual Laws download(const LawStore &laws) const = 0;
    /// @brief Evaluates a projection in full.
    ///
    /// For `--save-multiplied` and the tests only: the result may be gigabytes.
    /// @param projection A projection this backend handed out.
    /// @return `M` before squaring, `(channels, rows, laws)`.
    virtual Tensor<Real> download(const Projection &projection) const = 0;
    /// @brief Virtual, so a backend can be owned through the base.
    virtual ~Backend() = default;

protected:
    /// @brief Nothing to set up; implementations do their own.
    Backend() = default;
};

}  // namespace backend
}  // namespace altx
