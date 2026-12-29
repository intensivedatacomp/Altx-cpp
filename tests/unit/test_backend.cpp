/// @file
/// @brief The seam between the algorithm and where it is computed:
///   altx::backend::Backend of `backend/Backend.hpp`, with the handles it
///   gives out, altx::backend::LawStore and altx::backend::Projection.
///
/// The compute backend is one of the two orthogonal axes (DevelopmentPlan.md,
/// "The backend seam"). An interface has little behaviour of its own, so most
/// of this file is checked by the compiler. What is pinned:
///
///   * **Three stages and the transfers between them.** `extractLaws`,
///     `project` and `extractFeatures` compute; `upload` and `download` are
///     the only ways in and out of a backend's memory.
///   * **Opaque handles.** The laws and the projection stay where the backend
///     put them, and tell only their shape. So a run from training to features
///     needs no transfer, and a projection need not exist in memory at all: a
///     backend may evaluate it a block of rows at a time.
///   * **Usable from several threads**: every member of Backend is `const`.
///   * **An interface, and nothing of an implementation.** The FakeBackend
///     below is written against the header alone, and the pipelines see only a
///     `const Backend &`.
///
/// The numbers are not checked here, since they would be those of the fake;
/// the tests of `CpuBackend` do that.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "backend/Backend.hpp"
#include "core/Laws.hpp"
#include "core/Parameters.hpp"
#include "core/RLK.hpp"
#include "core/Real.hpp"
#include "core/Tensor.hpp"
#include "dist/Communicator.hpp"
#include "io/DataSet.hpp"

// The seam is compiled into every configuration, so no library that only one
// side of it uses may come in through it.
#if defined(MPI_VERSION) || defined(HIP_VERSION) || defined(CBLAS_H)
#error "backend/Backend.hpp must not include MPI, HIP or BLAS headers"
#endif

namespace
{

using altx::ExtractionMethod;
using altx::Laws;
using altx::Real;
using altx::RLK;
using altx::Tensor;
using altx::backend::Backend;
using altx::backend::Extraction;
using altx::backend::LawStore;
using altx::backend::Projection;
using altx::dist::IndexRange;
using altx::io::DataSet;
using Labels = std::vector<std::int32_t>;
using Shape = std::vector<std::size_t>;

// --- Compile-time properties ------------------------------------------------

// Three interfaces, each owned through a pointer to the base.
static_assert(std::is_abstract_v<Backend>);
static_assert(std::is_abstract_v<LawStore>);
static_assert(std::is_abstract_v<Projection>);
static_assert(std::has_virtual_destructor_v<Backend>);
static_assert(std::has_virtual_destructor_v<LawStore>);
static_assert(std::has_virtual_destructor_v<Projection>);

// The handles describe themselves, and asking cannot fail.
static_assert(
    std::is_same_v<decltype(std::declval<const LawStore &>().rlk()), RLK>);
static_assert(
    std::is_same_v<decltype(std::declval<const LawStore &>().channels()),
                   std::size_t>);
static_assert(std::is_same_v<decltype(std::declval<const LawStore &>().count()),
                             std::size_t>);
static_assert(noexcept(std::declval<const LawStore &>().rlk()));
static_assert(noexcept(std::declval<const LawStore &>().channels()));
static_assert(noexcept(std::declval<const LawStore &>().count()));
static_assert(
    std::is_same_v<decltype(std::declval<const Projection &>().channels()),
                   std::size_t>);
static_assert(
    std::is_same_v<decltype(std::declval<const Projection &>().rows()),
                   std::size_t>);
static_assert(
    std::is_same_v<decltype(std::declval<const Projection &>().laws()),
                   std::size_t>);
static_assert(noexcept(std::declval<const Projection &>().channels()));
static_assert(noexcept(std::declval<const Projection &>().rows()));
static_assert(noexcept(std::declval<const Projection &>().laws()));

// Training yields the laws and two counters to report, of the type
// Communicator::allReduceSum() takes.
static_assert(std::is_aggregate_v<Extraction>);
static_assert(
    std::is_same_v<decltype(Extraction::laws), std::unique_ptr<LawStore>>);
static_assert(std::is_same_v<decltype(Extraction::failures), std::uint64_t>);
static_assert(
    std::is_same_v<decltype(Extraction::near_degenerate), std::uint64_t>);

// The three stages, on a const backend.
static_assert(std::is_same_v<
              decltype(std::declval<const Backend &>().extractLaws(
                  std::declval<const DataSet &>(), std::declval<const RLK &>(),
                  std::declval<IndexRange>())),
              Extraction>);
static_assert(
    std::is_same_v<decltype(std::declval<const Backend &>().project(
                       std::declval<const DataSet &>(), std::size_t{0},
                       std::declval<const LawStore &>())),
                   std::unique_ptr<Projection>>);
static_assert(
    std::is_same_v<decltype(std::declval<const Backend &>().extractFeatures(
                       std::declval<const Projection &>(),
                       std::declval<std::span<const std::int32_t>>(),
                       std::declval<std::span<const ExtractionMethod>>())),
                   Tensor<Real>>);

// The transfers.
static_assert(std::is_same_v<decltype(std::declval<const Backend &>().upload(
                                 std::declval<Laws>())),
                             std::unique_ptr<LawStore>>);
static_assert(std::is_same_v<decltype(std::declval<const Backend &>().download(
                                 std::declval<const LawStore &>())),
                             Laws>);
static_assert(std::is_same_v<decltype(std::declval<const Backend &>().download(
                                 std::declval<const Projection &>())),
                             Tensor<Real>>);

// --- A backend written against the interface alone --------------------------

/// @brief Laws kept as the host value they were uploaded as.
class FakeStore final : public LawStore
{
public:
    /// @brief Takes over the laws.
    /// @param laws The laws.
    explicit FakeStore(Laws laws) : my_laws(std::move(laws)) {}
    /// @brief The triplet.
    /// @return The triplet of the laws.
    RLK rlk() const noexcept override { return my_laws.rlk(); }
    /// @brief The number of channels.
    /// @return `m`.
    std::size_t channels() const noexcept override
    {
        return my_laws.channels();
    }
    /// @brief The number of laws.
    /// @return `n_laws`.
    std::size_t count() const noexcept override { return my_laws.count(); }
    /// @brief The laws, for FakeBackend only.
    /// @return The host value.
    const Laws &host() const noexcept { return my_laws; }

private:
    Laws my_laws;  ///< The laws.
};

/// @brief A projection that is only a shape.
class FakeProjection final : public Projection
{
public:
    /// @brief Records the shape.
    /// @param channels The number of channels.
    /// @param rows The number of rows.
    /// @param laws The number of laws.
    FakeProjection(std::size_t channels, std::size_t rows, std::size_t laws)
        : my_channels(channels), my_rows(rows), my_laws(laws)
    {
    }
    /// @brief The number of channels.
    /// @return As given to the constructor.
    std::size_t channels() const noexcept override { return my_channels; }
    /// @brief The number of rows.
    /// @return As given to the constructor.
    std::size_t rows() const noexcept override { return my_rows; }
    /// @brief The number of laws.
    /// @return As given to the constructor.
    std::size_t laws() const noexcept override { return my_laws; }

private:
    std::size_t my_channels;  ///< The number of channels.
    std::size_t my_rows;      ///< The number of rows.
    std::size_t my_laws;      ///< The number of laws.
};

// Polymorphic bases: copying or moving one would slice. The traits are false
// for any abstract class, so they are checked on implementations that declare
// no copy or move themselves.
static_assert(!std::is_copy_constructible_v<FakeProjection>);
static_assert(!std::is_copy_assignable_v<FakeProjection>);
static_assert(!std::is_move_constructible_v<FakeProjection>);
static_assert(!std::is_move_assignable_v<FakeProjection>);
static_assert(!std::is_move_constructible_v<FakeStore>);
static_assert(!std::is_move_assignable_v<FakeStore>);

/// @brief A backend that gets every shape right, computes nothing, and counts
///   the transfers.
///
/// That it compiles is the proof that the interface can be implemented from
/// outside. Its laws are zero vectors, all of class 0.
class FakeBackend final : public Backend
{
public:
    /// @brief Makes one zero law per window of the range.
    /// @param train The training data.
    /// @param rlk The triplet.
    /// @param windows The windows to use.
    /// @return As many laws as there are windows, and no failures.
    Extraction extractLaws(const DataSet &train, const RLK &rlk,
                           IndexRange windows) const override
    {
        const std::size_t l = static_cast<std::size_t>(rlk.l());
        return Extraction{
            std::make_unique<FakeStore>(
                Laws(rlk, Tensor<Real>{train.channels(), l, windows.size()},
                     Labels(windows.size(), 0))),
            0, 0};
    }
    /// @brief Records the shape, with one row per sample.
    /// @param data The data.
    /// @param instance The instance.
    /// @param laws The laws.
    /// @return The shape.
    std::unique_ptr<Projection> project(const DataSet &data,
                                        std::size_t instance,
                                        const LawStore &laws) const override
    {
        return std::make_unique<FakeProjection>(
            data.channels(), static_cast<std::size_t>(data.lengths()[instance]),
            laws.count());
    }
    /// @brief Zero features of the right shape.
    /// @param projection The projection.
    /// @param class_labels The classes.
    /// @param methods The extraction methods.
    /// @return A zero tensor, `(classes, methods, channels)`.
    Tensor<Real> extractFeatures(
        const Projection &projection,
        std::span<const std::int32_t> class_labels,
        std::span<const ExtractionMethod> methods) const override
    {
        return Tensor<Real>{class_labels.size(), methods.size(),
                            projection.channels()};
    }
    /// @brief Takes over the laws, and counts a transfer.
    /// @param laws The laws.
    /// @return The handle.
    std::unique_ptr<LawStore> upload(Laws laws) const override
    {
        my_transfers++;
        return std::make_unique<FakeStore>(std::move(laws));
    }
    /// @brief Copies the laws out, and counts a transfer.
    /// @param laws A handle of this backend.
    /// @return The copy.
    Laws download(const LawStore &laws) const override
    {
        my_transfers++;
        const Laws &host = dynamic_cast<const FakeStore &>(laws).host();
        Tensor<Real> vectors(host.vectors().shape());
        for (std::size_t i = 0; i < vectors.size(); i++)
        {
            vectors.values()[i] = host.vectors().values()[i];
        }
        return Laws(host.rlk(), std::move(vectors),
                    Labels(host.classes().begin(), host.classes().end()));
    }
    /// @brief A zero matrix per channel, and counts a transfer.
    /// @param projection The projection.
    /// @return A zero tensor, `(channels, rows, laws)`.
    Tensor<Real> download(const Projection &projection) const override
    {
        my_transfers++;
        return Tensor<Real>{projection.channels(), projection.rows(),
                            projection.laws()};
    }
    /// @brief The number of transfers so far.
    /// @return The count of upload() and download() calls.
    int transfers() const noexcept { return my_transfers; }

private:
    mutable int my_transfers = 0;  ///< Calls of upload() and download().
};

static_assert(!std::is_copy_constructible_v<FakeBackend>);
static_assert(!std::is_copy_assignable_v<FakeBackend>);
static_assert(!std::is_move_constructible_v<FakeBackend>);
static_assert(!std::is_move_assignable_v<FakeBackend>);

// --- Helpers ----------------------------------------------------------------

/// @brief A data set of two instances, two channels and ten samples, all zero.
/// @return The data set, with classes 0 and 1.
DataSet makeData() { return DataSet(Tensor<Real>{2, 2, 10}, Labels{0, 1}); }

/// @brief The shape of a tensor, comparable with `==`.
/// @param tensor The tensor.
/// @return A copy of its shape.
Shape shapeOf(const Tensor<Real> &tensor)
{
    return Shape(tensor.shape().begin(), tensor.shape().end());
}

/// @brief The features of the first instance, given the laws, as the
///   transform will obtain them: against the interface alone.
/// @param backend Any backend.
/// @param laws Laws that backend handed out.
/// @return The features for two classes and three methods.
Tensor<Real> transformFirst(const Backend &backend, const LawStore &laws)
{
    const DataSet test = makeData();
    const std::vector<ExtractionMethod> methods = {
        ExtractionMethod::parse("mean:0.05"),
        ExtractionMethod::parse("var:0.1"),
        ExtractionMethod::parse("mean_all")};
    const std::unique_ptr<Projection> projection =
        backend.project(test, 0, laws);
    return backend.extractFeatures(*projection, Labels{0, 1}, methods);
}

// --- The pipelines the seam must carry --------------------------------------

/// @brief `altx run`: training to features, with nothing downloaded or
///   uploaded on the way.
TEST(Backend, RunsFromTrainingToFeaturesWithoutATransfer)
{
    const FakeBackend fake;
    const Backend &backend = fake;

    const Extraction trained =
        backend.extractLaws(makeData(), RLK(5, 3, 1), IndexRange{0, 12});
    ASSERT_NE(trained.laws, nullptr);
    EXPECT_EQ(trained.laws->rlk(), RLK(5, 3, 1));
    EXPECT_EQ(trained.laws->count(), 12U);

    const Tensor<Real> features = transformFirst(backend, *trained.laws);
    EXPECT_EQ(shapeOf(features), (Shape{2, 3, 2}));
    EXPECT_EQ(fake.transfers(), 0);
}

/// @brief `altx train`, then `altx transform`: the laws leave one backend as a
///   host value and enter another.
TEST(Backend, CarriesLawsToAnotherBackendThroughTheHost)
{
    const FakeBackend trainer;
    const FakeBackend transformer;

    const Extraction trained =
        trainer.extractLaws(makeData(), RLK(5, 3, 1), IndexRange{0, 12});
    ASSERT_NE(trained.laws, nullptr);
    Laws host = trainer.download(*trained.laws);
    EXPECT_EQ(host.count(), 12U);

    const std::unique_ptr<LawStore> laws = transformer.upload(std::move(host));
    ASSERT_NE(laws, nullptr);
    EXPECT_EQ(laws->channels(), 2U);
    EXPECT_EQ(shapeOf(transformFirst(transformer, *laws)), (Shape{2, 3, 2}));
}

/// @brief `--save-multiplied`: the one use that materialises a projection,
///   channel outermost.
TEST(Backend, DownloadsAProjection)
{
    const FakeBackend fake;
    const Backend &backend = fake;
    const DataSet data = makeData();

    const Extraction trained =
        backend.extractLaws(data, RLK(5, 3, 1), IndexRange{0, 12});
    const std::unique_ptr<Projection> projection =
        backend.project(data, 1, *trained.laws);
    ASSERT_NE(projection, nullptr);
    EXPECT_EQ(shapeOf(backend.download(*projection)),
              (Shape{projection->channels(), projection->rows(),
                     projection->laws()}));
}

/// @brief The counters start at zero when nothing is said about them.
///
/// Without braces on purpose: a `const` object may be declared this way only if
/// every member has a default, so an indeterminate counter does not compile.
TEST(Extraction, CountsNothingByDefault)
{
    const Extraction extraction;
    EXPECT_EQ(extraction.laws, nullptr);
    EXPECT_EQ(extraction.failures, 0U);
    EXPECT_EQ(extraction.near_degenerate, 0U);
}

}  // namespace
