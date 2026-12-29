#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/Laws.hpp"
#include "core/Parameters.hpp"
#include "core/RLK.hpp"
#include "core/Real.hpp"
#include "core/Tensor.hpp"
#include "dist/Communicator.hpp"
#include "io/DataSet.hpp"

namespace altx
{
namespace backend
{
class LawStore
{
public:
    virtual RLK rlk() const noexcept = 0;
    virtual std::size_t channels() const noexcept = 0;
    virtual std::size_t count() const noexcept = 0;
    virtual ~LawStore() = default;
};

class Projection
{
public:
    virtual std::size_t channels() const noexcept = 0;
    virtual std::size_t rows() const noexcept = 0;
    virtual std::size_t laws() const noexcept = 0;
    virtual ~Projection() = default;
};

struct Extraction
{
    std::unique_ptr<LawStore> laws;
    std::uint64_t failures;
    std::uint64_t near_degenerate;
};

class Backend
{
public:
    Backend() = default;
    virtual Extraction extractLaws(const io::DataSet &train, const RLK &rlk,
                                   dist::IndexRange windows) const = 0;
    virtual std::unique_ptr<Projection> project(const io::DataSet &data,
                                                std::size_t instance,
                                                const LawStore &laws) const = 0;
    virtual Tensor<Real> extractFeatures(
        const Projection &, std::span<const std::int32_t> class_labels,
        std::span<const ExtractionMethod> methods) const = 0;
    virtual std::unique_ptr<LawStore> upload(Laws laws) const = 0;
    virtual Laws download(const LawStore &) const = 0;
    virtual Tensor<Real> download(const Projection &) const = 0;
    virtual ~Backend() = default;
};

}  // namespace backend
}  // namespace altx
