#pragma once

#include "artifact/schema.h"
#include "core/weight_view.h"

#include <array>
#include <span>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::qwen4::ple {

enum class Placement { Disk, Device, Host };

inline constexpr std::uint32_t kHeads          = 16;
inline constexpr std::uint32_t kMaxRowElements = 160;

// Encoded table rows. Nf4G16: K/2 NF4 code bytes and K/16 E4M3FN scales divided by a per-shard
// divisor (row_paged_g16_4k_v1). Q8G32: K int8 codes and K/32 binary16 scales
// (row_paged_g32_4k_v1). Both pack whole rows into 4 KiB pages.
enum class RowEncoding : std::uint8_t { Nf4G16, Q8G32 };

[[nodiscard]] constexpr std::size_t encoded_row_bytes(RowEncoding encoding,
                                                      std::uint32_t elements) noexcept {
    return encoding == RowEncoding::Q8G32 ? elements + elements / 16 : elements * 9 / 16;
}

inline constexpr std::size_t kMaxRowBytes = encoded_row_bytes(RowEncoding::Q8G32, kMaxRowElements);

struct RowGeometry {
    std::uint32_t elements = 0;
    RowEncoding encoding   = RowEncoding::Nf4G16;

    [[nodiscard]] bool supported() const noexcept { return elements == 128 || elements == 160; }

    [[nodiscard]] std::size_t bytes() const noexcept { return encoded_row_bytes(encoding, elements); }

    [[nodiscard]] std::uint32_t embedding_elements() const noexcept { return kHeads * elements; }

    [[nodiscard]] std::size_t embedding_bytes() const noexcept {
        return embedding_elements() * sizeof(std::uint16_t);
    }
};

struct HashGeometry {
    std::uint32_t ngram_size, heads_per_ngram;
};

struct HashControls {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, kHeads> vocab_sizes;
    std::array<std::int64_t, kHeads> offsets;
};

struct TableShard {
    artifact::ObjectHandle object;
    WeightGeometry geometry;
    std::uint64_t row_end;
    float divisor; // NF4 shards only; Q8 shards carry no matrix scale and store 1.
};

// Immutable lookup parameters in binding order. Representation and logical rows do not
// prescribe residency. Object handles belong to the Reader used to load these parameters.
struct LookupParameters {
    HashControls hash;
    std::vector<TableShard> shards;
    std::uint64_t rows;
    RowGeometry row;

    [[nodiscard]] std::size_t shard_index(std::uint32_t global_row) const;
};

// Parses controls and reads divisors, without materializing table rows or opening I/O backing.
// The supported representations are complete NF4_G16_E4M3FN/RowPagedG16_4K or
// Q8_G32_FP16/RowPagedG32_4K shards with a common encoding and a common width of 128 or 160.
[[nodiscard]] LookupParameters load_lookup_parameters(const artifact::Reader&,
                                                      const artifact::Binding& table,
                                                      std::span<const std::byte> controls,
                                                      HashGeometry);

} // namespace ninfer::models::qwen4::ple
