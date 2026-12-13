#pragma once

#include "models/qwen4/ple/parameters.h"
#include "core/nf4.h"
#include "core/q8_g32.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4::ple {

// One encoded table row to K BF16 words. NF4 rows require their shard's LUT; Q8 rows take none.
// Checked decoding rejects invalid scale words before writing.
inline void decode_table_row(RowGeometry row, std::span<const std::byte> encoded,
                             const Nf4Bf16Lut* lut, std::span<std::uint16_t> output) {
    if (row.encoding == RowEncoding::Q8G32) return decode_q8_g32_row(encoded, output);
    if (!lut) throw std::invalid_argument("NF4 PLE row requires its shard LUT");
    decode_nf4_row(encoded, *lut, output);
}

// Caller validated geometry and scale words (row_scales_valid) before publishing the bytes.
inline void decode_table_row_validated(RowGeometry row, std::span<const std::byte> encoded,
                                       const Nf4Bf16Lut* lut, std::span<std::uint16_t> output) {
    if (row.encoding == RowEncoding::Q8G32) return decode_q8_g32_row_validated(encoded, output);
    decode_nf4_row_validated(encoded, *lut, output);
}

[[nodiscard]] inline bool row_scales_valid(RowGeometry row,
                                           std::span<const std::byte> encoded) noexcept {
    if (encoded.size() < row.bytes()) return false;
    if (row.encoding == RowEncoding::Q8G32) return q8_g32_scales_finite(encoded, row.elements);
    const auto scales = encoded.subspan(row.elements / 2, row.elements / 16);
    return std::none_of(scales.begin(), scales.end(),
                        [](std::byte s) { return s >= std::byte{127}; });
}

} // namespace ninfer::models::qwen4::ple
