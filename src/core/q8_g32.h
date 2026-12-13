#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer {

// Paged Q8_G32_FP16 rows (row_paged_g32_4k_v1): K signed two's-complement code bytes followed
// by K/32 little-endian binary16 scale words, K + K/16 bytes in total. Element i decodes to
// BF16 RNE(code[i] * scale[i / 32]); the product is exact in binary32, so the only rounding is
// the final BF16 conversion. Signed zero is preserved. Valid scales are finite binary16 words.

[[nodiscard]] constexpr std::size_t q8_g32_row_bytes(std::size_t k) noexcept { return k + k / 16; }

// Rejects invalid geometry or non-finite scales before writing. K is positive, divisible by 32,
// and the encoded row fits 4096 B. Input and output are disjoint Host ranges.
void decode_q8_g32_row(std::span<const std::byte> encoded, std::span<std::uint16_t> output);

// Caller has validated row geometry and all scale words before publishing immutable storage.
void decode_q8_g32_row_validated(std::span<const std::byte> encoded,
                                 std::span<std::uint16_t> output);

// True when every scale word of one encoded row of width K is a finite binary16 value.
[[nodiscard]] bool q8_g32_scales_finite(std::span<const std::byte> encoded,
                                        std::size_t k) noexcept;

} // namespace ninfer
