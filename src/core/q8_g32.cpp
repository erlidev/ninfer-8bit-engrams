#include "core/q8_g32.h"

#include <bit>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace ninfer {
namespace {

std::uint16_t scale_word(const std::uint8_t* row, std::size_t k, std::size_t group) {
    const auto* p = row + k + 2 * group;
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

float binary16(std::uint16_t word) {
    const std::uint32_t sign     = std::uint32_t(word & 0x8000) << 16;
    const std::uint32_t exponent = (word >> 10) & 0x1f;
    std::uint32_t mantissa       = word & 0x3ff;
    if (exponent == 0) {
        // Subnormal or zero: mantissa * 2^-24 is exact in binary32.
        const float magnitude = float(mantissa) * 0x1p-24f;
        return std::bit_cast<float>(std::bit_cast<std::uint32_t>(magnitude) | sign);
    }
    // Finite normal; callers reject exponent 31 before decoding.
    return std::bit_cast<float>(sign | ((exponent + 112) << 23) | (mantissa << 13));
}

std::uint16_t bf16_rne(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

void decode_scalar(const std::uint8_t* row, std::size_t k, std::uint16_t* output) {
    for (std::size_t group = 0; group < k / 32; ++group) {
        const auto scale = binary16(scale_word(row, k, group));
        for (std::size_t j = 0; j < 32; ++j) {
            const auto code             = static_cast<std::int8_t>(row[group * 32 + j]);
            output[group * 32 + j]      = bf16_rne(float(code) * scale);
        }
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2,f16c"))) void decode_avx2(const std::uint8_t* row, std::size_t k,
                                                      std::uint16_t* output) {
    const auto bias = _mm256_set1_epi32(0x7fff);
    const auto one  = _mm256_set1_epi32(1);
    for (std::size_t group = 0; group < k / 32; ++group) {
        const auto scale = _mm256_cvtph_ps(_mm_set1_epi16(std::int16_t(scale_word(row, k, group))));
        __m256i words[4];
        for (std::size_t q = 0; q < 4; ++q) {
            const auto codes = _mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + group * 32 + q * 8)));
            const auto bits  = _mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(codes), scale));
            const auto lsb   = _mm256_and_si256(_mm256_srli_epi32(bits, 16), one);
            words[q] = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(bits, bias), lsb), 16);
        }
        // packus interleaves 128-bit lanes; restore element order before storing.
        const auto lo = _mm256_permute4x64_epi64(_mm256_packus_epi32(words[0], words[1]), 0xd8);
        const auto hi = _mm256_permute4x64_epi64(_mm256_packus_epi32(words[2], words[3]), 0xd8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + group * 32), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + group * 32 + 16), hi);
    }
}
#endif

} // namespace

bool q8_g32_scales_finite(std::span<const std::byte> encoded, std::size_t k) noexcept {
    if (encoded.size() < q8_g32_row_bytes(k)) return false;
    const auto* row = reinterpret_cast<const std::uint8_t*>(encoded.data());
    for (std::size_t group = 0; group < k / 32; ++group)
        if ((scale_word(row, k, group) & 0x7c00) == 0x7c00) return false;
    return true;
}

void decode_q8_g32_row(std::span<const std::byte> encoded, std::span<std::uint16_t> output) {
    const auto k = output.size();
    if (!k || k % 32 || q8_g32_row_bytes(k) > 4096 || encoded.size() != q8_g32_row_bytes(k))
        throw std::invalid_argument("invalid Q8 G32 row geometry");
    if (!q8_g32_scales_finite(encoded, k))
        throw std::invalid_argument("invalid Q8 G32 scale word");
    decode_q8_g32_row_validated(encoded, output);
}

void decode_q8_g32_row_validated(std::span<const std::byte> encoded,
                                 std::span<std::uint16_t> output) {
    const auto* row = reinterpret_cast<const std::uint8_t*>(encoded.data());
    const auto k    = output.size();
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
        decode_avx2(row, k, output.data());
        return;
    }
#endif
    decode_scalar(row, k, output.data());
}

} // namespace ninfer
