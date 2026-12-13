#include "core/q8_g32.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool value, const char* what) {
    if (!value) throw std::runtime_error(std::string("Q8 G32 test failed: ") + what);
}

template <class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid Q8 G32 input accepted");
}

double binary16_value(std::uint16_t word) {
    const int exponent = (word >> 10) & 0x1f;
    const int mantissa = word & 0x3ff;
    const double magnitude =
        exponent ? std::ldexp(1024 + mantissa, exponent - 25) : std::ldexp(mantissa, -24);
    return (word & 0x8000) ? -magnitude : magnitude;
}

// Independent nearest-even BF16 selection by exact binary64 distance comparison.
std::uint16_t reference_bf16(double value) {
    const auto f = static_cast<float>(value);
    require(double(f) == value, "binary32 product is exact");
    const auto bits = std::bit_cast<std::uint32_t>(f);
    const auto low  = static_cast<std::uint16_t>(bits >> 16);
    if (!(bits & 0xffff)) return low;
    const auto high      = static_cast<std::uint16_t>(low + 1);
    const auto as_double = [](std::uint16_t w) {
        return double(std::bit_cast<float>(std::uint32_t(w) << 16));
    };
    const auto a = std::fabs(value - as_double(low)), b = std::fabs(value - as_double(high));
    if (a < b) return low;
    if (b < a) return high;
    return (low & 1) ? high : low;
}

void exhaustive_words() {
    // Every finite binary16 scale against every int8 code, eight scales per 256-wide row.
    constexpr std::size_t k = 256, groups = k / 32;
    std::vector<std::byte> row(ninfer::q8_g32_row_bytes(k));
    std::vector<std::uint16_t> out(k);
    std::uint32_t next = 0;
    std::size_t checked = 0;
    for (unsigned phase = 0; phase < 8; ++phase) {
        for (std::uint32_t start = 0; start < 0x10000; start += groups) {
            std::uint16_t scales[groups];
            for (std::size_t g = 0; g < groups; ++g) {
                auto word = static_cast<std::uint16_t>((start + g) & 0xffff);
                if ((word & 0x7c00) == 0x7c00) word = 0x3c00; // Replace non-finite with 1.0.
                scales[g] = word;
                row[k + 2 * g]     = std::byte(word & 0xff);
                row[k + 2 * g + 1] = std::byte(word >> 8);
            }
            for (std::size_t i = 0; i < k; ++i) row[i] = std::byte((i + phase * 32 + next) & 0xff);
            ++next;
            ninfer::decode_q8_g32_row(row, out);
            for (std::size_t i = 0; i < k; ++i) {
                const auto code  = static_cast<std::int8_t>(row[i]);
                const auto value = double(code) * binary16_value(scales[i / 32]);
                auto expected    = reference_bf16(value);
                if (value == 0) expected = std::signbit(value) ? 0x8000 : 0;
                require(out[i] == expected, "decoded word");
                ++checked;
            }
        }
    }
    require(checked >= 8ULL * 65536 * 32, "coverage");
}

void rejects_invalid() {
    std::vector<std::byte> row(ninfer::q8_g32_row_bytes(128));
    std::vector<std::uint16_t> out(128);
    row[128 + 1] = std::byte(0x7c); // +inf scale in the first group
    rejects([&] { ninfer::decode_q8_g32_row(row, out); });
    row[128 + 1] = std::byte(0x7e); // NaN
    rejects([&] { ninfer::decode_q8_g32_row(row, out); });
    row[128 + 1] = std::byte(0x3c);
    ninfer::decode_q8_g32_row(row, out);
    std::vector<std::uint16_t> wrong(96 + 16);
    rejects([&] { ninfer::decode_q8_g32_row(row, wrong); });
    rejects([&] { ninfer::decode_q8_g32_row(std::span(row).first(row.size() - 1), out); });
    require(ninfer::q8_g32_scales_finite(row, 128), "finite scales");
    require(ninfer::q8_g32_row_bytes(128) == 136 && ninfer::q8_g32_row_bytes(160) == 170,
            "row bytes");
}
} // namespace

int main() {
    try {
        exhaustive_words();
        rejects_invalid();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
