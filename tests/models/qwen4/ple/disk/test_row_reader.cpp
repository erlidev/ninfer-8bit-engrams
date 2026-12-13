#include "models/qwen4/ple/disk/row_reader.h"
#include "models/qwen4/ple/host/table.h"
#include "artifact/reader.h"

#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// Drives the Disk RowReader through overlapping windows with duplicate rows, cancellation and a
// small raw-row cache, and requires every BF16 word to equal the Host table's decode.
namespace {
using namespace ninfer;
using namespace ninfer::models::qwen4::ple;

void require(bool value, const char* what) {
    if (!value) throw std::runtime_error(std::string("PLE RowReader test failed: ") + what);
}

void run(const char* path, std::size_t cache_bytes) {
    artifact::Reader reader(path);
    const auto& binding = reader.directory().bindings.at("text/layers/1/ple/table");
    auto params         = load_lookup_parameters(
        reader, binding,
        reader.read_object(reader.directory().component("text").resources.at("ple_hash_controls")),
        {3, 8});
    host::Table resident(reader, params);
    disk::Table table(reader, params);
    constexpr std::uint32_t owners = 2, per_owner = 384, depth = 16;
    disk::RowReader rows(table, owners, per_owner, depth, cache_bytes);
    require(rows.memory_bytes() ==
                disk::RowReader::memory_bytes(table.geometry(), owners, per_owner, depth,
                                              cache_bytes),
            "planned memory");
    const auto width = params.row.elements;
    std::vector<std::vector<std::uint16_t>> outputs(owners,
                                                    std::vector<std::uint16_t>(per_owner * width));
    std::vector<std::vector<std::uint32_t>> requested(owners);
    std::vector<std::uint16_t> expected(width);
    std::mt19937_64 random(7);
    // A skewed distribution produces both cache hits and in-window duplicates.
    const auto pick = [&] {
        const auto r = random();
        return static_cast<std::uint32_t>((r & 3) ? (r >> 8) % std::min<std::uint64_t>(params.rows, 97)
                                                  : (r >> 8) % params.rows);
    };
    const auto finish = [&](std::uint32_t owner, std::uint32_t valid) {
        while (!rows.drained(owner)) {
            rows.pump();
            if (!rows.runnable() && !rows.drained(owner)) rows.wait();
        }
        if (auto error = rows.error(owner)) std::rethrow_exception(error);
        for (std::uint32_t d = 0; d < valid; ++d) {
            resident.decode_row(requested[owner][d], expected);
            require(std::equal(expected.begin(), expected.end(),
                               outputs[owner].begin() + std::size_t(d) * width),
                    "Disk and Host BF16 words differ");
        }
        rows.release(owner);
        requested[owner].clear();
    };
    for (std::uint32_t window = 0; window < 64; ++window) {
        const auto owner = window % owners;
        rows.begin(owner, outputs[owner], window % 3 == 0);
        for (std::uint32_t d = 0; d < per_owner; ++d) {
            requested[owner].push_back(pick());
            rows.request(owner, d, requested[owner].back());
        }
        // Cancel a tail now and then; only the remaining prefix is compared.
        const std::uint32_t valid = window % 5 == 4 ? per_owner / 2 : per_owner;
        if (valid != per_owner) rows.cancel(owner, valid, per_owner);
        if (window % 4 == 1) rows.prioritize(owner);
        // Keep the other owner in flight to exercise sharing across live windows.
        if (window) finish(owner ^ 1, (window - 1) % 5 == 4 ? per_owner / 2 : per_owner);
        if (window == 63) finish(owner, valid);
    }
    const auto s = rows.stats();
    require(s.rows == 64ULL * per_owner, "row demands");
    require(cache_bytes == 0 ? s.cache_hits == 0 : s.cache_hits > 0, "cache hits");
    std::cout << "PLE RowReader " << (params.row.encoding == RowEncoding::Q8G32 ? "Q8" : "NF4")
              << " width " << width << " cache " << cache_bytes << ": rows " << s.rows
              << " hits " << s.cache_hits << " shared " << s.shared_rows << " reads " << s.reads
              << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        run(argv[1], std::strtoull(argv[2], nullptr, 10));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
