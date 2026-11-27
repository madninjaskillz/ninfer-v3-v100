// Pieces of stored objects (artifact/selection.h), the weights a tensor-parallel rank uploads. The
// oracle is exact: the piece's bytes, gathered by the runs from a stored object whose every byte
// names its row and column unit, must be exactly the selected units in row-major order, and the
// piece's geometry must be what a stored object of the piece's shape would have.

#include "artifact/selection.h"

#include "artifact/schema.h"
#include "core/weight.h"
#include "core/weight_view.h"

#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

WeightGeometry stored(QType format, QuantLayout layout, std::vector<std::uint64_t> shape) {
    return weight_geometry(format, layout, std::span<const std::uint64_t>(shape));
}

// Gathers the piece through `runs` from a stored object whose unit (u, row) holds the bytes
// `row * 100000 + u` in a fixed pattern, then checks each piece unit against its source.
void check_gather(const WeightGeometry& whole, const ObjectSelection& selection,
                  std::uint64_t rows, std::uint64_t units, std::uint64_t unit_bytes,
                  std::uint64_t column_unit) {
    std::vector<std::uint32_t> source(rows * units * unit_bytes);
    for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t u = 0; u < units; ++u) {
            for (std::uint64_t b = 0; b < unit_bytes; ++b) {
                source[(r * units + u) * unit_bytes + b] =
                    static_cast<std::uint32_t>((r * 100000 + u) * 64 + b);
            }
        }
    }
    const auto piece = selected_geometry(whole, selection);
    std::uint64_t picked_units = 0;
    for (const auto& [begin, end] : selection.columns) { picked_units += (end - begin) / column_unit; }
    const std::uint64_t piece_rows = selection.row_end - selection.row_begin;
    std::vector<std::uint32_t> got(piece_rows * picked_units * unit_bytes, 0xffffffffU);
    std::uint64_t covered = 0;
    for (const auto& run : selected_runs(whole, selection)) {
        require(run.source % sizeof(std::uint32_t) == 0 && run.bytes % sizeof(std::uint32_t) == 0,
                "runs stay on the test's 4-byte cells");
        for (std::uint64_t i = 0; i < run.bytes / 4; ++i) {
            got[run.destination / 4 + i] = source[run.source / 4 + i];
        }
        covered += run.bytes;
    }
    require(covered == got.size() * 4, "the runs cover the piece exactly once");
    for (std::uint64_t r = 0; r < piece_rows; ++r) {
        std::uint64_t unit = 0;
        for (const auto& [begin, end] : selection.columns) {
            for (std::uint64_t u = begin / column_unit; u < end / column_unit; ++u, ++unit) {
                for (std::uint64_t b = 0; b < unit_bytes; ++b) {
                    const std::uint64_t at = (r * picked_units + unit) * unit_bytes + b;
                    require(got[at] == source[((selection.row_begin + r) * units + u) * unit_bytes + b],
                            "a piece unit holds its source unit");
                }
            }
        }
    }
    require(piece.bytes == got.size() * 4, "the piece geometry counts the gathered bytes");
}

void contiguous_matrix() {
    // FP32 [6, 8]: one unit is one column of four bytes, cut as a cell of the gather.
    const auto whole = stored(QType::FP32, QuantLayout::Contiguous, {6, 8});
    const ObjectSelection rows_only{.row_begin = 2, .row_end = 5, .columns = {{0, 8}}};
    check_gather(whole, rows_only, 6, 8, 1, 1);
    require(selected_runs(whole, rows_only).size() == 1, "whole rows gather in one run");
    const ObjectSelection columns{.row_begin = 0, .row_end = 6, .columns = {{1, 3}, {5, 8}}};
    check_gather(whole, columns, 6, 8, 1, 1);
    const auto piece = selected_geometry(whole, columns);
    require(piece.shape == std::vector<std::uint64_t>({6, 5}), "a column piece keeps the rows");
}

void vector_object() {
    const auto whole = stored(QType::FP32, QuantLayout::Contiguous, {12});
    const ObjectSelection part{.row_begin = 0, .row_end = 1, .columns = {{4, 8}}};
    check_gather(whole, part, 1, 12, 1, 1);
    require(selected_geometry(whole, part).shape == std::vector<std::uint64_t>({4}),
            "a vector piece is a vector");
}

void ggml_blocks() {
    // Q8_0 [4, 256]: blocks of 32 values in 34 bytes; the test cells are bytes / 2 wide, so the
    // gather check runs on 2-byte multiples via a Q8_0 row of 8 blocks = 272 bytes = 68 cells.
    const auto whole = stored(QType::GGML_Q8_0, QuantLayout::GgmlBlocks, {4, 256});
    require(whole.code_bytes_per_row == 272, "a Q8_0 row of 256 values is 272 bytes");
    const ObjectSelection blocks{.row_begin = 1, .row_end = 3, .columns = {{32, 96}, {192, 256}}};
    const auto runs = selected_runs(whole, blocks);
    require(runs.size() == 4, "two rows of two column ranges");
    require(runs[0].source == 272 + 34 && runs[0].bytes == 68 && runs[0].destination == 0,
            "the first run starts at row 1, block 1");
    require(runs[1].source == 272 + 6 * 34 && runs[1].bytes == 68 && runs[1].destination == 68,
            "the second range follows the first");
    require(runs[2].source == 2 * 272 + 34 && runs[2].destination == 136, "row 2 follows row 1");
    const auto piece = selected_geometry(whole, blocks);
    require(piece.shape == std::vector<std::uint64_t>({2, 128}) && piece.bytes == 2 * 136,
            "the piece is a Q8_0 [2, 128]");
    bool refused = false;
    try {
        (void)selected_runs(whole, {.row_begin = 0, .row_end = 1, .columns = {{16, 64}}});
    } catch (const ArtifactError&) { refused = true; }
    require(refused, "a column bound inside a block is refused");
}

// The byte image of a piece gathered by `runs` from `source`, with every destination byte written
// exactly once inside the piece.
std::vector<std::uint8_t> gather(const WeightGeometry& piece, const std::vector<SelectedRun>& runs,
                                 const std::vector<std::uint8_t>& source) {
    std::vector<std::uint8_t> out(piece.bytes, 0);
    std::vector<bool> written(piece.bytes, false);
    for (const auto& run : runs) {
        require(run.source + run.bytes <= source.size(), "a run reads inside the stored object");
        require(run.destination + run.bytes <= piece.bytes, "a run writes inside the piece");
        for (std::uint64_t i = 0; i < run.bytes; ++i) {
            require(!written[run.destination + i], "no piece byte is written twice");
            written[run.destination + i] = true;
            out[run.destination + i]     = source[run.source + i];
        }
    }
    return out;
}

std::vector<std::uint8_t> pattern(std::uint64_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    for (std::uint64_t i = 0; i < bytes; ++i) {
        out[i] = static_cast<std::uint8_t>((i * 131 + (i >> 8) * 7 + (i >> 16)) & 0xff);
    }
    return out;
}

// A fused projection's share: several row ranges of a row-scaled FP8 matrix, stacked, each row with
// its own BF16 scale.
void row_scaled_fp8_ranges() {
    const auto whole = stored(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, {64, 256});
    ObjectSelection selection;
    selection.row_ranges = {{8, 16}, {40, 44}};
    selection.columns    = {{0, 256}};
    const auto piece     = selected_geometry(whole, selection);
    require(piece.shape == std::vector<std::uint64_t>({12, 256}), "the ranges stack their rows");
    const auto source = pattern(whole.bytes);
    const auto got    = gather(piece, selected_runs(whole, selection), source);
    std::uint64_t row = 0;
    for (const auto& [begin, end] : selection.row_ranges) {
        for (std::uint64_t r = begin; r < end; ++r, ++row) {
            for (std::uint64_t c = 0; c < 256; ++c) {
                require(got[row * 256 + c] == source[r * 256 + c], "an FP8 code moved wrong");
            }
            for (std::uint64_t b = 0; b < 2; ++b) {
                require(got[piece.scale_offset + row * 2 + b] ==
                            source[whole.scale_offset + r * 2 + b],
                        "a row kept another row's scale");
            }
        }
    }
    // Its K share: whole rows of columns, each row its own scale.
    ObjectSelection columns;
    columns.row_begin = 0;
    columns.row_end   = 64;
    columns.columns   = {{128, 256}};
    const auto half   = selected_geometry(whole, columns);
    const auto cut    = gather(half, selected_runs(whole, columns), source);
    for (std::uint64_t r = 0; r < 64; ++r) {
        for (std::uint64_t c = 0; c < 128; ++c) {
            require(cut[r * 128 + c] == source[r * 256 + 128 + c], "an FP8 column share moved wrong");
        }
        require(cut[half.scale_offset + r * 2] == source[whole.scale_offset + r * 2],
                "a column share lost its row scale");
    }
}

// NVFP4 with 512-byte scale tiles of 128 rows by 64 columns, row tiles major: a row-range share keeps
// whole tile rows, a column share whole tiles, and both the tensor's global divisor.
void block_scaled_nvfp4_ranges() {
    const auto whole = stored(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, {512, 512});
    const std::uint64_t tiles = 512 / 64;
    const auto source         = pattern(whole.bytes);
    ObjectSelection selection;
    selection.row_ranges = {{128, 256}, {384, 512}};
    selection.columns    = {{0, 512}};
    const auto piece     = selected_geometry(whole, selection);
    const auto got       = gather(piece, selected_runs(whole, selection), source);
    std::uint64_t row = 0;
    for (const auto& [begin, end] : selection.row_ranges) {
        for (std::uint64_t r = begin; r < end; ++r, ++row) {
            for (std::uint64_t b = 0; b < 256; ++b) {
                require(got[row * 256 + b] == source[r * 256 + b], "an NVFP4 code row moved wrong");
            }
        }
    }
    for (std::uint64_t t = 0; t < 2 * tiles * 512; ++t) {
        const std::uint64_t tile_row = t / (tiles * 512) == 0 ? 1 : 3;
        require(got[piece.scale_offset + t] ==
                    source[whole.scale_offset + tile_row * tiles * 512 + t % (tiles * 512)],
                "a scale tile row moved wrong");
    }
    for (std::uint64_t b = 0; b < 4; ++b) {
        require(got[piece.divisor_offset + b] == source[whole.divisor_offset + b],
                "the piece lost the global divisor");
    }
    ObjectSelection columns;
    columns.row_begin = 0;
    columns.row_end   = 512;
    columns.columns   = {{192, 384}};
    const auto cut_geometry = selected_geometry(whole, columns);
    const auto cut          = gather(cut_geometry, selected_runs(whole, columns), source);
    for (std::uint64_t r = 0; r < 512; ++r) {
        for (std::uint64_t b = 0; b < 96; ++b) {
            require(cut[r * 96 + b] == source[r * 256 + 96 + b], "an NVFP4 column share moved wrong");
        }
    }
    for (std::uint64_t tile_row = 0; tile_row < 4; ++tile_row) {
        for (std::uint64_t t = 0; t < 3 * 512; ++t) {
            require(cut[cut_geometry.scale_offset + tile_row * 3 * 512 + t] ==
                        source[whole.scale_offset + (tile_row * tiles + 3) * 512 + t],
                    "a column share's scale tiles moved wrong");
        }
    }
}

void refusals() {
    const auto whole = stored(QType::FP32, QuantLayout::Contiguous, {6, 8});
    const ObjectSelection bad[] = {
        {.row_begin = 3, .row_end = 3, .columns = {{0, 8}}},
        {.row_begin = 0, .row_end = 7, .columns = {{0, 8}}},
        {.row_begin = 0, .row_end = 2, .columns = {}},
        {.row_begin = 0, .row_end = 2, .columns = {{4, 6}, {2, 3}}},
        {.row_begin = 0, .row_end = 2, .columns = {{0, 9}}},
    };
    for (const auto& selection : bad) {
        bool refused = false;
        try {
            (void)selected_geometry(whole, selection);
        } catch (const ArtifactError&) { refused = true; }
        require(refused, "an empty, outside or unordered selection is refused");
    }
    // Only an INT32 vector's values can be rebased.
    const auto indices = stored(QType::INT32, QuantLayout::Contiguous, {16});
    const ObjectSelection rebased{.row_begin = 0, .row_end = 1, .columns = {{4, 8}}, .rebase = 4};
    require(selected_geometry(indices, rebased).shape == std::vector<std::uint64_t>({4}),
            "an INT32 vector piece can be rebased");
    bool refused = false;
    try {
        (void)selected_geometry(stored(QType::FP32, QuantLayout::Contiguous, {16}), rebased);
    } catch (const ArtifactError&) { refused = true; }
    require(refused, "a rebased FP32 piece is refused");
}

} // namespace

int main() {
    try {
        contiguous_matrix();
        vector_object();
        ggml_blocks();
        row_scaled_fp8_ranges();
        block_scaled_nvfp4_ranges();
        refusals();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "OK artifact selection\n";
    return 0;
}
