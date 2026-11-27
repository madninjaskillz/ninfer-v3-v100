#include "artifact/selection.h"

#include "artifact/schema.h"

namespace ninfer::artifact {
namespace {

using Range = std::pair<std::uint64_t, std::uint64_t>;

// The selected rows as ranges, in destination order.
std::vector<Range> row_ranges(const ObjectSelection& selection) {
    if (!selection.row_ranges.empty()) { return selection.row_ranges; }
    return {{selection.row_begin, selection.row_end}};
}

std::uint64_t total(const std::vector<Range>& ranges) {
    std::uint64_t count = 0;
    for (const auto& [begin, end] : ranges) {
        count = checked_add(count, end - begin, "selection size");
    }
    return count;
}

// A stored object as rows of bytes: a vector is one row. `row_unit` and `column_unit` are the
// smallest pieces a selection may cut.
struct RowBytes {
    std::uint64_t rows        = 0;
    std::uint64_t columns     = 0;
    std::uint64_t row_bytes   = 0;
    std::uint64_t row_unit    = 1;
    std::uint64_t column_unit = 1;
};

RowBytes row_bytes(const WeightGeometry& stored) {
    if (stored.shape.empty() || stored.shape.size() > 2) {
        throw ArtifactError("a selection needs a vector or a matrix");
    }
    RowBytes out;
    out.rows    = stored.shape.size() == 1 ? 1 : stored.shape[0];
    out.columns = stored.shape.back();
    if (stored.layout == QuantLayout::Contiguous) {
        out.row_bytes = stored.shape.size() == 1 ? stored.bytes : stored.code_bytes_per_row;
    } else if (stored.layout == QuantLayout::GgmlBlocks) {
        out.row_bytes   = stored.code_bytes_per_row;
        out.column_unit = stored.group_size;
    } else if (stored.layout == QuantLayout::RowScale && stored.shape.size() == 2) {
        out.row_bytes = stored.code_bytes_per_row;
    } else if (stored.layout == QuantLayout::BlockScaleK16M128x4 && stored.shape.size() == 2) {
        out.row_bytes   = stored.code_bytes_per_row;
        out.row_unit    = 128;
        out.column_unit = 64;
    } else {
        throw ArtifactError("a selection cuts only contiguous matrices, ggml blocks, row-scaled "
                            "FP8 and block-scaled NVFP4 matrices");
    }
    if (out.rows == 0 || out.columns == 0 || out.columns % out.column_unit != 0 ||
        out.row_bytes % (out.columns / out.column_unit) != 0) {
        throw ArtifactError("a selection needs whole runs of bytes per column unit");
    }
    return out;
}

void check(const RowBytes& stored, const ObjectSelection& selection) {
    for (const auto& [begin, end] : row_ranges(selection)) {
        if (begin >= end || end > stored.rows) {
            throw ArtifactError("a selection names no rows or rows outside the object");
        }
        if (begin % stored.row_unit != 0 || end % stored.row_unit != 0) {
            throw ArtifactError("selection rows must fall on whole scale tiles");
        }
    }
    if (selection.columns.empty()) { throw ArtifactError("a selection names no columns"); }
    std::uint64_t previous_end = 0;
    for (const auto& [begin, end] : selection.columns) {
        if (begin >= end || end > stored.columns || begin < previous_end) {
            throw ArtifactError("selection columns must be ordered, disjoint and inside the object");
        }
        if (begin % stored.column_unit != 0 || end % stored.column_unit != 0) {
            throw ArtifactError("selection columns must fall on whole blocks");
        }
        previous_end = end;
    }
}

} // namespace

WeightGeometry selected_geometry(const WeightGeometry& stored, const ObjectSelection& selection) {
    const RowBytes layout = row_bytes(stored);
    check(layout, selection);
    if (selection.rebase != 0 &&
        (stored.format != QType::INT32 || stored.layout != QuantLayout::Contiguous ||
         stored.shape.size() != 1)) {
        throw ArtifactError("only a piece of an INT32 vector is rebased");
    }
    const std::uint64_t columns = total(selection.columns);
    if (stored.shape.size() == 1) {
        const std::uint64_t shape[] = {columns};
        return weight_geometry(stored.format, stored.layout, shape);
    }
    const std::uint64_t shape[] = {total(row_ranges(selection)), columns};
    return weight_geometry(stored.format, stored.layout, shape);
}

std::vector<SelectedRun> selected_runs(const WeightGeometry& stored,
                                       const ObjectSelection& selection) {
    const RowBytes layout        = row_bytes(stored);
    const WeightGeometry piece   = selected_geometry(stored, selection);
    const std::uint64_t unit_bytes = layout.row_bytes / (layout.columns / layout.column_unit);
    const auto column_bytes        = [&](std::uint64_t column) {
        return checked_mul(column / layout.column_unit, unit_bytes, "selection column bytes");
    };
    const bool whole_rows = selection.columns.size() == 1 && selection.columns.front().first == 0 &&
                            selection.columns.front().second == layout.columns;
    const std::uint64_t destination_row = column_bytes(total(selection.columns));
    const auto rows_selected            = row_ranges(selection);
    std::vector<SelectedRun> out;
    // The code plane: the whole object for an unscaled layout.
    std::uint64_t first = 0; // the first destination row of the current range
    for (const auto& [row_begin, row_end] : rows_selected) {
        const std::uint64_t rows = row_end - row_begin;
        if (whole_rows) {
            out.push_back({.source      = checked_mul(row_begin, layout.row_bytes, "row"),
                           .bytes       = checked_mul(rows, layout.row_bytes, "rows"),
                           .destination = checked_mul(first, layout.row_bytes, "row")});
        } else {
            for (std::uint64_t row = 0; row < rows; ++row) {
                const std::uint64_t source_row =
                    checked_mul(row_begin + row, layout.row_bytes, "selection row");
                std::uint64_t destination =
                    checked_mul(first + row, destination_row, "selection row");
                for (const auto& [begin, end] : selection.columns) {
                    const std::uint64_t bytes = column_bytes(end) - column_bytes(begin);
                    out.push_back({.source      = source_row + column_bytes(begin),
                                   .bytes       = bytes,
                                   .destination = destination});
                    destination += bytes;
                }
            }
        }
        first += rows;
    }
    if (stored.layout == QuantLayout::RowScale) {
        // One BF16 scale per row; a piece of the columns keeps its rows' scales.
        first = 0;
        for (const auto& [row_begin, row_end] : rows_selected) {
            const std::uint64_t rows = row_end - row_begin;
            out.push_back({.source      = stored.scale_offset + row_begin * 2,
                           .bytes       = rows * 2,
                           .destination = piece.scale_offset + first * 2});
            first += rows;
        }
    } else if (stored.layout == QuantLayout::BlockScaleK16M128x4) {
        // 512-byte scale tiles of 128 rows by 64 columns, row tiles major.
        constexpr std::uint64_t kTile    = 512;
        const std::uint64_t stored_tiles = layout.columns / 64;
        const std::uint64_t piece_tiles  = total(selection.columns) / 64;
        std::uint64_t destination_tile_row = 0;
        for (const auto& [row_begin, row_end] : rows_selected) {
            for (std::uint64_t tile_row = row_begin / 128; tile_row < row_end / 128; ++tile_row) {
                std::uint64_t destination_tile = destination_tile_row * piece_tiles;
                for (const auto& [begin, end] : selection.columns) {
                    const std::uint64_t tiles = (end - begin) / 64;
                    out.push_back(
                        {.source      = stored.scale_offset +
                                   (tile_row * stored_tiles + begin / 64) * kTile,
                         .bytes       = tiles * kTile,
                         .destination = piece.scale_offset + destination_tile * kTile});
                    destination_tile += tiles;
                }
                ++destination_tile_row;
            }
        }
    }
    if (stored.format == QType::NVFP4) {
        // The tensor's global weight divisor, which a piece keeps.
        out.push_back(
            {.source = stored.divisor_offset, .bytes = 4, .destination = piece.divisor_offset});
    }
    return out;
}

} // namespace ninfer::artifact
