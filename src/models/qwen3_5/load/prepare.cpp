#include "models/qwen3_5/load/bindings.h"

#include "artifact/transcode.h"
#include "artifact/views.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::loading {

WeightUseId Bindings::use(WeightId id, std::string_view input) const {
    const auto& parameter = at(id);
    for (std::size_t i = 0; i < parameter.uses.size(); ++i) {
        if (parameter.uses[i].input == input) { return {id, i}; }
    }
    throw artifact::ArtifactError(parameter.reference.name + ": unresolved Use " +
                                  std::string(input));
}

WeightId Bindings::parameter(std::string name, artifact::Shape shape,
                             std::vector<std::string> inputs, std::optional<QType> exact_format,
                             artifact::Residency residency) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    PendingWeight pending;
    pending.reference = binder.parameter(name, std::move(shape), residency, exact_format);
    add_uses(pending, name, inputs);
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(binder.object_id(part.object));
    }
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

WeightId Bindings::piece(const std::string& name, const artifact::Shape& shape,
                         const std::vector<std::string>& inputs, std::optional<QType> exact_format,
                         std::size_t rank, const ParameterPiece& piece) {
    const auto found = binder.reader().directory().bindings.find(name);
    if (found == binder.reader().directory().bindings.end()) {
        throw artifact::ArtifactError("missing logical parameter " + name);
    }
    const artifact::Binding& whole = found->second;
    if (shape.empty() || shape.size() > 2 || weight_element_count(shape) != whole.elements) {
        throw artifact::ArtifactError(name + ": logical shape differs from Binding coverage");
    }
    const std::uint64_t columns = shape.back();
    const bool matrix           = shape.size() == 2;
    if (piece.ranges.empty() || (piece.cut == ParameterPiece::Cut::Rows &&
                                 (!matrix || piece.ranges.size() != 1))) {
        throw std::invalid_argument(name + ": a row piece takes one range of a matrix's rows");
    }
    const ParameterPiece& stored_piece = piece;
    artifact::Binding binding;
    std::uint64_t logical   = 0; // the first logical row (matrix) or column (vector) of a part
    std::uint64_t picked    = 0; // rows (row piece) or columns of the piece
    for (const auto& part : whole.parts) {
        const auto stored = binder.reader().geometry(part.object);
        if (exact_format && stored.format != *exact_format) {
            throw artifact::ArtifactError(name +
                                          ": representation does not match its mathematical value type");
        }
        if (matrix && (stored.shape.size() != 2 || stored.shape[1] != columns ||
                       part.begin % columns != 0 || part.end % columns != 0)) {
            throw artifact::ArtifactError(name + ": a tensor-parallel piece needs parts of whole rows");
        }
        if (!matrix && stored.shape.size() != 1) {
            throw artifact::ArtifactError(name + ": a vector piece needs vector parts");
        }
        const std::uint64_t first = matrix ? part.begin / columns : part.begin;
        const std::uint64_t count = matrix ? (part.end - part.begin) / columns : part.end - part.begin;
        artifact::ObjectSelection selection;
        if (piece.cut == ParameterPiece::Cut::Rows) {
            const auto [begin, end] = piece.ranges.front();
            const std::uint64_t lo  = std::max(begin, logical);
            const std::uint64_t hi  = std::min(end, logical + count);
            if (lo < hi) {
                selection.row_begin = first + lo - logical;
                selection.row_end   = first + hi - logical;
                selection.columns   = {{0, columns}};
            }
        } else if (matrix) {
            selection.row_begin = first;
            selection.row_end   = first + count;
            selection.columns   = stored_piece.ranges;
        } else {
            selection.row_begin = 0;
            selection.row_end   = 1;
            for (const auto& [begin, end] : stored_piece.ranges) {
                const std::uint64_t lo = std::max(begin, logical);
                const std::uint64_t hi = std::min(end, logical + count);
                if (lo < hi) { selection.columns.emplace_back(first + lo - logical, first + hi - logical); }
            }
        }
        logical += count;
        if (selection.columns.empty()) { continue; }
        const artifact::ObjectHandle handle =
            binder.select_device(part.object, std::move(selection), rank);
        const auto elements = binder.geometry(handle).elements;
        binding.parts.push_back({handle, 0, elements});
        binding.elements += elements;
    }
    artifact::Shape piece_shape;
    if (piece.cut == ParameterPiece::Cut::Rows) {
        picked      = piece.ranges.front().second - piece.ranges.front().first;
        piece_shape = {picked, columns};
    } else {
        for (const auto& [begin, end] : piece.ranges) { picked += end - begin; }
        piece_shape = matrix ? artifact::Shape{shape[0], picked} : artifact::Shape{picked};
    }
    if (binding.elements != weight_element_count(piece_shape)) {
        throw artifact::ArtifactError(name + ": a tensor-parallel piece leaves the parameter");
    }
    PendingWeight pending;
    pending.reference = {name + "@" + std::to_string(rank), std::move(piece_shape),
                         std::move(binding), artifact::Residency::Device};
    add_uses(pending, name, inputs, piece.cut == ParameterPiece::Cut::Rows);
    for (WeightUse& use : pending.uses) {
        if (use.hadamard_signs) {
            throw std::invalid_argument(name + "@" + use.input +
                                        ": tensor parallelism cannot split a rotated input");
        }
    }
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(binder.object_id(part.object));
    }
    pending.rank = rank;
    const WeightId id{weights.size()};
    weights.push_back(std::move(pending));
    return id;
}

std::vector<WeightId> Bindings::joint_rows(const std::vector<JointRows>& parameters,
                                           std::size_t rank) {
    if (parameters.empty()) { throw std::invalid_argument("a joint piece needs parameters"); }
    std::optional<artifact::ObjectHandle> object;
    std::uint64_t columns = 0;
    artifact::ObjectSelection selection;
    for (const JointRows& parameter : parameters) {
        const auto found = binder.reader().directory().bindings.find(parameter.name);
        if (found == binder.reader().directory().bindings.end()) {
            throw artifact::ArtifactError("missing logical parameter " + parameter.name);
        }
        const artifact::Binding& whole = found->second;
        if (parameter.shape.size() != 2 ||
            weight_element_count(parameter.shape) != whole.elements || whole.parts.size() != 1) {
            throw artifact::ArtifactError(parameter.name +
                                          ": a joint piece needs a matrix stored as one part");
        }
        const auto& part   = whole.parts.front();
        const auto stored  = binder.reader().geometry(part.object);
        columns            = parameter.shape[1];
        if ((object && object->index != part.object.index) || stored.shape.size() != 2 ||
            stored.shape[1] != columns || part.begin % columns != 0) {
            throw artifact::ArtifactError(parameter.name +
                                          ": a joint piece needs rows of one shared object");
        }
        object                    = part.object;
        const std::uint64_t first = part.begin / columns;
        const auto [begin, end]   = parameter.rows;
        if (begin >= end || end > parameter.shape[0]) {
            throw std::invalid_argument(parameter.name + ": a joint piece's rows leave the parameter");
        }
        selection.row_ranges.emplace_back(first + begin, first + end);
    }
    selection.columns = {{0, columns}};
    const artifact::ObjectHandle handle = binder.select_device(*object, std::move(selection), rank);
    std::vector<WeightId> out;
    std::uint64_t row = 0;
    for (const JointRows& parameter : parameters) {
        const std::uint64_t rows = parameter.rows.second - parameter.rows.first;
        artifact::Binding binding;
        binding.parts.push_back({handle, row * columns, (row + rows) * columns});
        binding.elements = rows * columns;
        row += rows;
        PendingWeight pending;
        pending.reference = {parameter.name + "@" + std::to_string(rank),
                             artifact::Shape{rows, columns}, std::move(binding),
                             artifact::Residency::Device};
        add_uses(pending, parameter.name, parameter.inputs, true);
        for (const WeightUse& use : pending.uses) {
            if (use.hadamard_signs) {
                throw std::invalid_argument(parameter.name + "@" + use.input +
                                            ": tensor parallelism cannot split a rotated input");
            }
        }
        pending.source_objects.push_back(binder.object_id(handle));
        pending.rank = rank;
        out.push_back(WeightId{weights.size()});
        weights.push_back(std::move(pending));
    }
    return out;
}

void Bindings::add_uses(PendingWeight& pending, const std::string& name,
                        const std::vector<std::string>& inputs, bool) {
    [[maybe_unused]] bool ggml_block_parameter = !pending.reference.binding.parts.empty();
    for (const auto& part : pending.reference.binding.parts) {
        ggml_block_parameter =
            ggml_block_parameter && is_ggml_block(binder.geometry(part.object).format);
    }
    for (const auto& input : inputs) {
        const auto& use = binder.use(name, input);
        if (!use.activation_policy) {
            throw artifact::ArtifactError(name + "@" + input + ": missing activation policy");
        }
        WeightUse result;
        result.input = input;
        switch (*use.activation_policy) {
        case artifact::ActivationPolicy::A16Only:
            result.policy = ops::LinearPolicy::A16Only;
            break;
        case artifact::ActivationPolicy::AllowA8:
            result.policy = ops::LinearPolicy::AllowA8;
            break;
        case artifact::ActivationPolicy::AllowA4:
            result.policy = ops::LinearPolicy::AllowA4;
            break;
        }
#if defined(NINFER_SM8X_COMPAT)
        // sm_86/sm_89 have no FP8 or FP4 tensor cores. A stored permission for A8/A4 activations
        // is an upper bound, not a requirement, so FP8 and NVFP4 weights run their A16 routes,
        // which dequantize the stored codes before the matmul. GGML block formats are the
        // exception: their only route is the Q8_1 dp4a/s8 path, which sm_86 has, so they keep the
        // stored permission instead of being downgraded into a route they do not register.
        if (!ggml_block_parameter) { result.policy = ops::LinearPolicy::A16Only; }
#endif
        for (const auto& [role, binding] : use.auxiliaries) {
            if (role == "hadamard_signs") {
                if (pending.reference.shape.size() != 2) {
                    throw artifact::ArtifactError(name + "@" + input +
                                                  ": Hadamard signs require a matrix");
                }
                result.hadamard_signs =
                    hadamard_signs(binding, pending.reference.shape[1], name + "@" + input);
                continue;
            }
            if (role != "activation_input_divisor") {
                throw artifact::ArtifactError(name + "@" + input + ": unknown auxiliary " + role);
            }
            const auto value = binder.values(binding, QType::FP32).scalar_f32();
            if (!std::isfinite(value) || value <= 0) {
                throw artifact::ArtifactError(name + "@" + input +
                                              ": activation divisor must be positive finite FP32");
            }
            result.activation_input_divisor = value;
        }
        pending.uses.push_back(std::move(result));
    }
}

WeightId Bindings::hadamard_signs(const artifact::Binding& binding, std::uint64_t width,
                                  const std::string& use) {
    if (width == 0 || width % 1024 != 0) {
        throw artifact::ArtifactError(use + ": Hadamard rotation needs a multiple of 1024 columns");
    }
    std::string key = std::to_string(width);
    for (const auto& part : binding.parts) {
        const auto& object = binder.reader().directory().object(part.object);
        key += "|" + artifact::object_id(object) + ":" + std::to_string(part.begin) + "-" +
               std::to_string(part.end);
    }
    if (const auto found = signs_.find(key); found != signs_.end()) { return found->second; }
    PendingWeight pending;
    pending.reference = binder.binding("hadamard_signs/" + std::to_string(signs_.size()), binding,
                                       {width}, artifact::Residency::Device, QType::BF16);
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    weights.push_back(std::move(pending));
    signs_.emplace(std::move(key), id);
    return id;
}

WeightId Bindings::direct(std::string name, artifact::Shape shape, QType format,
                          artifact::Residency residency) {
    return parameter(std::move(name), std::move(shape), {}, format, residency);
}

void Bindings::evict(WeightId id, std::uint32_t rank) {
    const auto& parameter = at(id);
    if (parameter.reference.residency != artifact::Residency::Device) {
        throw artifact::ArtifactError(parameter.reference.name +
                                      ": only a device parameter can be evictable");
    }
    for (const auto& part : parameter.reference.binding.parts) {
        binder.evict_device(part.object, rank);
    }
}

void Bindings::place(WeightId id, std::size_t rank) {
    // Rank 0 is recorded too, so an object shared between a rank-0 layer and a later stage's layer
    // is refused as a conflicting placement instead of silently living on one of them.
    const auto& parameter = at(id);
    if (parameter.reference.residency != artifact::Residency::Device) {
        throw artifact::ArtifactError(parameter.reference.name +
                                      ": only a device parameter can be offloaded to another GPU");
    }
    for (const auto& part : parameter.reference.binding.parts) {
        binder.device_rank(part.object, rank);
    }
}

bool Bindings::transcode(WeightId id, QType target, std::string_view option) {
    const auto& parameter = at(id);
    bool requested        = false;
    for (const auto& part : parameter.reference.binding.parts) {
        const auto geometry = binder.geometry(part.object);
        if (geometry.format == target) { continue; }
        if (geometry.layout != QuantLayout::RowSplit ||
            !artifact::row_split_transcode_supported(geometry.format, target)) {
            throw std::invalid_argument(std::string(option) + " requires " +
                                        parameter.reference.name +
                                        " to be stored as row-split Q8_G32");
        }
        binder.transcode_device(part.object, target);
        requested = true;
    }
    return requested;
}

std::vector<BoundWeight> resolve_weights(std::vector<PendingWeight>&& pending,
                                         const artifact::MaterializedArtifact& materialized) {
    std::vector<BoundWeight> out;
    out.reserve(pending.size());
    for (auto& item : pending) {
        auto view = artifact::bind_view(item.reference, materialized);
        out.push_back({std::move(item.reference.name), std::move(item.source_objects),
                       std::move(view), std::move(item.uses)});
    }
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
