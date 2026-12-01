#include "models/qwen3_5/load/bindings.h"

#include "artifact/formats.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>

namespace ninfer::models::qwen3_5::loading {

AttentionWeights bind_attention(Bindings& b, const TextConfig& config, const std::string& p) {
    const auto& a = config.attention.value();
    const auto h  = config.hidden_size;
    const auto q  = a.query_width();
    const auto k  = a.key_width();
    AttentionWeights out;
    out.query      = b.parameter(p + "attention/query", {q, h}, {p + "mixer_input"});
    out.key        = b.parameter(p + "attention/key", {k, h}, {p + "mixer_input"});
    out.gate       = b.parameter(p + "attention/gate", {q, h}, {p + "mixer_input"});
    out.value      = b.parameter(p + "attention/value", {k, h}, {p + "mixer_input"});
    out.query_norm = b.direct(p + "attention/query_norm", {a.head_dim});
    out.key_norm   = b.direct(p + "attention/key_norm", {a.head_dim});
    out.output     = b.parameter(p + "attention/output", {h, q}, {p + "attention/gated_output"});
    return out;
}

DenseWeights bind_dense(Bindings& b, std::uint64_t h, std::uint64_t intermediate,
                        const std::string& p, bool draft) {
    const auto input = p + (draft ? "mlp_input" : "ffn_input");
    return {b.parameter(p + "mlp/gate", {intermediate, h}, {input}),
            b.parameter(p + "mlp/up", {intermediate, h}, {input}),
            b.parameter(p + "mlp/down", {h, intermediate},
                        {p + (draft ? "mlp_product" : "mlp/product")})};
}

namespace {

GdnWeights bind_gdn(Bindings& b, const TextConfig& text, const std::string& p) {
    const auto& g    = text.gdn.value();
    const auto h     = text.hidden_size;
    const auto k     = g.key_width();
    const auto v     = g.value_width();
    const auto heads = g.linear_num_value_heads;
    GdnWeights out;
    out.query        = b.parameter(p + "gdn/query", {k, h}, {p + "mixer_input"});
    out.key          = b.parameter(p + "gdn/key", {k, h}, {p + "mixer_input"});
    out.value        = b.parameter(p + "gdn/value", {v, h}, {p + "mixer_input"});
    out.z            = b.parameter(p + "gdn/z", {v, h}, {p + "mixer_input"});
    out.a_projection = b.parameter(p + "gdn/a_projection", {heads, h}, {p + "mixer_input"});
    out.b_projection = b.parameter(p + "gdn/b_projection", {heads, h}, {p + "mixer_input"});
    out.a_log        = b.direct(p + "gdn/a_log", {heads}, QType::FP32);
    out.dt_bias      = b.direct(p + "gdn/dt_bias", {heads}, QType::FP32);
    out.convolution =
        b.direct(p + "gdn/convolution", {g.linear_conv_kernel_dim, g.conv_channels()});
    out.norm   = b.direct(p + "gdn/norm", {g.linear_value_head_dim});
    out.output = b.parameter(p + "gdn/output", {h, v}, {p + "gdn/gated_output"});
    return out;
}

using Range = std::pair<std::uint64_t, std::uint64_t>;

// The `rank`-th of `ranks` equal parts of `count` units, `unit` wide each.
Range share(std::uint64_t count, std::uint64_t unit, std::size_t rank, std::size_t ranks) {
    const std::uint64_t each = count / ranks * unit;
    return {each * rank, each * (rank + 1)};
}

Range offset(Range range, std::uint64_t by) { return {range.first + by, range.second + by}; }

ParameterPiece rows(Range range) { return {ParameterPiece::Cut::Rows, {range}}; }

ParameterPiece columns(std::vector<Range> ranges) {
    return {ParameterPiece::Cut::Columns, std::move(ranges)};
}

// A copy of a whole parameter for a rank: rank 0 binds it as it is, another rank a piece that
// covers it.
WeightId bind_replica(Bindings& b, const std::string& name, const artifact::Shape& shape,
                      const std::vector<std::string>& inputs, std::optional<QType> format,
                      std::size_t rank) {
    if (rank == 0) { return b.parameter(name, shape, inputs, format); }
    const ParameterPiece whole = shape.size() == 2 ? rows({0, shape[0]}) : columns({{0, shape[0]}});
    return b.piece(name, shape, inputs, format, rank, whole);
}

// A rank's share of a GDN mixer: its value heads, the key heads they read, and their convolution
// channels; the output projection takes the matching input columns. The gated norm is per head,
// and the gating projection is small, so every rank holds all of both and keeps its heads' gates.
GdnWeights bind_gdn_share(Bindings& b, const TextConfig& text, const std::string& p,
                          std::size_t rank, std::size_t ranks) {
    const auto& g      = text.gdn.value();
    const auto h       = text.hidden_size;
    const auto k       = g.key_width();
    const auto v       = g.value_width();
    const auto heads   = g.linear_num_value_heads;
    const Range key    = share(g.linear_num_key_heads, g.linear_key_head_dim, rank, ranks);
    const Range value  = share(heads, g.linear_value_head_dim, rank, ranks);
    const auto input   = std::vector<std::string>{p + "mixer_input"};
    GdnWeights out;
    // The fused input projection keeps its rows together: q, k, v and z of the rank's heads in one
    // device object, as one card's stored object holds all of them.
    const std::vector<WeightId> qkvz = b.joint_rows({{p + "gdn/query", {k, h}, input, key},
                                                     {p + "gdn/key", {k, h}, input, key},
                                                     {p + "gdn/value", {v, h}, input, value},
                                                     {p + "gdn/z", {v, h}, input, value}},
                                                    rank);
    out.query = qkvz[0];
    out.key   = qkvz[1];
    out.value = qkvz[2];
    out.z     = qkvz[3];
    // The gating projection is whole on every rank, and fused as it is stored.
    const std::vector<WeightId> gating =
        b.joint_rows({{p + "gdn/a_projection", {heads, h}, input, {0, heads}},
                      {p + "gdn/b_projection", {heads, h}, input, {0, heads}}},
                     rank);
    out.a_projection = gating[0];
    out.b_projection = gating[1];
    out.a_log        = bind_replica(b, p + "gdn/a_log", {heads}, {}, QType::FP32, rank);
    out.dt_bias      = bind_replica(b, p + "gdn/dt_bias", {heads}, {}, QType::FP32, rank);
    out.convolution  = b.piece(p + "gdn/convolution", {g.linear_conv_kernel_dim, g.conv_channels()},
                               {}, QType::BF16, rank,
                               columns({key, offset(key, k), offset(value, 2 * k)}));
    out.norm   = bind_replica(b, p + "gdn/norm", {g.linear_value_head_dim}, {}, QType::BF16, rank);
    out.output = b.piece(p + "gdn/output", {h, v}, {p + "gdn/gated_output"}, {}, rank,
                         columns({value}));
    return out;
}

// A rank's share of an attention layer: its KV heads and the query heads that read them (query and
// gate rows of those heads, key and value rows of its KV heads, one fused input object in the
// stored order), and those heads' input columns of the output projection. The per-head-dim norms
// are whole on every rank.
AttentionWeights bind_attention_share(Bindings& b, const TextConfig& config, const std::string& p,
                                      std::size_t rank, std::size_t ranks) {
    const auto& a     = config.attention.value();
    const auto h      = config.hidden_size;
    const auto q      = a.query_width();
    const auto k      = a.key_width();
    const Range query = share(a.num_attention_heads, a.head_dim, rank, ranks);
    const Range key   = share(a.num_key_value_heads, a.head_dim, rank, ranks);
    const auto input  = std::vector<std::string>{p + "mixer_input"};
    AttentionWeights out;
    const std::vector<WeightId> qkgv = b.joint_rows({{p + "attention/query", {q, h}, input, query},
                                                     {p + "attention/key", {k, h}, input, key},
                                                     {p + "attention/gate", {q, h}, input, query},
                                                     {p + "attention/value", {k, h}, input, key}},
                                                    rank);
    out.query      = qkgv[0];
    out.key        = qkgv[1];
    out.gate       = qkgv[2];
    out.value      = qkgv[3];
    out.query_norm = bind_replica(b, p + "attention/query_norm", {a.head_dim}, {}, QType::BF16, rank);
    out.key_norm   = bind_replica(b, p + "attention/key_norm", {a.head_dim}, {}, QType::BF16, rank);
    out.output     = b.piece(p + "attention/output", {h, q}, {p + "attention/gated_output"}, {},
                             rank, columns({query}));
    return out;
}

// A rank's share of a dense FFN: its intermediate rows of gate and up, and those input columns of
// down.
DenseWeights bind_dense_share(Bindings& b, std::uint64_t h, std::uint64_t intermediate,
                              const std::string& p, std::size_t rank, Range part) {
    const auto input  = std::vector<std::string>{p + "ffn_input"};
    // Gate and up stay one fused gate/up weight, as stored: the rank's gate rows, then its up rows.
    const std::vector<WeightId> gate_up = b.joint_rows(
        {{p + "mlp/gate", {intermediate, h}, input, part}, {p + "mlp/up", {intermediate, h}, input, part}},
        rank);
    return {gate_up[0], gate_up[1],
            b.piece(p + "mlp/down", {h, intermediate}, {p + "mlp/product"}, {}, rank,
                    columns({part}))};
}

// A norm every rank reads.
WeightId bind_norm_replica(Bindings& b, const std::string& name, std::uint64_t width,
                           std::size_t rank) {
    return bind_replica(b, name, {width}, {}, QType::BF16, rank);
}

MoeWeights bind_moe(Bindings& b, const TextConfig& config, const std::string& prefix) {
    const auto& moe   = std::get<MoeConfig>(config.ffn);
    const auto p      = prefix + "moe/";
    const auto input  = prefix + "ffn_input";
    const auto h      = config.hidden_size;
    const auto ir     = moe.moe_intermediate_size;
    const auto shared = moe.shared_expert_intermediate_size;
    MoeWeights out;
    out.router       = b.parameter(p + "router", {moe.num_experts, h}, {input});
    out.shared_score = b.parameter(p + "shared_score", {1, h}, {input});
    out.experts.reserve(moe.num_experts);
    for (std::uint32_t e = 0; e < moe.num_experts; ++e) {
        const auto ep = p + "experts/" + std::to_string(e) + "/";
        out.experts.push_back({b.parameter(ep + "gate", {ir, h}, {input}),
                               b.parameter(ep + "up", {ir, h}, {input}),
                               b.parameter(ep + "down", {h, ir}, {ep + "product"})});
    }
    out.shared = {b.parameter(p + "shared/gate", {shared, h}, {input}),
                  b.parameter(p + "shared/up", {shared, h}, {input}),
                  b.parameter(p + "shared/down", {h, shared}, {p + "shared/product"})};
    return out;
}

// A stage owns its layers whole: norms, the attention or GDN projections, and the FFN or experts all
// live on the stage's device, next to the KV cache and recurrent state that layer reads and writes.
// That is what lets the stage run its layers with the same kernels as a single GPU.
//
// A Hadamard rotation's sign vector is one device weight shared by every layer that rotates that
// width, and it is not part of `layer_weights`, so it would stay on rank 0 while a later stage's
// kernels read it. Giving each stage its own copy needs the binder to materialize one object on
// several ranks, which it does not do (it refuses an object placed on two ranks). Until it does, a
// rotated layer on a nonzero stage fails here, at plan time, rather than reading another device's
// memory. Single-device and rank-0 stages are untouched.
void place_layer(Bindings& b, const BlockWeights& block, std::size_t rank) {
    for (const WeightId id : layer_weights(block)) {
        if (rank != 0) {
            for (const auto& use : b.at(id).uses) {
                if (use.hadamard_signs) {
                    throw artifact::ArtifactError(
                        b.at(id).reference.name +
                        ": Hadamard-rotated weights cannot run on a pipeline stage past rank 0 yet "
                        "(the shared sign vectors live on rank 0); load this model on one device");
                }
            }
        }
        b.place(id, rank);
    }
}

} // namespace

std::vector<WeightId> layer_weights(const BlockWeights& block) {
    std::vector<WeightId> out{block.input_norm, block.post_attention_norm};
    if (const auto* attention = std::get_if<AttentionWeights>(&block.mixer)) {
        out.insert(out.end(), {attention->query, attention->key, attention->gate, attention->value,
                               attention->query_norm, attention->key_norm, attention->output});
    } else {
        const auto& gdn = std::get<GdnWeights>(block.mixer);
        out.insert(out.end(), {gdn.query, gdn.key, gdn.value, gdn.z, gdn.a_projection,
                               gdn.b_projection, gdn.a_log, gdn.dt_bias, gdn.convolution, gdn.norm,
                               gdn.output});
    }
    const auto add_dense = [&](const DenseWeights& dense) {
        out.insert(out.end(), {dense.gate, dense.up, dense.down});
    };
    if (const auto* dense = std::get_if<DenseWeights>(&block.ffn)) {
        add_dense(*dense);
        return out;
    }
    const auto& moe = std::get<MoeWeights>(block.ffn);
    out.push_back(moe.router);
    out.push_back(moe.shared_score);
    for (const auto& expert : moe.experts) { add_dense(expert); }
    add_dense(moe.shared);
    return out;
}

BlockWeights bind_block(Bindings& b, const TextConfig& config, const std::string& p,
                        MixerKind mixer) {
    BlockWeights out;
    out.input_norm          = b.direct(p + "input_norm", {config.hidden_size});
    out.post_attention_norm = b.direct(p + "post_attention_norm", {config.hidden_size});
    if (mixer == MixerKind::FullAttention) {
        out.mixer = bind_attention(b, config, p);
    } else {
        out.mixer = bind_gdn(b, config, p);
    }
    if (const auto* dense = std::get_if<DenseConfig>(&config.ffn)) {
        out.ffn = bind_dense(b, config.hidden_size, dense->intermediate_size, p);
    } else {
        out.ffn = bind_moe(b, config, p);
    }
    return out;
}

StagePlan plan_stage_plan(std::uint32_t layers, const LoadOptions& options) {
    if (options.tensor_parallel) {
        if (!options.stage_layers.empty()) {
            throw std::invalid_argument("--stage-layers and --tensor-parallel cannot be combined");
        }
        return StagePlan(layers);
    }
    if (options.ranks <= 1) {
        if (!options.stage_layers.empty()) {
            throw std::invalid_argument("--stage-layers needs --devices naming more than one device");
        }
        return StagePlan(layers);
    }
    if (options.ranks > layers) {
        throw std::invalid_argument("--devices asks for more devices than the model has layers");
    }
    // The layer counts come from the caller when it has measured device memory (the engine solves
    // them against each card's free bytes), or from `--stage-layers`. Without either, equal counts:
    // the sensible default while layers are near-uniform in size.
    if (!options.stage_layers.empty()) {
        if (options.stage_layers.size() != options.ranks) {
            throw std::invalid_argument("--stage-layers lists " +
                                        std::to_string(options.stage_layers.size()) +
                                        " counts but --devices names " +
                                        std::to_string(options.ranks) + " devices");
        }
        return StagePlan::from_layer_counts(layers, options.stage_layers);
    }
    return StagePlan::even(layers, options.ranks);
}

namespace {

// Each rank's rows of a dense FFN of `intermediate` rows: in proportion to `weights` (one per
// rank; empty is an even split), in whole 128-row units, the NVFP4 scale tiles' rows (which also
// keep the down projection's column share on whole 64- and 128-column blocks).
std::vector<Range> ffn_parts(std::uint64_t intermediate, std::size_t ranks,
                             const std::vector<double>& weights) {
    constexpr std::uint64_t kUnit = 128;
    if (intermediate % kUnit != 0) {
        throw std::invalid_argument("--tensor-split: the FFN rows are not whole 128-row units");
    }
    const std::uint64_t units = intermediate / kUnit;
    double total              = 0.0;
    for (std::size_t r = 0; r < ranks; ++r) { total += weights.empty() ? 1.0 : weights.at(r); }
    std::vector<Range> out;
    std::uint64_t begin = 0;
    double sum          = 0.0;
    for (std::size_t r = 0; r < ranks; ++r) {
        sum += weights.empty() ? 1.0 : weights.at(r);
        std::uint64_t end =
            r + 1 == ranks ? units : static_cast<std::uint64_t>(sum / total * units + 0.5);
        end = std::clamp<std::uint64_t>(end, begin + 1, units - (ranks - 1 - r));
        out.push_back({begin * kUnit, end * kUnit});
        begin = end;
    }
    return out;
}

// Tensor parallelism: the rows of vocabulary head `name` ([count, columns], read through `inputs`)
// each rank projects at decode, in proportion to the split (evenly without one) in whole 256-row
// units, the last share taking any remainder; each is bound as a piece on its rank.
HeadShareWeights bind_head_shares(Bindings& b, const std::string& name, std::uint64_t count,
                                  std::uint64_t columns, const std::vector<std::string>& inputs,
                                  const LoadOptions& options,
                                  std::optional<WeightId> whole = std::nullopt) {
    constexpr std::uint64_t kUnit = 256;
    const std::size_t ranks       = options.ranks;
    const std::uint64_t units     = count / kUnit;
    if (units < ranks) { throw std::invalid_argument("a vocabulary head is too small to divide"); }
    double total = 0.0;
    for (std::size_t r = 0; r < ranks; ++r) {
        total += options.tensor_split.empty() ? 1.0 : options.tensor_split.at(r);
    }
    HeadShareWeights out;
    out.rows.push_back(0);
    double sum          = 0.0;
    std::uint64_t begin = 0;
    for (std::size_t r = 0; r < ranks; ++r) {
        sum += options.tensor_split.empty() ? 1.0 : options.tensor_split.at(r);
        std::uint64_t end =
            r + 1 == ranks ? units : static_cast<std::uint64_t>(sum / total * units + 0.5);
        end = std::clamp<std::uint64_t>(end, begin + 1, units - (ranks - 1 - r));
        out.rows.push_back(r + 1 == ranks ? count : end * kUnit);
        begin = end;
    }
    for (std::size_t rank = 0; rank < ranks; ++rank) {
        if (rank == 0 && whole) {
            out.shares.push_back(*whole);
            out.first_whole = true;
            continue;
        }
        out.shares.push_back(b.piece(name, {count, columns}, inputs, {}, rank,
                                     rows({out.rows[rank], out.rows[rank + 1]})));
    }
    return out;
}

// Tensor parallelism: rank 0's share of a layer beside its whole attention, and every other
// rank's share.
BlockWeights bind_block_shares(Bindings& b, const TextConfig& config, const std::string& p,
                               MixerKind mixer, std::size_t ranks,
                               const std::vector<double>& split,
                               std::vector<std::vector<RankLayerWeights>>& rank_layers) {
    const auto* dense = std::get_if<DenseConfig>(&config.ffn);
    if (dense == nullptr) {
        throw std::invalid_argument("--tensor-parallel supports models with a dense FFN");
    }
    BlockWeights out;
    out.input_norm          = bind_norm_replica(b, p + "input_norm", config.hidden_size, 0);
    out.post_attention_norm = bind_norm_replica(b, p + "post_attention_norm", config.hidden_size, 0);
    const bool divided_attention = tensor_parallel_divides_attention(config, ranks);
    if (mixer == MixerKind::FullAttention) {
        out.mixer = divided_attention ? bind_attention_share(b, config, p, 0, ranks)
                                      : bind_attention(b, config, p);
    } else {
        out.mixer = bind_gdn_share(b, config, p, 0, ranks);
    }
    const std::vector<Range> parts = ffn_parts(dense->intermediate_size, ranks, split);
    if (p == "text/layers/0/") {
        for (std::size_t r = 0; r < parts.size(); ++r) {
            std::fprintf(stderr, "tensor-parallel FFN rows: rank %zu holds %llu of %llu\n", r,
                         static_cast<unsigned long long>(parts[r].second - parts[r].first),
                         static_cast<unsigned long long>(dense->intermediate_size));
        }
    }
    out.ffn = bind_dense_share(b, config.hidden_size, dense->intermediate_size, p, 0, parts[0]);
    for (std::size_t rank = 1; rank < ranks; ++rank) {
        RankLayerWeights share;
        share.input_norm = bind_norm_replica(b, p + "input_norm", config.hidden_size, rank);
        share.post_attention_norm =
            bind_norm_replica(b, p + "post_attention_norm", config.hidden_size, rank);
        if (mixer != MixerKind::FullAttention) {
            share.gdn = bind_gdn_share(b, config, p, rank, ranks);
        } else if (divided_attention) {
            share.attention = bind_attention_share(b, config, p, rank, ranks);
        }
        share.ffn =
            bind_dense_share(b, config.hidden_size, dense->intermediate_size, p, rank, parts[rank]);
        rank_layers[rank - 1].push_back(std::move(share));
    }
    return out;
}

// --hot-embedding-rows: the Model copies the table's first rows out of its two RowSplit planes
// (Model::hot_embedding) and the gather is ops::embedding_split, so the table must be one whole
// Q4_G64_FP16 RowSplit object. A Hadamard-rotated (T2) table is another format and is refused too.
void require_hot_embedding(const Bindings& b, WeightId embedding, const TextConfig& config,
                           const LoadOptions& options) {
    const std::uint32_t rows = options.hot_embedding_rows;
    if (rows > config.vocab_size) {
        throw std::invalid_argument("--hot-embedding-rows " + std::to_string(rows) +
                                    " exceeds the model's " + std::to_string(config.vocab_size) +
                                    " embedding rows: use at most " +
                                    std::to_string(config.vocab_size));
    }
    if (options.ranks > 1) {
        throw std::invalid_argument(
            "--hot-embedding-rows runs on one GPU: start without it, or with one device in --devices");
    }
    if (options.embedding_q4 || options.embedding_q6) {
        throw std::invalid_argument(
            "--hot-embedding-rows keeps the stored token embedding and cannot be combined with "
            "--embedding-q4 or --embedding-q6: drop one of them");
    }
    const auto& binding = b.at(embedding).reference.binding;
    const auto& reader  = b.binder.reader();
    bool q4             = binding.whole_object && binding.parts.size() == 1;
    for (const auto& part : binding.parts) {
        const auto& geometry = reader.geometry(part.object);
        q4 = q4 && geometry.format == QType::Q4_G64_FP16 && geometry.layout == QuantLayout::RowSplit;
    }
    if (!q4) {
        const std::string stored =
            binding.parts.empty()
                ? std::string("empty")
                : std::string(artifact::format_name(reader.geometry(binding.parts[0].object).format));
        throw std::invalid_argument(
            "--hot-embedding-rows needs a token embedding stored as one Q4_G64_FP16 table; this "
            "model's is " + stored + " (start without --hot-embedding-rows)");
    }
}

} // namespace

TextWeights bind_text(Bindings& b, const TextConfig& config, const LoadOptions& options,
                      StagePlan stages) {
    TextWeights out;
    out.stages = std::move(stages);
    if (options.tensor_parallel) {
        // Divisibility of the heads and rows, before any piece is cut.
        (void)tensor_parallel_share(config, options.ranks);
        out.rank_layers.resize(options.ranks - 1);
    }
    // Tensor parallelism keeps the embedding on rank 0, beside the whole output head the proposal
    // head selects from, so rank 0 fills first and binds the KV capacity of every rank.
    // NINFER_TP_EMBEDDING_HOST=1 moves the table to pinned host memory instead (mapped; a gather
    // reads only the rows of its tokens), which leaves its 1.27 GB on the 27B to the KV cache.
    // --hot-embedding-rows (one GPU): the whole table in the pinned Host block (mapped, so the
    // gather reads it through its device pointer); only its first rows get a device copy, made by
    // the Model.
    const char* embedding_host = std::getenv("NINFER_TP_EMBEDDING_HOST");
    const bool pinned_embedding =
        options.tensor_parallel && embedding_host != nullptr && embedding_host[0] == '1';
    out.token_embedding =
        b.parameter("text/token_embedding", {config.vocab_size, config.hidden_size}, {}, {},
                    pinned_embedding || options.hot_embedding_rows != 0
                        ? artifact::Residency::Pinned
                        : artifact::Residency::Device);
    if (options.hot_embedding_rows != 0) { require_hot_embedding(b, out.token_embedding, config, options); }
    std::vector<std::string> head_inputs{"text/final_hidden"};
    if (options.speculative != SpeculativeBackend::None && !options.proposal_enabled()) {
        head_inputs.push_back(std::string(options.speculative_component()) + "/final_hidden");
    }
    out.output_head = b.parameter("text/output_head", {config.vocab_size, config.hidden_size},
                                  head_inputs);
    if (options.tensor_parallel && !options.lm_head_q4 && !options.lm_head_q6 &&
        std::getenv("NINFER_TP_HEAD_WHOLE") == nullptr) {
        // Rank 0 keeps the whole head (the proposal head selects from it, and prefill samples
        // through it), so its own share is a prefix of that storage, not a second copy: 0.70 GB
        // of rank 0 on the 27B at a 0.55 split. NINFER_TP_HEAD_SHARE_COPY=1 binds the copy.
        const bool copy = std::getenv("NINFER_TP_HEAD_SHARE_COPY") != nullptr;
        out.output_head_shares =
            bind_head_shares(b, "text/output_head", config.vocab_size, config.hidden_size,
                             head_inputs, options,
                             copy ? std::nullopt : std::optional<WeightId>(out.output_head));
    }
    out.final_norm  = b.direct("text/final_norm", {config.hidden_size});
    out.layers.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        // A looped model's virtual layers bind their source layer's weights, not new ones.
        if (config.loop && i >= config.loop->base_layers) {
            if (options.tensor_parallel || !out.stages.single_stage()) {
                throw artifact::ArtifactError("a looped model runs on one GPU");
            }
            out.layers.push_back(out.layers[config.loop->source_layer(i)]);
            continue;
        }
        const std::string prefix = "text/layers/" + std::to_string(i) + "/";
        if (options.tensor_parallel) {
            out.layers.push_back(bind_block_shares(b, config, prefix, config.layer_types[i],
                                                   options.ranks, options.tensor_split,
                                                   out.rank_layers));
            continue;
        }
        out.layers.push_back(bind_block(b, config, prefix, config.layer_types[i]));
        // A layer lives on its stage. The embedding, final norm and head stay on rank 0 with the
        // round state, sampling and prefill buffers that reach them directly: the last stage sends
        // the residual back, one extra hop per forward pass.
        // One stage is the single-GPU route and binds exactly what it always bound.
        if (!out.stages.single_stage()) {
            place_layer(b, out.layers.back(), out.stages.placement(i).stage);
        }
    }
    return out;
}

ProposalWeights bind_proposal(Bindings& b, const artifact::Proposal& proposal,
                              const TextConfig& target, const LoadOptions& options,
                              std::uint32_t public_tokens) {
    const auto rows = proposal.indexed ? proposal.rows : target.vocab_size;
    if (rows > std::numeric_limits<std::uint32_t>::max() ||
        (proposal.indexed && rows > public_tokens)) {
        throw artifact::ArtifactError("proposal rows exceed the output domain");
    }
    ProposalWeights out;
    out.rows = static_cast<std::uint32_t>(rows);
    const std::vector<std::string> inputs{std::string(options.speculative_component()) +
                                          "/final_hidden"};
    // The stored proposal head of the 27B is a format a selection cannot cut by rows, so dividing it
    // is opt-in (NINFER_TP_PROPOSAL_DIVIDE=1) for heads that can be.
    const char* divide = std::getenv("NINFER_TP_PROPOSAL_DIVIDE");
    if (options.tensor_parallel && divide != nullptr && divide[0] == '1' &&
        rows / 256 >= options.ranks) {
        out.head_shares =
            bind_head_shares(b, "proposal/head", rows, target.hidden_size, inputs, options);
    }
    out.head = b.parameter("proposal/head", {rows, target.hidden_size}, inputs);
    if (proposal.indexed) {
        out.token_ids = b.direct("proposal/token_ids", {rows}, QType::INT32);
        out.global_token_ids =
            b.binder.values(b.at(*out.token_ids).reference.binding, QType::INT32).integers();
        std::set<std::int32_t> unique;
        for (const auto id : out.global_token_ids) {
            if (id < 0 || std::uint32_t(id) >= public_tokens || !unique.insert(id).second) {
                throw artifact::ArtifactError(
                    "proposal token IDs must be unique and in the public domain");
            }
        }
    }
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
