#include "models/qwen3_5/execution/loop.h"

#include "core/device.h"
#include "models/qwen3_5/execution/lora.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/load/lora.h"
#include "models/qwen3_5/model.h"
#include "ninfer/ops/looped.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {
namespace {

using Json = nlohmann::json;

struct HostTensor {
    std::vector<std::uint64_t> shape;
    std::vector<float> values;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("loop adapter: " + message);
}

// Every tensor of an F32 safetensors file.
std::map<std::string, HostTensor> read_safetensors(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { fail("cannot open " + path.string()); }
    std::uint64_t header_bytes = 0;
    in.read(reinterpret_cast<char*>(&header_bytes), sizeof(header_bytes));
    if (!in || header_bytes == 0 || header_bytes > (64U << 20U)) { fail("bad safetensors header"); }
    std::string header(header_bytes, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_bytes));
    const Json meta     = Json::parse(header);
    const auto payload  = static_cast<std::uint64_t>(8 + header_bytes);
    std::map<std::string, HostTensor> out;
    for (const auto& [name, entry] : meta.items()) {
        if (name == "__metadata__") { continue; }
        if (entry.at("dtype") != "F32") { fail("tensor " + name + " is not F32"); }
        HostTensor t;
        t.shape                    = entry.at("shape").get<std::vector<std::uint64_t>>();
        const auto offsets         = entry.at("data_offsets").get<std::vector<std::uint64_t>>();
        std::uint64_t count        = 1;
        for (const auto d : t.shape) { count *= d; }
        if (offsets.size() != 2 || offsets[1] - offsets[0] != count * 4) {
            fail("tensor " + name + " has inconsistent offsets");
        }
        t.values.resize(count);
        in.seekg(static_cast<std::streamoff>(payload + offsets[0]));
        in.read(reinterpret_cast<char*>(t.values.data()), static_cast<std::streamsize>(count * 4));
        if (!in) { fail("cannot read tensor " + name); }
        for (const float v : t.values) {
            if (!std::isfinite(v)) { fail("tensor " + name + " holds a non-finite value"); }
        }
        out.emplace(name, std::move(t));
    }
    return out;
}

class Tensors {
public:
    explicit Tensors(std::map<std::string, HostTensor> map) : map_(std::move(map)) {}
    [[nodiscard]] bool has(const std::string& name) const { return map_.count(name) != 0; }
    [[nodiscard]] const HostTensor& at(const std::string& name,
                                       std::initializer_list<std::uint64_t> shape) const {
        const auto it = map_.find(name);
        if (it == map_.end()) { fail("missing tensor " + name); }
        if (!std::equal(it->second.shape.begin(), it->second.shape.end(), shape.begin(),
                        shape.end())) {
            fail("tensor " + name + " has an unexpected shape");
        }
        return it->second;
    }
    // Row `row` of a [slots, width] table.
    [[nodiscard]] std::vector<float> row(const std::string& name, std::size_t row,
                                         std::uint64_t width) const {
        const auto it = map_.find(name);
        if (it == map_.end()) { fail("missing tensor " + name); }
        const HostTensor& t = it->second;
        if (t.shape.size() != 2 || t.shape[1] != width || row >= t.shape[0]) {
            fail("tensor " + name + " has an unexpected shape");
        }
        return {t.values.begin() + static_cast<std::ptrdiff_t>(row * width),
                t.values.begin() + static_cast<std::ptrdiff_t>((row + 1) * width)};
    }
    [[nodiscard]] std::uint64_t slots(const std::string& name) const {
        const auto it = map_.find(name);
        return it == map_.end() ? 0 : it->second.shape.at(0);
    }

private:
    std::map<std::string, HostTensor> map_;
};

// Host staging of every FP32 array, each 256-byte aligned in one upload.
class Staging {
public:
    std::size_t add(const std::vector<float>& values) {
        const std::size_t offset = data_.size();
        data_.insert(data_.end(), values.begin(), values.end());
        data_.resize((data_.size() + 63) / 64 * 64, 0.0f);
        return offset;
    }
    [[nodiscard]] const std::vector<float>& data() const noexcept { return data_; }

private:
    std::vector<float> data_;
};

float env_float(const char* name, float fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') { return fallback; }
    const float out = std::strtof(value, nullptr);
    if (!std::isfinite(out)) { fail(std::string(name) + " must be finite"); }
    return out;
}

} // namespace

std::shared_ptr<const LoopParameters> load_loop_parameters(const Parameters& parameters) {
    const TextConfig& text = parameters.model.config().text;
    if (!text.loop) { return nullptr; }
    const LoopConfig& lc = *text.loop;
    if (parameters.text.split_execution()) { fail("a looped model runs on one GPU"); }
    const char* adapter_env = std::getenv("NINFER_LOOP_ADAPTER");
    const std::filesystem::path path(adapter_env == nullptr ? "" : adapter_env);
    std::filesystem::path meta_path = path;
    meta_path.replace_extension(".json");
    std::ifstream meta_in(meta_path);
    if (!meta_in) { fail("cannot read " + meta_path.string()); }
    const Json meta = Json::parse(meta_in);
    const Json& cfg = meta.contains("loop_config") ? meta.at("loop_config") : meta;
    const auto H    = static_cast<std::uint64_t>(text.hidden_size);
    const auto T    = lc.passes;
    const std::uint32_t coda_layers = cfg.value("coda_lora_layers", 12U);
    const float lora_alpha          = cfg.value("lora_alpha", 32.0f);
    const bool per_pass             = cfg.value("per_pass_conditioning", true);
    const auto entry_rank           = static_cast<std::uint64_t>(cfg.value("entry_rank", cfg.value("mixer_rank", 128)));
    const auto mixer_rank           = static_cast<std::uint64_t>(cfg.value("mixer_rank", 128));
    // The reference clamps the pass-conditioning slots at T_max - 2 when the metadata names T_max.
    std::optional<std::size_t> max_slot;
    if (meta.contains("T_max") && meta.at("T_max").get<int>() >= 2) {
        max_slot = static_cast<std::size_t>(meta.at("T_max").get<int>() - 2);
    }
    if (const char* clamp = std::getenv("NINFER_LOOP_CLAMP_PASS_IDX"); clamp != nullptr && clamp[0] != '\0') {
        const auto c = static_cast<std::size_t>(std::max(0L, std::strtol(clamp, nullptr, 10)));
        max_slot     = max_slot ? std::min(*max_slot, c) : c;
    }
    const auto clamp_slot = [&](std::size_t index, std::uint64_t slots) {
        std::size_t cap = slots == 0 ? 0 : static_cast<std::size_t>(slots - 1);
        if (max_slot) { cap = std::min(cap, *max_slot); }
        return std::min(index, cap);
    };

    std::fprintf(stderr, "[loop] reading %s\n", path.string().c_str());
    const Tensors tensors(read_safetensors(path));

    auto out          = std::make_shared<LoopParameters>();
    out->config       = lc;
    out->hidden       = static_cast<std::int32_t>(H);
    out->entry_rank   = static_cast<std::int32_t>(entry_rank);
    out->mixer_rank   = static_cast<std::int32_t>(mixer_rank);
    out->omega        = env_float("NINFER_LOOP_OMEGA", T >= 3 ? 0.15f : 0.0f);
    const char* ref   = std::getenv("NINFER_LOOP_CD_REF");
    out->ref_first    = ref != nullptr && std::strcmp(ref, "first") == 0;
    const char* rms   = std::getenv("NINFER_LOOP_CD_RMS_MATCH");
    out->rms_match    = rms == nullptr || rms[0] != '0';

    // Matrices and norms shared by every pass; the gates differ per pass.
    Staging staging;
    struct EntryOffsets { std::size_t norm_s, norm_a, down, up, state_gate, mix_gate; };
    struct MixerOffsets { std::size_t norm, down, up, gamma, kappa; };
    const std::size_t entry_norm_s = staging.add(tensors.at("workspace_entry.norm_s.weight", {H}).values);
    const std::size_t entry_norm_a = staging.add(tensors.at("workspace_entry.norm_a.weight", {H}).values);
    const std::size_t entry_down   = staging.add(tensors.at("workspace_entry.entry_a", {entry_rank, 2 * H}).values);
    const std::size_t entry_up     = staging.add(tensors.at("workspace_entry.entry_b", {H, entry_rank}).values);
    std::vector<MixerOffsets> mixer_shared(lc.core_layers());
    for (std::uint32_t i = 0; i < lc.core_layers(); ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        mixer_shared[i].norm  = staging.add(tensors.at(pfx + "norm.weight", {H}).values);
        mixer_shared[i].down  = staging.add(tensors.at(pfx + "mix_a", {mixer_rank, H}).values);
        mixer_shared[i].up    = staging.add(tensors.at(pfx + "mix_b", {H, mixer_rank}).values);
    }
    // Adds the per-pass conditioning rows (pass p_idx, remaining r_idx) to a base vector.
    const auto conditioned = [&](const std::string& base, const std::string& pass_table,
                                 const std::string& rem_table, std::size_t p_idx,
                                 std::size_t r_idx, std::uint64_t width) {
        std::vector<float> v = tensors.at(base, {width}).values;
        if (per_pass && tensors.has(pass_table)) {
            const auto slots = tensors.slots(pass_table);
            const auto p     = tensors.row(pass_table, clamp_slot(p_idx, slots), width);
            const auto r     = tensors.row(rem_table, clamp_slot(r_idx, slots), width);
            for (std::size_t j = 0; j < v.size(); ++j) { v[j] += p[j] + r[j]; }
        }
        return v;
    };
    std::vector<EntryOffsets> entry_offsets;
    std::vector<std::vector<MixerOffsets>> mixer_offsets;
    for (std::uint32_t pass = 1; pass < T; ++pass) {
        const std::size_t p_idx = pass - 1;
        const std::size_t r_idx = T - 1 - pass;
        std::vector<float> gs = conditioned("workspace_entry.g_state_base", "workspace_entry.g_state_pass",
                                            "workspace_entry.g_state_rem", p_idx, r_idx, H);
        for (float& v : gs) { v = std::tanh(v); }
        const std::vector<float> gm = conditioned("workspace_entry.g_mix_base", "workspace_entry.g_mix_pass",
                                                  "workspace_entry.g_mix_rem", p_idx, r_idx, H);
        entry_offsets.push_back({entry_norm_s, entry_norm_a, entry_down, entry_up, staging.add(gs),
                                 staging.add(gm)});
        std::vector<MixerOffsets> pass_mixers;
        for (std::uint32_t i = 0; i < lc.core_layers(); ++i) {
            const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
            MixerOffsets m        = mixer_shared[i];
            m.gamma = staging.add(conditioned(pfx + "gamma", pfx + "gamma_pass", pfx + "gamma_rem", p_idx, r_idx, H));
            m.kappa = staging.add(conditioned(pfx + "delta_kappa", pfx + "dkappa_pass", pfx + "dkappa_rem", p_idx, r_idx, H));
            pass_mixers.push_back(m);
        }
        mixer_offsets.push_back(std::move(pass_mixers));
    }
    out->storage = DeviceBuffer(staging.data().size() * sizeof(float));
    out->storage.copy_from_host(staging.data().data(), staging.data().size() * sizeof(float));
    const auto* base = static_cast<const float*>(out->storage.p);
    for (const EntryOffsets& e : entry_offsets) {
        out->entries.push_back({base + e.norm_s, base + e.norm_a, base + e.down, base + e.up,
                                base + e.state_gate, base + e.mix_gate});
    }
    for (const auto& pass : mixer_offsets) {
        std::vector<LoopMixerParameters> mixers;
        for (const MixerOffsets& m : pass) {
            mixers.push_back({base + m.norm, base + m.down, base + m.up, base + m.gamma, base + m.kappa});
        }
        out->mixers.push_back(std::move(mixers));
    }

    // The LoRAs as one adapter over the extended layer list.
    LoraAdapter adapter;
    adapter.name   = "looped";
    adapter.alpha  = lora_alpha;
    adapter.layers.resize(text.num_hidden_layers);
    const auto& attention = *text.attention;
    const auto& gdn       = *text.gdn;
    const std::uint64_t ffn = std::get<DenseConfig>(text.ffn).intermediate_size;
    struct Target {
        const char* name;
        LoraModule module;
        std::uint64_t out, in;
    };
    const Target attention_targets[] = {
        {"self_attn.q_proj", LoraModule::Query, 2 * attention.query_width(), H},
        {"self_attn.k_proj", LoraModule::Key, attention.key_width(), H},
        {"self_attn.v_proj", LoraModule::Value, attention.key_width(), H},
        {"self_attn.o_proj", LoraModule::Output, H, attention.query_width()},
    };
    const Target gdn_targets[] = {
        {"linear_attn.in_proj_qkv", LoraModule::GdnQkv, 2 * gdn.key_width() + gdn.value_width(), H},
        {"linear_attn.in_proj_a", LoraModule::GdnA, gdn.linear_num_value_heads, H},
        {"linear_attn.in_proj_b", LoraModule::GdnB, gdn.linear_num_value_heads, H},
        {"linear_attn.out_proj", LoraModule::GdnOut, H, gdn.value_width()},
    };
    const Target ffn_targets[] = {
        {"mlp.up_proj", LoraModule::Up, ffn, H},
        {"mlp.down_proj", LoraModule::Down, H, ffn},
    };
    std::int32_t rank = 0;
    // Folds scale * (1 + pass_delta[p] + rem_delta[r]) into B, as the reference does.
    const auto fill = [&](std::uint32_t layer, const std::string& prefix,
                          std::optional<std::pair<std::size_t, std::size_t>> pass_slots) {
        const auto one = [&](const Target& target) {
            const std::string ka = prefix + target.name + ".lora_a";
            const std::string kb = prefix + target.name + ".lora_b";
            if (!tensors.has(ka) || !tensors.has(kb)) { return; }
            const std::uint64_t r = tensors.slots(ka);
            LoraPair pair;
            pair.rank = static_cast<std::int32_t>(r);
            pair.in   = static_cast<std::int32_t>(target.in);
            pair.out  = static_cast<std::int32_t>(target.out);
            pair.a    = tensors.at(ka, {r, target.in}).values;
            pair.b    = tensors.at(kb, {target.out, r}).values;
            const float scale = r > 0 && lora_alpha > 0 ? lora_alpha / static_cast<float>(r) : 1.0f;
            std::vector<float> gate(r, 1.0f);
            const std::string kp = prefix + target.name + ".pass_delta";
            const std::string kr = prefix + target.name + ".rem_delta";
            if (per_pass && pass_slots && tensors.has(kp) && tensors.has(kr)) {
                const auto slots = tensors.slots(kp);
                const auto p = tensors.row(kp, clamp_slot(pass_slots->first, slots), r);
                const auto q = tensors.row(kr, clamp_slot(pass_slots->second, slots), r);
                for (std::size_t j = 0; j < r; ++j) { gate[j] += p[j] + q[j]; }
            }
            for (std::uint64_t o = 0; o < target.out; ++o) {
                for (std::uint64_t j = 0; j < r; ++j) { pair.b[o * r + j] *= gate[j] * scale; }
            }
            rank = std::max(rank, pair.rank);
            adapter.parameter_count += pair.a.size() + pair.b.size();
            ++adapter.adapted_modules;
            adapter.layers[layer][target.module] = std::move(pair);
        };
        const bool full = text.layer_types[layer] == MixerKind::FullAttention;
        if (full) {
            for (const Target& t : attention_targets) { one(t); }
        } else {
            for (const Target& t : gdn_targets) { one(t); }
        }
        for (const Target& t : ffn_targets) { one(t); }
    };
    for (std::uint32_t pass = 1; pass < T; ++pass) {
        for (std::uint32_t i = 0; i < lc.core_layers(); ++i) {
            fill(lc.virtual_layer(pass, i), "core_steps." + std::to_string(i) + ".layer.",
                 std::make_pair(static_cast<std::size_t>(pass - 1), static_cast<std::size_t>(T - 1 - pass)));
        }
    }
    const std::uint32_t coda = std::min(coda_layers, lc.base_layers - lc.core_end);
    for (std::uint32_t j = 0; j < coda; ++j) {
        fill(lc.core_end + j, "coda." + std::to_string(j) + ".", std::nullopt);
    }
    adapter.rank   = rank;
    adapter.scale  = 1.0f;
    adapter.digest = 0x100bed00ULL ^ (static_cast<std::uint64_t>(T) << 32U);
    out->lora      = pack_lora_parameters({adapter}, parameters);
    std::fprintf(stderr,
                 "[loop] T=%u core [%u,%u) coda LoRA %u layers, %u adapted modules, omega=%.3f ref=%s "
                 "rms_match=%d, %zu MB of gates + %zu MB of LoRA\n",
                 T, lc.core_start, lc.core_end, coda, adapter.adapted_modules,
                 static_cast<double>(out->omega), out->ref_first ? "first" : "prev",
                 out->rms_match ? 1 : 0, out->storage.bytes >> 20U, out->lora->device_bytes() >> 20U);
    return out;
}

std::size_t loop_scratch_bytes(const LoopParameters& loop, std::int32_t t) {
    const auto H = static_cast<std::size_t>(loop.hidden);
    const auto R = static_cast<std::size_t>(std::max(loop.entry_rank, loop.mixer_rank));
    // Four FP32 planes at most (cat counts twice) plus the rank vector, each 256-byte aligned.
    return (4 * H + R) * sizeof(float) * static_cast<std::size_t>(t) + 8 * 256;
}

void loop_entry(const LoopParameters& loop, std::uint32_t pass, const Tensor& anchor,
                const Tensor& state, Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    const LoopEntryParameters& e = loop.entries.at(pass - 1);
    const std::int32_t H         = loop.hidden;
    const std::int32_t T         = anchor.ne[1];
    auto scope                   = workspace.scope();
    Tensor cat   = workspace.alloc(DType::FP32, {2 * H, T});
    Tensor s_hat = workspace.alloc(DType::FP32, {H, T});
    Tensor u     = workspace.alloc(DType::FP32, {loop.entry_rank, T});
    Tensor delta = workspace.alloc(DType::FP32, {H, T});
    ops::looped_entry_prepare(anchor.data, state.data, e.norm_s, e.norm_a,
                              static_cast<float*>(cat.data), static_cast<float*>(s_hat.data), H, T,
                              stream);
    ops::looped_project(static_cast<const float*>(cat.data), e.down, static_cast<float*>(u.data),
                        2 * H, loop.entry_rank, T, stream);
    ops::looped_project(static_cast<const float*>(u.data), e.up, static_cast<float*>(delta.data),
                        loop.entry_rank, H, T, stream);
    ops::looped_entry_finish(anchor.data, static_cast<const float*>(s_hat.data),
                             static_cast<const float*>(delta.data), e.state_gate, e.mix_gate,
                             out.data, H, T, stream);
}

void loop_mix(const LoopParameters& loop, std::uint32_t pass, std::uint32_t step, Tensor& x,
              const Tensor& state, WorkspaceArena& workspace, cudaStream_t stream) {
    const LoopMixerParameters& m = loop.mixers.at(pass - 1).at(step);
    const std::int32_t H         = loop.hidden;
    const std::int32_t T         = x.ne[1];
    auto scope                   = workspace.scope();
    Tensor normed = workspace.alloc(DType::FP32, {H, T});
    Tensor u      = workspace.alloc(DType::FP32, {loop.mixer_rank, T});
    Tensor delta  = workspace.alloc(DType::FP32, {H, T});
    ops::looped_rmsnorm(state.data, m.norm, static_cast<float*>(normed.data), H, T, stream);
    ops::looped_project(static_cast<const float*>(normed.data), m.down, static_cast<float*>(u.data),
                        H, loop.mixer_rank, T, stream);
    ops::looped_project(static_cast<const float*>(u.data), m.up, static_cast<float*>(delta.data),
                        loop.mixer_rank, H, T, stream);
    ops::looped_mixer_finish(x.data, static_cast<const float*>(delta.data), m.gamma, m.kappa, H, T,
                             stream);
}

void loop_cd(const LoopParameters& loop, Tensor& m, const Tensor& ref, cudaStream_t stream) {
    if (loop.omega == 0.0f) { return; }
    ops::looped_cd(m.data, ref.data, loop.omega, loop.rms_match, m.data, loop.hidden, m.ne[1],
                   stream);
}

} // namespace ninfer::models::qwen3_5::execution
