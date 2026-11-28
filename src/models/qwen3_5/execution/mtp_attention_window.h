// Ported from iamwavecut/ninfer-all (Apache-2.0, the same license as this repository): commits
// 554a0e680 (--mtp-attention-window, itself from gzenz/ninfer c3831d226) and 286c234b0 (the
// automatic window from position 32768). Here it is selected by NINFER_MTP_ATTENTION_WINDOW.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {

// The MTP draft head's attention window: its first 64 keys (one sink page) and the newest `keys`
// before its query, for a row whose first query position is `from` or later. Only the drafts see
// it; target verification attends to everything and alone decides what is committed, so greedy
// output is unchanged and only the acceptance rate can move. Zero `keys` reads the whole history.
struct MtpAttentionWindow {
    std::uint32_t keys = 0;
    std::uint32_t from = 0;
};

// NINFER_MTP_ATTENTION_WINDOW: unset or 0 reads the whole history (the default here); `auto` is
// upstream's default, the newest 4096 keys once the query passes position 32768; N a fixed
// window of N keys from the first position (at least draft_tokens + 1, checked at startup).
inline MtpAttentionWindow mtp_attention_window() {
    static const MtpAttentionWindow window = [] {
        const char* env = std::getenv("NINFER_MTP_ATTENTION_WINDOW");
        if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0) {
            return MtpAttentionWindow{};
        }
        if (std::strcmp(env, "auto") == 0) { return MtpAttentionWindow{4096, 32768}; }
        char* end         = nullptr;
        const long keys   = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || keys <= 0 || keys > (1L << 30)) {
            throw std::invalid_argument("NINFER_MTP_ATTENTION_WINDOW must be 0, auto or a key count");
        }
        return MtpAttentionWindow{static_cast<std::uint32_t>(keys), 0};
    }();
    return window;
}

} // namespace ninfer::models::qwen3_5::execution
