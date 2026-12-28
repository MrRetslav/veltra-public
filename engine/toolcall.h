#pragma once
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lb {

// One OpenAI-style function call. `arguments` is a JSON *string* (never parsed
// by the caller). `id` is assigned when the model emits the call (server-side);
// history calls keep the id the client sent.
struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;  // JSON string
};

// Parse one tool-call payload. Accepts the Qwen3 JSON form
// {"name":..., "arguments":...} and the Qwen3.6 / Qwen4 XML form
// <function=NAME><parameter=KEY>VALUE</parameter>...</function>.
// `arguments` may be a JSON string (kept verbatim) or a JSON object (dumped);
// XML parameter values that are valid JSON literals (number, boolean, array,
// object) are parsed into that type, everything else stays a string.
std::optional<ToolCall> parse_tool_call_payload(const std::string& payload);

// Byte-stream state machine for tool-call blocks. Feed decoded token text
// in any chunking (including several tokens per MTP/EAGLE step); plain text
// passes through untouched, completed calls are returned separately and the
// raw tags never leak into the emitted text. Intercepts <tool_call>...</tool_call>
// blocks (JSON or <function=...> bodies) and bare <function=...>...</function>
// blocks (Qwen3.6 / Qwen4 style).
class ToolCallStreamParser {
public:
    struct Step {
        std::string text;                 // plain text to emit
        std::vector<ToolCall> completed;  // fully closed calls, in order
    };
    Step feed(const std::string& piece);
    // End of generation: releases held partial-tag bytes as plain text.
    // Incomplete call bodies are dropped (truncated generation).
    std::string flush();
    bool in_call() const { return mode_ == Mode::InCall || mode_ == Mode::InFunction; }
private:
    enum class Mode { Normal, InCall, InFunction };
    Mode mode_ = Mode::Normal;
    std::string hold_;      // suffix of normal text that may start a tag
    std::string call_buf_;  // raw bytes between <tool_call> / <function=...> and its close tag
};

// Render helpers for the Qwen XML templates.
std::string tools_block(const std::string& tools_json);  // "<tools>...</tools>\n" or "" (Qwen3, bare)
std::string tools_block_xml(const std::string& tools_json);  // "# Tools ..." official XML instruction (Qwen3.6/Qwen4)
void append_tool_calls(std::string& out, const std::vector<ToolCall>& calls);      // <tool_call> JSON blocks (Qwen3)
void append_tool_calls_xml(std::string& out, const std::vector<ToolCall>& calls);  // <function=...> blocks (Qwen3.6/Qwen4)

// JSON bodies of the two SSE chunks emitted for one streaming tool call:
// first the name (with empty arguments), then the complete arguments string.
// Each body is the part after the chunk head, i.e. `,\"choices\":[...]`.
std::pair<std::string, std::string> tool_call_chunk_bodies(size_t index, const std::string& id,
                                                           const std::string& name, const std::string& arguments);

int run_toolcall_selftest(std::string& report);

}  // namespace lb
