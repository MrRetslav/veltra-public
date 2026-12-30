#pragma once
#include <map>
#include <optional>
#include <set>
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

// What the parser needs from the request's `tools`: the declared function names and, per function, the parameters
// whose JSON schema asks for something other than a string. Only those XML values are read as JSON.
struct ToolSchema {
    std::map<std::string, std::set<std::string>> non_string;
    bool empty() const { return non_string.empty(); }
};
ToolSchema tool_schema(const std::string& tools_json);

// Parse one tool-call payload. Accepts the Qwen3 JSON form
// {"name":..., "arguments":...} and the Qwen3.6 / Qwen4 XML form
// <function=NAME><parameter=KEY>VALUE</parameter>...</function>.
// XML parameter values stay strings unless `schema` declares a non-string type and the value parses as JSON.
// With a schema, a call to an undeclared function is rejected.
std::optional<ToolCall> parse_tool_call_payload(const std::string& payload, const ToolSchema* schema = nullptr);

// Byte-stream state machine for tool-call blocks. Feed decoded token text
// in any chunking (including several tokens per MTP/EAGLE step). Completed calls
// are returned separately; everything that is not a valid call (a block that does
// not parse, an undeclared function, a truncated block) comes back as plain text.
class ToolCallStreamParser {
public:
    struct Step {
        std::string text;                 // plain text to emit
        std::vector<ToolCall> completed;  // fully closed calls, in order
    };
    ToolCallStreamParser() = default;
    explicit ToolCallStreamParser(ToolSchema schema) : schema_(std::move(schema)) {}
    Step feed(const std::string& piece);
    // End of generation: returns whatever is still held back, byte for byte.
    std::string flush();
    bool in_call() const { return mode_ != Mode::Normal; }
private:
    enum class Mode { Normal, InCall, InFunction };
    Mode mode_ = Mode::Normal;
    ToolSchema schema_;
    std::string hold_;      // suffix of normal text that may start a tag
    std::string open_;      // the <tool_call> / <tool_calls> tag that started the current block
    std::string call_buf_;  // raw bytes between the opening tag and its close tag
};

// JSON bodies of the two SSE chunks emitted for one streaming tool call:
// first the name (with empty arguments), then the complete arguments string.
// Each body is the part after the chunk head, i.e. `,\"choices\":[...]`.
std::pair<std::string, std::string> tool_call_chunk_bodies(size_t index, const std::string& id,
                                                           const std::string& name, const std::string& arguments);

int run_toolcall_selftest(std::string& report);

}  // namespace lb
