#include "toolcall.h"
#include <algorithm>
#include <string>
#include "chat_template.h"
#include "json.h"

namespace lb {
namespace {

bool is_prefix_of(const std::string& s, const std::string& tag) {
    return s.size() <= tag.size() && tag.compare(0, s.size(), s) == 0;
}

// Qwen3.6 / Qwen4 XML form: <function=NAME> with zero or more
// <parameter=KEY>VALUE</parameter> children. One leading and one trailing
// newline immediately inside the parameter is stripped (Qwen's Jinja trim),
// internal newlines are preserved. Parameter values that parse as a JSON
// literal (number, boolean, array, object, null, quoted string) keep that
// type; anything else is kept verbatim as a JSON string.
std::optional<ToolCall> parse_xml_tool_call(const std::string& text) {
    const size_t open = text.find("<function=");
    if (open == std::string::npos) return std::nullopt;
    const size_t name_begin = open + std::string("<function=").size();
    const size_t name_end = text.find('>', name_begin);
    if (name_end == std::string::npos) return std::nullopt;
    const std::string name = text.substr(name_begin, name_end - name_begin);
    if (name.empty()) return std::nullopt;
    const size_t close = text.find("</function>", name_end);
    if (close == std::string::npos) return std::nullopt;
    const std::string body = text.substr(name_end + 1, close - name_end - 1);

    lb::json::Object obj;
    size_t pos = 0;
    while (true) {
        const size_t p_open = body.find("<parameter=", pos);
        if (p_open == std::string::npos) break;
        const size_t key_begin = p_open + std::string("<parameter=").size();
        const size_t key_end = body.find('>', key_begin);
        if (key_end == std::string::npos) break;
        const size_t p_close = body.find("</parameter>", key_end);
        if (p_close == std::string::npos) break;
        std::string value = body.substr(key_end + 1, p_close - key_end - 1);
        if (!value.empty() && value.front() == '\n') value.erase(value.begin());
        if (!value.empty() && value.back() == '\n') value.pop_back();
        const std::string key = body.substr(key_begin, key_end - key_begin);
        lb::json::Value parsed;
        if (lb::json::parse(value, &parsed)) obj.emplace_back(key, std::move(parsed));
        else obj.emplace_back(key, lb::json::Value(value));
        pos = p_close + std::string("</parameter>").size();
    }
    ToolCall tc;
    tc.name = name;
    tc.arguments = lb::json::Value(std::move(obj)).dump();
    return tc;
}

}  // namespace

std::optional<ToolCall> parse_tool_call_payload(const std::string& payload) {
    std::string text = payload;
    // Accept a full <tool_call>...</tool_call> or (plural alias) <tool_calls>...</tool_calls>
    // wrapper and unwrap it, so callers may pass either the whole block or the inner body.
    static const char* const opens[] = {"<tool_call>", "<tool_calls>"};
    static const char* const closes[] = {"</tool_call>", "</tool_calls>"};
    for (int i = 0; i < 2; ++i) {
        if (text.rfind(opens[i], 0) == 0) {
            const size_t close_pos = text.rfind(closes[i]);
            if (close_pos != std::string::npos &&
                close_pos + std::string(closes[i]).size() == text.size())
                text = text.substr(std::string(opens[i]).size(),
                                   close_pos - std::string(opens[i]).size());
            break;
        }
    }
    // Qwen3.6 / Qwen4 XML form first; fall back to the Qwen3 JSON form.
    if (text.find("<function=") != std::string::npos)
        if (auto tc = parse_xml_tool_call(text)) return tc;
    lb::json::Value v;
    std::string err;
    if (!lb::json::parse(text, &v, &err) || !v.is_object()) return std::nullopt;
    const lb::json::Value* name = v.find("name");
    const lb::json::Value* args = v.find("arguments");
    if (!name || !name->is_string() || name->as_string().empty()) return std::nullopt;
    ToolCall tc;
    tc.name = name->as_string();
    if (!args) {
        tc.arguments = "{}";
    } else if (args->is_string()) {
        // Keep the string verbatim (it is expected to be JSON; validate loosely:
        // a non-JSON string is kept as-is rather than dropped).
        tc.arguments = args->as_string();
    } else if (args->is_object() || args->is_array()) {
        tc.arguments = args->dump();
    } else {
        tc.arguments = args->dump();
    }
    return tc;
}

ToolCallStreamParser::Step ToolCallStreamParser::feed(const std::string& piece) {
    Step out;
    std::string remaining = piece;
    static constexpr const char* kOpen = "<tool_call>";
    static constexpr const char* kOpenPlural = "<tool_calls>";
    static constexpr const char* kClose = "</tool_call>";
    static constexpr const char* kClosePlural = "</tool_calls>";
    static constexpr const char* kOpenFunc = "<function=";
    static constexpr const char* kCloseFunc = "</function>";
    while (!remaining.empty()) {
        if (mode_ == Mode::Normal) {
            std::string work = hold_ + remaining;
            hold_.clear();
            const size_t p_call = work.find(kOpen);
            const size_t p_plural = work.find(kOpenPlural);
            const size_t p_func = work.find(kOpenFunc);
            // Take the earliest opener; a bare <function= may precede <tool_call>,
            // and Qwen4 sometimes emits the plural <tool_calls> alias.
            const size_t pos = std::min({p_call, p_plural, p_func});
            if (pos == std::string::npos) {
                // Hold back a trailing suffix that could still grow into any tag.
                size_t hold_from = work.size();
                const size_t max_len = std::max({std::string(kOpen).size(), std::string(kOpenPlural).size(),
                                                 std::string(kOpenFunc).size()}) - 1;
                for (size_t len = std::min(work.size(), max_len); len > 0; --len) {
                    if (is_prefix_of(work.substr(work.size() - len), kOpen) ||
                        is_prefix_of(work.substr(work.size() - len), kOpenPlural) ||
                        is_prefix_of(work.substr(work.size() - len), kOpenFunc)) { hold_from = work.size() - len; break; }
                }
                out.text += work.substr(0, hold_from);
                hold_ = work.substr(hold_from);
                return out;
            }
            out.text += work.substr(0, pos);
            if (pos == p_call || pos == p_plural) {
                mode_ = Mode::InCall;
                call_buf_.clear();
                remaining = work.substr(pos + std::string(pos == p_call ? kOpen : kOpenPlural).size());
            } else {
                mode_ = Mode::InFunction;
                call_buf_ = kOpenFunc;  // keep the marker: the XML parser needs <function=...
                remaining = work.substr(pos + std::string(kOpenFunc).size());
            }
            continue;
        }
        // InCall / InFunction: buffer until the matching close tag, then resume Normal.
        // InCall accepts either </tool_call> or the plural </tool_calls> (whichever first).
        std::string close_tag;
        size_t pos = std::string::npos;
        if (mode_ == Mode::InFunction) {
            close_tag = kCloseFunc;
            call_buf_ += remaining;
            pos = call_buf_.find(kCloseFunc);
        } else {
            call_buf_ += remaining;
            const size_t c1 = call_buf_.find(kClose);
            const size_t c2 = call_buf_.find(kClosePlural);
            pos = std::min(c1, c2);
            close_tag = (pos == c1) ? kClose : kClosePlural;
        }
        if (pos == std::string::npos) return out;
        // InFunction keeps the whole <function=...>...</function> block; InCall
        // passes only the inner body (which may itself be an XML <function=...> block).
        const std::string body = (mode_ == Mode::InFunction)
            ? call_buf_.substr(0, pos + std::string(close_tag).size())
            : call_buf_.substr(0, pos);
        if (auto tc = parse_tool_call_payload(body)) out.completed.push_back(std::move(*tc));
        remaining = call_buf_.substr(pos + std::string(close_tag).size());
        call_buf_.clear();
        mode_ = Mode::Normal;
    }
    return out;
}

std::string ToolCallStreamParser::flush() {
    std::string out = hold_;
    hold_.clear();
    // Drop incomplete call body (truncated generation).
    mode_ = Mode::Normal;
    call_buf_.clear();
    return out;
}

namespace {
// One re-dumped JSON object per line for a valid tools array; "" if the array
// is empty or the JSON does not parse.
std::string tools_lines(const std::string& tools_json) {
    if (tools_json.empty()) return "";
    lb::json::Value v;
    std::string err;
    if (!lb::json::parse(tools_json, &v, &err) || !v.is_array() || v.size() == 0) return "";
    std::string lines;
    for (size_t i = 0; i < v.size(); ++i) lines += v[i].dump() + "\n";
    return lines;
}
}  // namespace

std::string tools_block(const std::string& tools_json) {
    // Qwen3's trained format is one JSON object per line inside <tools>, not a
    // JSON array: parse and re-dump each element separately.
    const std::string lines = tools_lines(tools_json);
    if (lines.empty()) return "";
    return "<tools>\n" + lines + "</tools>\n";
}

std::string tools_block_xml(const std::string& tools_json) {
    // Qwen's official XML function-calling instruction for qwen4 / qwen3.6:
    // same one-object-per-line <tools> block, followed by the <function=...>
    // format the model is trained to emit instead of the Qwen3 JSON form.
    const std::string lines = tools_lines(tools_json);
    if (lines.empty()) return "";
    return "# Tools\nYou have access to the following functions:\n<tools>\n" + lines + "</tools>\n" +
           "If you choose to call a function ONLY reply in the following format with no suffix:\n"
           "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n";
}

void append_tool_calls(std::string& out, const std::vector<ToolCall>& calls) {
    for (const ToolCall& c : calls) {
        out += "<tool_call>\n";
        out += "{\"name\":" + lb::json::Value(c.name).dump() + ",\"arguments\":" +
               lb::json::Value(c.arguments).dump() + "}";
        out += "\n</tool_call>";
    }
}

void append_tool_calls_xml(std::string& out, const std::vector<ToolCall>& calls) {
    for (const ToolCall& c : calls) {
        out += "<function=" + c.name + ">\n";
        lb::json::Value v;
        if (lb::json::parse(c.arguments, &v) && v.is_object()) {
            for (const auto& kv : v.as_object()) {
                out += "<parameter=" + kv.first + ">\n";
                out += kv.second.is_string() ? kv.second.as_string() : kv.second.dump();
                out += "\n</parameter>\n";
            }
        } else {
            // Arguments are not a JSON object: keep them whole under one parameter.
            out += "<parameter=arguments>\n" + c.arguments + "\n</parameter>\n";
        }
        out += "</function>\n";
    }
}

std::pair<std::string, std::string> tool_call_chunk_bodies(size_t index, const std::string& id,
                                                           const std::string& name, const std::string& arguments) {
    const std::string idx = std::to_string(index);
    const std::string first = ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + idx + ",\"id\":" +
                              lb::json::Value(id).dump() + ",\"type\":\"function\",\"function\":{\"name\":" +
                              lb::json::Value(name).dump() + ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}";
    const std::string second = ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + idx +
                               ",\"function\":{\"arguments\":" + lb::json::Value(arguments).dump() +
                               "}}]},\"finish_reason\":null}]}";
    return {first, second};
}

int run_toolcall_selftest(std::string& report) {
    int failures = 0;
    int checks = 0;
    auto check = [&](bool ok, const char* what) {
        ++checks;
        if (!ok) { report += "FAIL: toolcall: " + std::string(what) + "\n"; ++failures; }
    };
    // Payload parsing: object arguments, string arguments.
    {
        auto tc = parse_tool_call_payload(R"({"name":"read_file","arguments":{"path":"a.txt"}})");
        check(tc && tc->name == "read_file" && tc->arguments == R"({"path":"a.txt"})", "payload object arguments");
        auto tc2 = parse_tool_call_payload(R"({"name":"f","arguments":"{\"x\":1}"})");
        check(tc2 && tc2->arguments == R"({"x":1})", "payload string arguments");
        check(!parse_tool_call_payload("{}"), "payload missing name rejected");
        check(!parse_tool_call_payload("not json"), "payload invalid JSON rejected");
    }
    // Qwen3.6 / Qwen4 XML: wrapped <tool_call> + bare <function=...>, one newline
    // stripped on each side of a parameter, internal newlines preserved.
    {
        auto wrapped = parse_tool_call_payload(
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la /workspace\n</parameter>\n</function>\n</tool_call>");
        check(wrapped && wrapped->name == "bash" && wrapped->arguments == R"({"command":"ls -la /workspace"})",
              "XML wrapped <tool_call> extraction");
        auto bare = parse_tool_call_payload(
            "<function=bash><parameter=command>\nls -la /workspace\n</parameter></function>");
        check(bare && bare->name == "bash" && bare->arguments == R"({"command":"ls -la /workspace"})",
              "XML bare <function=...> extraction");
        auto edit = parse_tool_call_payload(
            "<function=edit><parameter=path>\nsrc/main.cpp\n</parameter>"
            "<parameter=content>\nline1\nline2\n</parameter></function>");
        check(edit && edit->name == "edit" &&
                  edit->arguments == R"({"path":"src/main.cpp","content":"line1\nline2"})",
              "XML multi-parameter with internal newlines");
        auto lit = parse_tool_call_payload(
            "<function=search><parameter=count>42</parameter><parameter=verbose>true</parameter>"
            "<parameter=tags>[\"a\",\"b\"]</parameter><parameter=query>\nhello\n</parameter></function>");
        check(lit && lit->arguments == R"({"count":42,"verbose":true,"tags":["a","b"],"query":"hello"})",
              "XML parameter JSON literals keep type, plain text stays string");
        check(!parse_tool_call_payload("<function=bash><parameter=command>ls</parameter>"), "XML missing </function> rejected");
        check(!parse_tool_call_payload("<function=><parameter=x>1</parameter></function>"), "XML empty function name rejected");
    }
    // Streaming: split open tag and split close tag across feeds.
    {
        ToolCallStreamParser p;
        auto s1 = p.feed("Hello <to");
        check(s1.text == "Hello " && s1.completed.empty(), "split open tag holds suffix");
        auto s2 = p.feed("ol_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</to");
        check(s2.text.empty() && s2.completed.empty(), "in-call buffers body");
        auto s3 = p.feed("ol_call> done");
        check(s3.completed.size() == 1 && s3.completed[0].name == "f" &&
              s3.completed[0].arguments == R"({"a":1})" && s3.text == " done", "split close tag completes call");
        check(!p.in_call(), "parser returns to normal after call");
    }
    // Two calls in one feed, plain text between.
    {
        ToolCallStreamParser p;
        auto s = p.feed("<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call> mid "
                         "<tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>");
        check(s.completed.size() == 2 && s.text == " mid ", "two calls in one feed");
    }
    // Flush releases a partial tag; incomplete call is dropped.
    {
        ToolCallStreamParser p;
        auto s = p.feed("text <tool_call");
        check(s.text == "text " && p.flush() == "<tool_call", "flush releases partial tag");
        ToolCallStreamParser p2;
        p2.feed("<tool_call>{\"name\":\"x\",\"arguments\":{}");
        check(p2.flush().empty(), "flush drops incomplete call");
    }
    // Streaming bare <function=...> split across feeds (Qwen3.6 / Qwen4 style):
    // no raw tags leak into text, completed calls carry parsed arguments.
    {
        ToolCallStreamParser p;
        auto s1 = p.feed("Running <func");
        check(s1.text == "Running " && s1.completed.empty() && !p.in_call(), "bare <function= holds partial open tag");
        auto s2 = p.feed("tion=bash><parameter=command>\nls -la /work");
        check(s2.text.empty() && s2.completed.empty() && p.in_call(), "bare <function= buffers body");
        auto s3 = p.feed("space\n</parameter></func");
        check(s3.text.empty() && s3.completed.empty(), "split </function> stays buffered");
        auto s4 = p.feed("tion> done");
        check(s4.completed.size() == 1 && s4.completed[0].name == "bash" &&
                  s4.completed[0].arguments == R"({"command":"ls -la /workspace"})" && s4.text == " done" &&
                  !p.in_call(),
              "bare <function= completes with parsed arguments");
    }
    // Streaming <tool_call> wrapping an XML <function=...> body.
    {
        ToolCallStreamParser p;
        auto s = p.feed("<tool_call>\n<function=edit>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call> ok");
        check(s.completed.size() == 1 && s.completed[0].name == "edit" &&
                  s.completed[0].arguments == R"({"path":"a.txt"})" && s.text == " ok",
              "<tool_call> wrapping <function=...> parses as XML");
        check(s.text.find("<function=") == std::string::npos && s.text.find("<parameter=") == std::string::npos,
              "XML streaming leaks no raw tags into text");
    }
    // Flush drops an incomplete bare <function= block.
    {
        ToolCallStreamParser p;
        p.feed("<function=bash><parameter=command>ls");
        check(p.flush().empty(), "flush drops incomplete <function= block");
    }
    // Streaming <tool_calls> (plural alias) split across feeds: no leak, parsed.
    {
        ToolCallStreamParser p;
        auto s1 = p.feed("Run <tool_c");
        check(s1.text == "Run " && s1.completed.empty() && !p.in_call(), "plural <tool_calls> holds partial open tag");
        auto s2 = p.feed("alls>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_");
        check(s2.text.empty() && s2.completed.empty() && p.in_call(), "plural <tool_calls> buffers until close");
        auto s3 = p.feed("calls> tail");
        check(s3.completed.size() == 1 && s3.completed[0].name == "bash" &&
                  s3.completed[0].arguments == R"({"command":"ls"})" && s3.text == " tail",
              "plural <tool_calls> completes with parsed XML arguments");
    }
    // Streaming <tool_calls> wrapping a JSON body, closed with the plural tag.
    {
        ToolCallStreamParser p;
        auto s = p.feed("<tool_calls>{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":2}\"}</tool_calls> done");
        check(s.completed.size() == 1 && s.completed[0].name == "f" && s.text == " done",
              "<tool_calls> wrapping JSON parses cleanly");
    }
    // Non-streaming parse of full plural-wrapped blocks (XML and JSON bodies).
    {
        auto xml = parse_tool_call_payload(
            "<tool_calls>\n<function=bash>\n<parameter=command>\nls -la /workspace\n</parameter>\n</function>\n</tool_calls>");
        check(xml && xml->name == "bash" && xml->arguments == R"({"command":"ls -la /workspace"})",
              "<tool_calls> plural wrapper parses XML body");
        auto js = parse_tool_call_payload(
            "<tool_calls>{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":3}\"}</tool_calls>");
        check(js && js->name == "f" && js->arguments == R"({"x":3})",
              "<tool_calls> plural wrapper parses JSON body");
    }
    // Render helpers.
    {
        // One JSON object per line inside <tools> (Qwen3's trained format), not an array.
        const std::string one = tools_block(R"([{"type":"function","function":{"name":"bash"}},{"type":"function","function":{"name":"read"}}])");
        check(one == "<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"bash\"}}\n"
                     "{\"type\":\"function\",\"function\":{\"name\":\"read\"}}\n</tools>\n",
              "tools_block renders one object per line");
        check(tools_block("[]").empty(), "tools_block empty for empty array");
        check(tools_block("").empty(), "tools_block empty when no tools");
        std::string out;
        append_tool_calls(out, {{"call_1", "f", R"({"x":1})"}});
        check(out.find("<tool_call>\n{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\"}\n</tool_call>") != std::string::npos,
              "append_tool_calls emits JSON block");
        std::string xml;
        append_tool_calls_xml(xml, {{"call_1", "bash", R"({"command":"ls -la /workspace"})"}});
        check(xml == "<function=bash>\n<parameter=command>\nls -la /workspace\n</parameter>\n</function>\n",
              "append_tool_calls_xml emits Qwen4 XML block");
    }
    // Render: tools block + assistant tool_calls history + tool response.
    {
        lb::ChatMessage sys{"system", "You are helpful."};
        lb::ChatMessage user{"user", "List files"};
        lb::ChatMessage asst{"assistant", ""};
        asst.tool_calls.push_back({"call_1", "list_files", R"({"path":"."})"});
        lb::ChatMessage tool{"tool", "a.txt"};
        tool.tool_call_id = "call_1";
        const std::string prompt = lb::render_chat_template("qwen3", {sys, user, asst, tool}, true, true,
                                                            R"([{"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])");
        check(prompt.find("<tools>") != std::string::npos && prompt.find("\"name\":\"list_files\"") != std::string::npos,
              "render emits <tools> block");
        check(prompt.find("<tool_call>") != std::string::npos && prompt.find(R"("name":"list_files")") != std::string::npos,
              "render emits assistant <tool_call>");
        check(prompt.find("<tool_response>") != std::string::npos, "render emits <tool_response> for tool role");
    }
    // qwen4 / qwen3.6 history: assistant tool calls use the XML <function=...> form,
    // <tools> stays the same one-object-per-line JSON block.
    {
        lb::ChatMessage sys{"system", "You are helpful."};
        lb::ChatMessage user{"user", "List files"};
        lb::ChatMessage asst{"assistant", ""};
        asst.tool_calls.push_back({"call_1", "list_files", R"({"path":"."})"});
        lb::ChatMessage tool{"tool", "a.txt"};
        tool.tool_call_id = "call_1";
        const std::string prompt = lb::render_chat_template("qwen4", {sys, user, asst, tool}, true, false,
                                                            R"([{"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])");
        check(prompt.find("<tools>") != std::string::npos && prompt.find("\"name\":\"list_files\"") != std::string::npos,
              "qwen4 render emits <tools> block");
        check(prompt.find("<function=list_files>") != std::string::npos &&
                  prompt.find("<parameter=path>\n.\n</parameter>") != std::string::npos &&
                  prompt.find("<tool_call>\n{\"name\"") == std::string::npos,
              "qwen4 render uses XML <function=...> history (no JSON history form)");
        // The <tools> block carries Qwen's official XML function-calling instruction.
        check(prompt.find("# Tools\nYou have access to the following functions:\n<tools>") != std::string::npos &&
                  prompt.find("If you choose to call a function ONLY reply in the following format with no suffix:\n"
                              "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
                              "</parameter>\n</function>\n</tool_call>") != std::string::npos,
              "qwen4 <tools> prompt includes the XML function-calling instruction");
        // qwen35 (Qwen3.6) gets the same XML instruction.
        const std::string prompt35 = lb::render_chat_template("qwen35", {sys, user}, true, false,
            R"([{"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])");
        check(prompt35.find("<function=example_function_name>") != std::string::npos &&
                  prompt35.find("<parameter=example_parameter_1>") != std::string::npos,
              "qwen35 <tools> prompt includes the XML function-calling instruction");
        // qwen3 keeps the bare <tools> block: no instruction header.
        const std::string prompt3 = lb::render_chat_template("qwen3", {sys, user}, true, false,
            R"([{"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])");
        check(prompt3.rfind("<tools>\n", 0) == 0 && prompt3.find("# Tools") == std::string::npos &&
                  prompt3.find("<function=example_function_name>") == std::string::npos,
              "qwen3 <tools> prompt stays the bare block (no XML instruction)");
    }
    // Non-streaming extraction in one feed: call separated from surrounding text.
    {
        ToolCallStreamParser p;
        auto s = p.feed("<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a\"}}</tool_call> done");
        check(s.completed.size() == 1 && s.completed[0].name == "read_file" &&
              s.completed[0].arguments == R"({"path":"a"})" && s.text == " done",
              "single call extraction keeps text separate");
    }
    // SSE chunk bodies for a streaming tool call (the shape Reply sends).
    {
        const auto bodies = lb::tool_call_chunk_bodies(0, "call_1", "read_file", R"({"path":"a"})");
        check(bodies.first.find(R"("index":0)") != std::string::npos &&
                  bodies.first.find(R"("id":"call_1")") != std::string::npos &&
                  bodies.first.find(R"("type":"function")") != std::string::npos &&
                  bodies.first.find(R"("name":"read_file")") != std::string::npos &&
                  bodies.first.find(R"("arguments":"")") != std::string::npos,
              "SSE first chunk carries id/type/name");
        check(bodies.second.find(R"("index":0)") != std::string::npos &&
                  bodies.second.find(R"("arguments":"{\"path\":\"a\"}")") != std::string::npos,
              "SSE second chunk carries arguments");
        // Whole-chunk JSON must parse: a missing closing brace once made pi reject every
        // streaming chunk ("malformed server-sent event JSON"). Bodies are fragments; wrap
        // them in a chunk head like Reply does.
        const std::string head = R"({"id":"chatcmpl-x","object":"chat.completion.chunk","created":1,"model":"m")";
        lb::json::Value v1, v2;
        std::string err;
        check(lb::json::parse(head + bodies.first, &v1, &err) && v1.is_object() &&
                  v1["choices"].is_array() &&
                  v1["choices"][std::size_t(0)]["delta"]["tool_calls"][std::size_t(0)]["id"].as_string() == "call_1",
              "SSE first chunk is well-formed JSON");
        check(lb::json::parse(head + bodies.second, &v2, &err) && v2.is_object() &&
                  v2["choices"][std::size_t(0)]["delta"]["tool_calls"][std::size_t(0)]["function"]["arguments"].as_string() ==
                      R"({"path":"a"})",
              "SSE second chunk is well-formed JSON");
        check(bodies.first.find("<tool_call>") == std::string::npos &&
                  bodies.second.find("<tool_call>") == std::string::npos,
              "SSE chunks never leak raw <tool_call> tags");
    }
    report += "toolcall selftest: " + std::to_string(checks - failures) + "/" + std::to_string(checks) + " checks passed\n";
    return failures;
}

}  // namespace lb
