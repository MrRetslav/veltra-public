#include "toolcall.h"
#include <algorithm>
#include <string>
#include "chat_template.h"   // render selftest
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
std::optional<ToolCall> parse_xml_tool_call(const std::string& text, const ToolSchema* schema) {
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
        bool typed = false;
        if (schema) {
            const auto it = schema->non_string.find(name);
            typed = it != schema->non_string.end() && it->second.count(key);
        }
        lb::json::Value parsed;
        if (typed && lb::json::parse(value, &parsed)) obj.emplace_back(key, std::move(parsed));
        else obj.emplace_back(key, lb::json::Value(value));
        pos = p_close + std::string("</parameter>").size();
    }
    ToolCall tc;
    tc.name = name;
    tc.arguments = lb::json::Value(std::move(obj)).dump();
    return tc;
}

// True when the schema of one parameter allows only non-string JSON types.
bool wants_json(const lb::json::Value& p) {
    const lb::json::Value& t = p["type"];
    if (t.is_string()) return t.as_string() != "string";
    if (t.is_array()) {
        for (const auto& x : t.as_array())
            if (x.as_string() == "string") return false;
        return t.size() > 0;
    }
    for (const char* k : {"anyOf", "oneOf"}) {
        const lb::json::Value& alts = p[k];
        if (!alts.is_array() || alts.size() == 0) continue;
        for (const auto& a : alts.as_array())
            if (!wants_json(a)) return false;
        return true;
    }
    return false;   // no type given: keep the model's text as a string
}

}  // namespace

ToolSchema tool_schema(const std::string& tools_json) {
    ToolSchema out;
    lb::json::Value v;
    if (tools_json.empty() || !lb::json::parse(tools_json, &v) || !v.is_array()) return out;
    for (const auto& t : v.as_array()) {
        const lb::json::Value& fn = t["function"];
        const std::string name = fn["name"].as_string("");
        if (name.empty()) continue;
        std::set<std::string>& typed = out.non_string[name];
        for (const auto& kv : fn["parameters"]["properties"].as_object())
            if (wants_json(kv.second)) typed.insert(kv.first);
    }
    return out;
}

std::optional<ToolCall> parse_tool_call_payload(const std::string& payload, const ToolSchema* schema) {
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
        if (auto tc = parse_xml_tool_call(text, schema)) {
            if (schema && !schema->non_string.count(tc->name)) return std::nullopt;
            return tc;
        }
    lb::json::Value v;
    std::string err;
    if (!lb::json::parse(text, &v, &err) || !v.is_object()) return std::nullopt;
    const lb::json::Value* name = v.find("name");
    const lb::json::Value* args = v.find("arguments");
    if (!name || !name->is_string() || name->as_string().empty()) return std::nullopt;
    if (schema && !schema->non_string.count(name->as_string())) return std::nullopt;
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
                open_ = pos == p_call ? kOpen : kOpenPlural;
                call_buf_.clear();
                remaining = work.substr(pos + open_.size());
            } else {
                mode_ = Mode::InFunction;
                open_.clear();   // the marker itself is the start of the block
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
        const ToolSchema* schema = schema_.empty() ? nullptr : &schema_;
        if (auto tc = parse_tool_call_payload(body, schema)) out.completed.push_back(std::move(*tc));
        else out.text += open_ + call_buf_.substr(0, pos + close_tag.size());   // not a call: keep the text
        remaining = call_buf_.substr(pos + std::string(close_tag).size());
        call_buf_.clear();
        mode_ = Mode::Normal;
    }
    return out;
}

std::string ToolCallStreamParser::flush() {
    std::string out = mode_ == Mode::Normal ? hold_ : open_ + call_buf_;
    hold_.clear();
    open_.clear();
    mode_ = Mode::Normal;
    call_buf_.clear();
    return out;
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
        const ToolSchema typed = tool_schema(R"([{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{
            "count":{"type":"integer"},"verbose":{"type":"boolean"},"tags":{"type":"array"},"query":{"type":"string"},"id":{"type":"string"}}}}}])");
        const std::string raw =
            "<function=search><parameter=count>42</parameter><parameter=verbose>true</parameter>"
            "<parameter=tags>[\"a\",\"b\"]</parameter><parameter=query>\nhello\n</parameter>"
            "<parameter=id>007</parameter></function>";
        auto lit = parse_tool_call_payload(raw, &typed);
        check(lit && lit->arguments == R"({"count":42,"verbose":true,"tags":["a","b"],"query":"hello","id":"007"})",
              "XML types follow the schema; string parameters stay strings");
        auto untyped = parse_tool_call_payload("<function=write><parameter=content>{\"a\":1}</parameter></function>");
        check(untyped && untyped->arguments == R"({"content":"{\"a\":1}"})", "XML without a schema keeps JSON text as a string");
        check(!parse_tool_call_payload("<function=rm><parameter=x>1</parameter></function>", &typed), "undeclared function rejected");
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
    // Flush releases a partial tag; an incomplete or invalid block comes back as text.
    {
        ToolCallStreamParser p;
        auto s = p.feed("text <tool_call");
        check(s.text == "text " && p.flush() == "<tool_call", "flush releases partial tag");
        ToolCallStreamParser p2;
        p2.feed("<tool_call>{\"name\":\"x\",\"arguments\":{}");
        check(p2.flush() == "<tool_call>{\"name\":\"x\",\"arguments\":{}", "flush returns a truncated call as text");
        ToolCallStreamParser p3;
        auto s3 = p3.feed("a <tool_call> tag</tool_call> b");
        check(s3.completed.empty() && s3.text == "a <tool_call> tag</tool_call> b", "invalid block stays text");
        ToolCallStreamParser p4;
        auto s4 = p4.feed("x <");
        check(s4.text == "x " && p4.flush() == "<", "trailing < is not lost");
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
    // A truncated bare <function= block comes back as text.
    {
        ToolCallStreamParser p;
        p.feed("<function=bash><parameter=command>ls");
        check(p.flush() == "<function=bash><parameter=command>ls", "flush returns a truncated <function= block");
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
    // Rendering of a tool conversation (checked byte for byte against the official templates when written).
    {
        const std::string tools = R"([{"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])";
        lb::ChatMessage sys{"system", "You are helpful."};
        lb::ChatMessage user{"user", "List files"};
        lb::ChatMessage asst{"assistant", ""};
        asst.tool_calls.push_back({"call_1", "list_files", R"({"path":"."})"});
        lb::ChatMessage tool{"tool", "a.txt"};
        tool.tool_call_id = "call_1";
        for (const char* arch : {"qwen2", "chatml", "qwen3", "qwen35", "qwen4"}) {
            const std::string p = lb::render_chat_template(arch, {sys, user, asst, tool}, true, true, tools);
            const std::string a = arch;
            check(p.rfind("<|im_start|>system\n", 0) == 0 && p.find("< |") == std::string::npos,
                  "tools sit in a system turn, special tokens intact");
            check(p.find("\"name\": \"list_files\"") != std::string::npos, "tool definition in the prompt");
            check((a == "qwen35" || a == "qwen4") == (p.find("<function=list_files>\n<parameter=path>\n.\n</parameter>") != std::string::npos),
                  "XML history only for qwen3.6 / qwen4");
            check(p.find(a == "qwen4" ? "<|im_start|>tool\na.txt" : "<tool_response>\na.txt") != std::string::npos,
                  "tool result turn");
            const std::string plain = lb::render_chat_template(arch, {sys, user}, true, true);
            check(plain.find("# Tools") == std::string::npos, "no tools, no tool text");
        }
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
