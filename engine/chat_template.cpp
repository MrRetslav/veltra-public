#include "chat_template.h"
#include "json.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace lb {
namespace {

// Python str.strip() / jinja `trim`: strips Unicode whitespace on both ends.
size_t ws_len_at(const std::string& s, size_t i) {  // length of a whitespace char starting at i, else 0
    unsigned char c = s[i];
    if (c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F)) return 1;
    if (c == 0xC2 && i + 1 < s.size() && ((unsigned char)s[i + 1] == 0x85 || (unsigned char)s[i + 1] == 0xA0)) return 2;
    if (c == 0xE1 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x9A && (unsigned char)s[i + 2] == 0x80) return 3;
    if (c == 0xE2 && i + 2 < s.size()) {
        unsigned char b = s[i + 1], d = s[i + 2];
        if (b == 0x80 && ((d >= 0x80 && d <= 0x8A) || d == 0xA8 || d == 0xA9 || d == 0xAF)) return 3;
        if (b == 0x81 && d == 0x9F) return 3;
    }
    if (c == 0xE3 && i + 2 < s.size() && (unsigned char)s[i + 1] == 0x80 && (unsigned char)s[i + 2] == 0x80) return 3;
    return 0;
}

std::string py_strip(const std::string& s) {
    size_t b = 0;
    while (b < s.size()) {
        size_t l = ws_len_at(s, b);
        if (!l) break;
        b += l;
    }
    size_t e = s.size();
    while (e > b) {
        size_t st = e - 1;  // start of the last UTF-8 char
        while (st > b && ((unsigned char)s[st] & 0xC0) == 0x80) --st;
        size_t l = ws_len_at(s, st);
        if (!l || st + l != e) break;
        e = st;
    }
    return s.substr(b, e - b);
}

std::string strip_nl(const std::string& s, bool left, bool right) {
    size_t b = 0, e = s.size();
    if (left) while (b < e && s[b] == '\n') ++b;
    if (right) while (e > b && s[e - 1] == '\n') --e;
    return s.substr(b, e - b);
}

bool starts_with(const std::string& s, const char* p) { return s.compare(0, strlen(p), p) == 0; }
bool ends_with(const std::string& s, const char* p) {
    size_t n = strlen(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

std::string render_qwen3(const std::vector<ChatMessage>& msgs, bool gen, bool thinking) {
    std::string out;
    const long n = static_cast<long>(msgs.size());
    if (n > 0 && msgs[0].role == "system") out += "<|im_start|>system\n" + msgs[0].content + "<|im_end|>\n";
    long last_query = n - 1;
    for (long i = n - 1; i >= 0; --i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "user" && !(starts_with(m.content, "<tool_response>") && ends_with(m.content, "</tool_response>"))) {
            last_query = i;
            break;
        }
    }
    for (long i = 0; i < n; ++i) {
        const ChatMessage& m = msgs[i];
        std::string content = m.content;
        if (m.role == "user" || (m.role == "system" && i != 0)) {
            out += "<|im_start|>" + m.role + "\n" + content + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            std::string reasoning;
            size_t tp = content.find("</think>");
            if (tp != std::string::npos) {
                // reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
                std::string head = strip_nl(content.substr(0, tp), false, true);
                size_t ot = head.rfind("<think>");
                if (ot != std::string::npos) head = head.substr(ot + 7);
                reasoning = strip_nl(head, true, false);
                // content = content.split('</think>')[-1].lstrip('\n')
                size_t lt = content.rfind("</think>");
                content = strip_nl(content.substr(lt + 8), true, false);
            }
            if (i > last_query && (i == n - 1 || !reasoning.empty())) {
                out += "<|im_start|>" + m.role + "\n<think>\n" + strip_nl(reasoning, true, true) + "\n</think>\n\n" +
                       strip_nl(content, true, false);
            } else {
                out += "<|im_start|>" + m.role + "\n" + content;
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i == 0 || msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + content + "\n</tool_response>";
            if (i == n - 1 || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        }
    }
    if (gen) {
        out += "<|im_start|>assistant\n";
        if (!thinking) out += "<think>\n\n</think>\n\n";
    }
    return out;
}

std::string render_qwen2(const std::vector<ChatMessage>& msgs, bool gen) {
    std::string out;
    if (!msgs.empty() && msgs[0].role == "system")
        out += "<|im_start|>system\n" + msgs[0].content + "<|im_end|>\n";
    else
        out += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
    const size_t n = msgs.size();
    for (size_t i = 0; i < n; ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "user" || m.role == "assistant" || (m.role == "system" && i != 0)) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i == 0 || msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (i == n - 1 || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        }
    }
    if (gen) out += "<|im_start|>assistant\n";
    return out;
}

// Qwen3 "Instruct-2507" template (also the tiny test models): plain ChatML, NO default system prompt, NO <think> handling.
std::string render_chatml(const std::vector<ChatMessage>& msgs, bool gen) {
    std::string out;
    const size_t n = msgs.size();
    for (size_t i = 0; i < n; ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "user" || m.role == "assistant" || m.role == "system") {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i == 0 || msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (i == n - 1 || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        }
    }
    if (gen) out += "<|im_start|>assistant\n";
    return out;
}

// GraniteForCausalLM chat template (jinja) without tools: a system turn is always emitted (empty without a system message), history
// assistant turns lose their reasoning, no BOS. enable_thinking=false prefills a closed, empty think block ("<think></think>").
std::string render_granite(const std::vector<ChatMessage>& msgs, bool gen, bool thinking) {
    const size_t first = !msgs.empty() && msgs[0].role == "system" ? 1 : 0;
    std::string out = "<|im_start|>system\n" + (first ? msgs[0].content : std::string()) + "<|im_end|>\n";
    long last_user = -1;
    for (size_t i = first; i < msgs.size(); ++i)
        if (msgs[i].role == "user") last_user = static_cast<long>(i);
    for (size_t i = first; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "assistant") {
            std::string c = m.content;
            if (c.find("<think>") == std::string::npos && c.find("</think>") == std::string::npos) c = "<think></think>" + c;
            if (static_cast<long>(i) < last_user && c.find("<think>") != std::string::npos && c.find("</think>") != std::string::npos)
                c = "<think></think>" + c.substr(c.rfind("</think>") + 8);
            out += "<|im_start|>assistant\n" + py_strip(c) + "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i > first && msgs[i - 1].role != "tool") out += "<|im_start|>user\n";
            out += "<tool_response>\n" + m.content + "\n</tool_response>\n";
            if (i + 1 == msgs.size() || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    if (gen) out += thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>";
    return out;
}

std::string render_llama3(const std::vector<ChatMessage>& msgs, bool gen) {
    std::string out;
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (i == 0) out += "<|begin_of_text|>";
        out += "<|start_header_id|>" + msgs[i].role + "<|end_header_id|>\n\n" + py_strip(msgs[i].content) + "<|eot_id|>";
    }
    if (gen) out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return out;
}

// ---- tool conversations -------------------------------------------------------------------------
// Follows the official templates (Qwen2.5, Qwen3, Qwen3.6, Qwen4): tool definitions in the system turn, the model's
// own call format in the history, JSON written like Python's json.dumps (the form the models were trained on).

std::string py_json(const json::Value& v) {
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) out += (i ? ", " : "") + py_json(v[i]);
        return out + "]";
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto& kv : v.as_object()) {
            if (!first) out += ", ";
            first = false;
            json::Value::escape_to(out, kv.first);
            out += ": " + py_json(kv.second);
        }
        return out + "}";
    }
    if (v.type() == json::Value::Type::Double) {   // shortest form that reads back to the same number
        char buf[40];
        for (int p = 1; p <= 17; ++p) {
            std::snprintf(buf, sizeof buf, "%.*g", p, v.as_double());
            if (std::strtod(buf, nullptr) == v.as_double()) break;
        }
        std::string s = buf;
        if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
        return s;
    }
    return v.dump();
}

std::string trim_ws(const std::string& s) {
    const size_t b = s.find_first_not_of(" \t\r\n\f\v");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t\r\n\f\v") - b + 1);
}

bool has_tool_turns(const std::vector<ChatMessage>& msgs) {
    for (const ChatMessage& m : msgs)
        if (m.role == "tool" || !m.tool_calls.empty()) return true;
    return false;
}

std::string xml_call(const ToolCall& c) {
    std::string out = "<tool_call>\n<function=" + c.name + ">\n";
    json::Value args;
    if (json::parse(c.arguments, &args) && args.is_object()) {
        for (const auto& kv : args.as_object())
            out += "<parameter=" + kv.first + ">\n" + (kv.second.is_string() ? kv.second.as_string() : py_json(kv.second)) + "\n</parameter>\n";
    } else if (!trim_ws(c.arguments).empty()) {
        out += "<parameter=arguments>\n" + c.arguments + "\n</parameter>\n";   // not an object: keep it whole
    }
    return out + "</function>\n</tool_call>";
}

std::string json_call(const ToolCall& c, bool verbatim) {
    std::string args = c.arguments;
    json::Value v;
    if (!verbatim && json::parse(c.arguments, &v)) args = py_json(v);
    return "<tool_call>\n{\"name\": \"" + c.name + "\", \"arguments\": " + args + "}\n</tool_call>";
}

// Qwen4 orders a run of tool results like the calls they answer, when every id resolves.
std::vector<ChatMessage> order_tool_results(std::vector<ChatMessage> msgs) {
    std::vector<std::string> ids;
    for (size_t i = 0; i < msgs.size();) {
        if (msgs[i].role != "tool") {
            if (msgs[i].role == "assistant") {
                ids.clear();
                for (const ToolCall& c : msgs[i].tool_calls) ids.push_back(c.id);
            }
            ++i;
            continue;
        }
        size_t end = i;
        std::vector<std::pair<size_t, ChatMessage>> run;
        bool all = true;
        for (; end < msgs.size() && msgs[end].role == "tool"; ++end) {
            const auto it = std::find(ids.begin(), ids.end(), msgs[end].tool_call_id);
            all = all && !msgs[end].tool_call_id.empty() && it != ids.end();
            run.emplace_back(static_cast<size_t>(it - ids.begin()), msgs[end]);
        }
        if (all) {
            std::stable_sort(run.begin(), run.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t k = 0; k < run.size(); ++k) msgs[i + k] = run[k].second;
        }
        i = end;
    }
    return msgs;
}

std::string render_tool_chat(const std::string& arch, const std::vector<ChatMessage>& messages, bool gen, bool thinking,
                             const std::string& tools_json) {
    const bool q36 = arch == "qwen35", q4 = arch == "qwen4", q3 = arch == "qwen3";
    const bool q25 = !q36 && !q4 && !q3 && arch != "chatml";
    const std::vector<ChatMessage> msgs = q4 ? order_tool_results(messages) : messages;
    const long n = static_cast<long>(msgs.size());

    std::string tools;   // one definition per line, each preceded by a newline
    json::Value list;
    if (!tools_json.empty() && json::parse(tools_json, &list) && list.is_array())
        for (const auto& t : list.as_array()) tools += "\n" + py_json(t);

    const std::string sys = n > 0 && msgs[0].role == "system" ? msgs[0].content : "";
    const bool has_sys = n > 0 && msgs[0].role == "system";
    const char* kDefaultSys = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    static const char* const kJsonHint =
        "\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
    static const char* const kJsonIntro =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";

    std::string out;
    if (q4) {
        out += std::string("<|im_start|>system\nReasoning effort is set to ") + (thinking ? "high." : "off.");
        if (!tools.empty())
            out += std::string("\n\n") + kJsonIntro + tools + "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                   "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        out += "<|im_end|>\n";
    } else if (q36) {
        const std::string s = trim_ws(sys);
        if (!tools.empty()) {
            out += "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>" + tools + "\n</tools>"
                   "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                   "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                   "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                   "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
                   "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                   "- Required parameters MUST be specified\n"
                   "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                   "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                   "</IMPORTANT>";
            if (!s.empty()) out += "\n\n" + s;
            out += "<|im_end|>\n";
        } else if (has_sys) {
            out += "<|im_start|>system\n" + s + "<|im_end|>\n";
        }
    } else if (!tools.empty()) {
        out += "<|im_start|>system\n";
        if (q25) out += (has_sys ? sys : std::string(kDefaultSys)) + "\n\n";
        else if (has_sys) out += sys + "\n\n";
        out += kJsonIntro + tools + "\n</tools>" + kJsonHint + "<|im_end|>\n";
    } else if (has_sys || q25) {
        out += "<|im_start|>system\n" + (has_sys ? sys : std::string(kDefaultSys)) + "<|im_end|>\n";
    }

    long last_query = n - 1;
    for (long i = n - 1; i >= 0; --i) {
        const ChatMessage& m = msgs[i];
        const std::string c = q36 ? trim_ws(m.content) : m.content;
        if (m.role == "user" && !(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
            last_query = i;
            break;
        }
    }

    for (long i = has_sys && !q4 ? 1 : 0; i < n; ++i) {   // Qwen4 keeps its own header turn and renders the system message after it
        const ChatMessage& m = msgs[i];
        std::string content = q36 ? trim_ws(m.content) : m.content;
        if (m.role == "assistant") {
            std::string reasoning;
            if (q4) content = trim_ws(content);
            const size_t lt = q25 || arch == "chatml" ? std::string::npos : content.rfind("</think>");
            if (lt != std::string::npos) {
                std::string head = strip_nl(content.substr(0, content.find("</think>")), false, true);
                const size_t ot = head.rfind("<think>");
                if (ot != std::string::npos) head = head.substr(ot + 7);
                reasoning = strip_nl(head, true, false);
                content = strip_nl(content.substr(lt + 8), true, false);
            }
            if (q4) {
                reasoning = trim_ws(reasoning);
                content = trim_ws(content);
                out += "<|im_start|>assistant\n<think>" + (!thinking && reasoning.empty() ? std::string() : reasoning) + "</think>" + content;
                for (const ToolCall& c : m.tool_calls) out += xml_call(c);
            } else if (q36) {
                out += "<|im_start|>assistant\n";
                if (i > last_query) out += "<think>\n" + trim_ws(reasoning) + "\n</think>\n\n";
                out += content;
                for (size_t k = 0; k < m.tool_calls.size(); ++k)
                    out += (k ? "\n" : trim_ws(content).empty() ? "" : "\n\n") + xml_call(m.tool_calls[k]);
            } else if (q25) {
                out += "<|im_start|>assistant";
                if (m.tool_calls.empty() || !content.empty()) out += "\n" + content;
                for (const ToolCall& c : m.tool_calls) out += "\n" + json_call(c, false);
            } else {
                out += "<|im_start|>assistant\n";
                if (q3 && i > last_query && (i == n - 1 || !reasoning.empty()))
                    out += "<think>\n" + strip_nl(reasoning, true, true) + "\n</think>\n\n" + strip_nl(content, true, false);
                else
                    out += content;
                for (size_t k = 0; k < m.tool_calls.size(); ++k)
                    out += (k || !content.empty() ? "\n" : "") + json_call(m.tool_calls[k], true);
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (q4) {
                out += "<|im_start|>tool\n" + content + "\n<|im_end|>\n";
                continue;
            }
            if (i == 0 || msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + content + "\n</tool_response>";
            if (i == n - 1 || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + (m.role == "developer" ? std::string("system") : m.role) + "\n" + content + "<|im_end|>\n";
        }
    }
    if (gen) {
        out += "<|im_start|>assistant\n";
        if (q4) out += thinking ? "<think>" : "<think></think>";
        else if (q36) out += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
        else if (q3 && !thinking) out += "<think>\n\n</think>\n\n";
    }
    return out;
}

}  // namespace

std::string render_chat_template(const std::string& arch, const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt, bool enable_thinking, const std::string& tools_json) {
    // Tool conversations follow the official Qwen templates; every other chat renders as before.
    if (arch != "granite" && arch != "llama" && (!tools_json.empty() || has_tool_turns(messages)))
        return render_tool_chat(arch, messages, add_generation_prompt, enable_thinking, tools_json);
    if (arch == "chatml") return render_chatml(messages, add_generation_prompt);
    if (arch == "qwen3") return render_qwen3(messages, add_generation_prompt, enable_thinking);
    // Qwen3.5 / Qwen3.6: same ChatML, but the generation prompt of the thinking mode already opens the think block (assistant, newline, <think>, newline)
    if (arch == "qwen35") return render_qwen3(messages, add_generation_prompt, enable_thinking) + (add_generation_prompt && enable_thinking ? "<think>\n" : "");
    // Qwen4: thinking prompt ends with `<think>` (no trailing newline); non-thinking ends with `<think></think>` (no trailing newlines)
    if (arch == "qwen4") {
        std::string s = render_qwen3(messages, false, enable_thinking);
        if (add_generation_prompt) s += enable_thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
        return s;
    }
    if (arch == "granite") return render_granite(messages, add_generation_prompt, enable_thinking);
    if (arch == "llama") return render_llama3(messages, add_generation_prompt);
    return render_qwen2(messages, add_generation_prompt);
}

std::vector<int> apply_chat_template(const Tokenizer& tok, const std::string& arch, const std::vector<ChatMessage>& messages,
                                     bool add_generation_prompt, bool enable_thinking, const std::string& tools_json) {
    return tok.encode(render_chat_template(arch, messages, add_generation_prompt, enable_thinking, tools_json), false);
}

}  // namespace lb
