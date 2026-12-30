// engine/veltra_cli.cpp - the `veltra` command: setup, tune, run, serve. See veltra_cli.h and docs/SETUP.md.
// All logic lives here (no shell scripts): hardware scan, auto-tune, the 4-step setup, the config -> server arguments mapping.
#include "veltra_cli.h"

#include "binary_gemv.h"
#include "hf_convert.h"
#include "cpu_topology.h"
#include "hub.h"
#include "json.h"
#include "lb_common.h"
#include "lbt_model.h"
#include "model_config.h"
#include "membw.h"
#include "platform.h"
#include "server_main.h"
#include "veltra_config.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
#else
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <termios.h>
#  include <unistd.h>
#endif

#ifndef VELTRA_VERSION
#  define VELTRA_VERSION "0.3.0"
#endif

namespace fs = std::filesystem;

namespace veltra::cli {
namespace {

using cfg::Config;
namespace json = lb::json;

// exit codes (documented in --help and docs/SETUP.md)
constexpr int kOk = 0, kError = 1, kUsage = 2, kUnsupported = 3, kSmokeFailed = 4, kModelProblem = 5;

std::atomic<bool> g_server_thread_started{false};   // the setup smoke test left a server thread behind: leave with _Exit
std::FILE* g_out = stdout;                           // where progress goes (the real console while the smoke test redirects stdout)

// ---- small helpers ------------------------------------------------------------------------------------------------

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}
void out(const std::string& s) {
    std::fputs(s.c_str(), g_out);
    std::fflush(g_out);
}
void note(const std::string& s) { out(s + "\n"); }
void out_progress(int pct) { out(fmt("\r  converting... %3d%%", pct)); }
void fail(const std::string& s) {
    std::fflush(stdout);
    std::fprintf(stderr, "veltra: %s\n", s.c_str());
}

void set_env(const char* k, const std::string& v) {
#if defined(_WIN32)
    _putenv_s(k, v.c_str());
#else
    setenv(k, v.c_str(), 1);
#endif
}
bool env_is_set(const char* name) { return lb::env_get(name) != nullptr; }
// A model default may only set VELTRA_X when neither VELTRA_X nor its older alias LB_X is set.
bool env_user_set(const std::string& full) {
    if (std::getenv(full.c_str())) return true;
    return full.compare(0, 7, "VELTRA_") == 0 && std::getenv(("LB_" + full.substr(7)).c_str()) != nullptr;
}

bool is_tty() {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) && _isatty(_fileno(stdout));
#else
    return isatty(0) && isatty(1);
#endif
}

bool read_line(std::string* s) {
    char buf[2048];
    if (!std::fgets(buf, sizeof buf, stdin)) return false;
    *s = buf;
    while (!s->empty() && (s->back() == '\n' || s->back() == '\r')) s->pop_back();
    return true;
}
std::string ask(const std::string& q, const std::string& def) {
    out(q);
    std::string s;
    if (!read_line(&s)) return def;
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s.empty() ? def : s;
}
bool ask_yes_no(const std::string& q, bool def) {
    const std::string a = ask(q + (def ? " [Y/n] " : " [y/N] "), def ? "y" : "n");
    return a[0] == 'y' || a[0] == 'Y' || a[0] == 'j' || a[0] == 'J';
}
// A line typed without echo (a Hugging Face token).
std::string read_secret(const std::string& q) {
    out(q);
    std::string s;
#if defined(_WIN32)
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    const bool have = GetConsoleMode(h, &mode) != 0;
    if (have) SetConsoleMode(h, mode & ~ENABLE_ECHO_INPUT);
    read_line(&s);
    if (have) SetConsoleMode(h, mode);
#else
    termios t{}, old{};
    const bool have = tcgetattr(0, &old) == 0;
    if (have) { t = old; t.c_lflag &= ~static_cast<tcflag_t>(ECHO); tcsetattr(0, TCSANOW, &t); }
    read_line(&s);
    if (have) tcsetattr(0, TCSANOW, &old);
#endif
    out("\n");
    return s;
}

std::string gib(double v) { return fmt("%.1f GiB", v); }

std::string default_models_dir() {
#if defined(_WIN32)
    const std::string beside = plat::exe_dir() + "\\models";   // the layout of the old veltra.exe: models next to the exe
    if (!scan_models(beside).empty()) return beside;
#endif
    const std::string d = plat::app_data_dir();
    return d.empty() ? std::string("models") : d + "/models";
}
std::string models_dir_of(const Config& c) { return c.choices.models_dir.empty() ? default_models_dir() : c.choices.models_dir; }

// ---- machine ------------------------------------------------------------------------------------------------------

struct Machine {
    HwInfo hw;
    CpuTopology topo;
    lb::Isa isa = lb::Isa::Scalar;
    cfg::Fingerprint fp;
};

Machine scan_machine() {
    Machine m;
    m.hw = detect_hardware();
    m.topo = detect_topology();
    m.isa = lb::best_isa();
    m.fp = cfg::make_fingerprint(m.hw.cpu_brand, m.hw.cores_physical, m.hw.cores_logical, m.hw.ram_total_gib);
    return m;
}

bool isa_supported(const Machine& m) { return m.isa != lb::Isa::Scalar; }

void print_unsupported(const Machine& m) {
    fail("this CPU is not supported: Veltra's kernels need AVX2 (x86-64) or NEON (ARM); found " +
         (m.hw.cpu_brand.empty() ? std::string("an unknown CPU") : m.hw.cpu_brand) + ". The scalar fallback only exists for tests.");
}

// What the model file says about itself, for the model-aware defaults. Opening it maps the file and reads the header and the tensor
// table only (no weights are touched), except with LB_ANON_HUGE set, where opening copies the whole file: then nothing is read.
cfg::ModelFacts read_model_facts(const std::string& path) {
    cfg::ModelFacts f;
    if (path.empty() || lb::env_get("ANON_HUGE")) return f;
    lb::LbtFile file;
    lb::ModelConfig mc;
    std::string err;
    if (!file.open(path, &err) || !lb::parse_model_config(file, &mc, &err)) return f;
    f.valid = true;
    f.arch = mc.arch;
    f.name = mc.model_name;
    f.moe = mc.num_experts > 0;
    f.hybrid = mc.hybrid();
    for (const auto& kv : file.tensors())
        if (kv.first.compare(0, 4, "mtp.") == 0) { f.has_mtp = true; break; }
    return f;
}

// Linux transparent huge pages: the kernel's mode ("always", "madvise", "never") or "" when it cannot be read (other systems).
std::string thp_mode() {
#if defined(_WIN32)
    return "";
#else
    std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string line;
    if (!f || !std::getline(f, line)) return "";
    const size_t a = line.find('['), b = line.find(']');
    return a != std::string::npos && b != std::string::npos && b > a ? line.substr(a + 1, b - a - 1) : "";
#endif
}

void print_machine(const Machine& m) {
    const CpuTopology& t = m.topo;
    note("  CPU       " + (m.hw.cpu_brand.empty() ? std::string("unknown") : m.hw.cpu_brand));
    std::string cores = fmt("%d physical / %d logical", t.physical, t.logical);
    if (t.hybrid) cores += fmt(" (hybrid: %d P-cores + %d E-cores)", t.p_cores, t.e_cores);
    note("  Cores     " + cores + "; threads are pinned to: " + std::to_string(t.p_cores) + " performance cores [" + t.source + "]");
    note("  Cache     " + (t.l3_total_bytes ? fmt("L3 %.0f MiB in %d instance(s)", t.l3_total_bytes / 1048576.0, t.l3_instances) : std::string("L3 size unknown")) +
         fmt(", %d NUMA node(s)", t.numa_nodes));
    std::string isa = std::string(lb::isa_name(m.isa)) + " kernels";
    note(std::string("  ISA       ") + (m.hw.avx2 ? "AVX2 " : "") + (m.hw.fma ? "FMA " : "") + (m.hw.avx512f ? "AVX-512 " : "") + (m.hw.avx512_vnni ? "VNNI " : "") +
         (m.hw.avx_vnni ? "AVX-VNNI " : "") + (m.hw.neon ? "NEON " : "") + "-> " + isa);
    note("  RAM       " + gib(m.hw.ram_total_gib) + " total, " + gib(m.hw.ram_free_gib) + " free");
    const std::string thp = thp_mode();
    if (!thp.empty())
        note("  Huge pages " + thp + (thp == "never" ? " (transparent huge pages are off in the kernel; LB_ANON_HUGE=1 would not get huge pages)"
                                                      : " (the engine does not need them; LB_ANON_HUGE=1 is an optional experiment, see docs/CPU_TUNING.md)"));
    for (const GpuInfo& g : m.hw.gpus) note("  GPU       " + g.name + fmt(" (%.1f GiB) - this build computes on the CPU", g.vram_total_gib));
}

// ---- tune ---------------------------------------------------------------------------------------------------------

cfg::Tuning run_tune(const Machine& m, double budget_s) {
    cfg::TuneInputs in;
    in.topology = m.topo;
    in.ram_total_gib = m.hw.ram_total_gib;
    in.ram_free_gib = m.hw.ram_free_gib;
    const std::vector<int> counts = membw::candidate_counts(m.topo.p_cores, m.topo.physical, m.topo.logical);
    const size_t bytes = membw::buffer_bytes_for(m.topo.l3_total_bytes, plat::available_ram_bytes());
    note(fmt("  Measuring memory read bandwidth (%zu MiB buffer, up to %.0f s)...", bytes >> 20, budget_s));
    in.curve = membw::sweep(counts, bytes, 3, budget_s, m.topo.p_core_cpus);
    cfg::Tuning t = cfg::derive_tuning(in);
    std::string curve;
    for (const membw::Sample& s : in.curve) curve += fmt("%s%d threads %.1f GB/s", curve.empty() ? "" : "  |  ", s.threads, s.gbs);
    note("  Bandwidth " + (curve.empty() ? std::string("could not be measured (default: all performance cores)") : curve));
    note(fmt("  Tuned     %d compute threads%s, pinning %s, prompt cache %d MiB", t.threads,
             t.prefill_threads ? fmt(" (+ workers up to %d for prefill)", t.prefill_threads).c_str() : "",
             t.pin == "auto" ? "to the performance cores" : "off", t.prompt_cache_mb));
    return t;
}

Config load_config_or_default(cfg::LoadStatus* st) {
    Config c;
    std::string err;
    *st = cfg::load_config(&c, &err);
    if (*st == cfg::LoadStatus::Corrupt) {
        fail("config.json cannot be read (" + err + "): starting from defaults");
        c = Config();
    }
    return c;
}

bool save(const Config& c) {
    std::string err;
    if (!cfg::save_config(c, &err)) {
        fail(err);
        return false;
    }
    return true;
}

int cmd_tune(const std::vector<std::string>& args) {
    bool no_save = false, as_json = false;
    for (const std::string& a : args) {
        if (a == "--no-save") no_save = true;
        else if (a == "--json") as_json = true;
        else if (a == "--reconfigure") continue;
        else if (a == "--help" || a == "-h") {
            out("usage: veltra tune [--no-save] [--json]\n"
                "  Scans the CPU (cores, caches, NUMA, SIMD, RAM, huge pages), measures memory read bandwidth for a few thread counts (a few seconds,\n"
                "  best on an idle machine) and stores the result in config.json: thread count, pinning, prompt-cache size.\n"
                "  --no-save  measure and print, do not write config.json     --json  print the profile as JSON on stdout (the report goes to stderr)\n"
                "  Details: docs/CPU_TUNING.md\n");
            return kOk;
        }
        else { fail("tune: unknown argument " + a + " (usage: veltra tune [--no-save] [--json])"); return kUsage; }
    }
    if (as_json) g_out = stderr;   // --json: stdout carries only the profile
    note("Veltra tune: hardware scan and auto-tune");
    const Machine m = scan_machine();
    print_machine(m);
    if (!isa_supported(m)) { print_unsupported(m); return kUnsupported; }
    cfg::LoadStatus st;
    Config c = load_config_or_default(&st);
    c.machine = m.fp;
    c.tuning = run_tune(m, 8.0);
    if (as_json) std::fputs(cfg::to_json(c).c_str(), stdout);
    if (no_save) { note("  (--no-save: config.json not written)"); return kOk; }
    if (!save(c)) return kError;
    note("  Saved     " + cfg::config_path());
    return kOk;
}

// ---- model choice -------------------------------------------------------------------------------------------------

struct Row {
    std::string id, name, file, notes, path;
    double size_gib = 0, need_gib = 0, download_gib = -1;
    bool local = false, installable = false, supported = true, gated = false, converts = false;
};

std::vector<Row> model_rows(const Machine& m, const std::string& models_dir) {
    std::vector<Row> rows;
    json::Value root;
    // engine_busy = true: no second bandwidth measurement here, the speed columns are not used
    if (!json::parse(catalog_json(m.hw, models_dir, "", false, 4096, "[]", true), &root)) return rows;
    for (const json::Value& e : root["models"].as_array()) {
        Row r;
        r.id = e["id"].as_string("");
        r.name = e["name"].as_string("");
        r.file = e["file"].as_string("");
        r.notes = e["notes"].as_string("");
        r.size_gib = e["size_gib"].as_double(0);
        r.need_gib = e["ram_needed_gib"].as_double(r.size_gib + 2.0);
        r.download_gib = e["download_gib"].is_number() ? e["download_gib"].as_double() : -1;
        r.local = e["local"].as_bool(false);
        r.installable = e["installable"].as_bool(false);
        r.supported = e["supported"].as_bool(true);
        r.gated = e["gated"].as_bool(false);
        r.converts = e["converts"].as_bool(false);
        if (r.local) r.path = (fs::path(models_dir) / r.file).string();
        rows.push_back(r);
    }
    for (const json::Value& e : root["local"].as_array()) {   // files in the folder that are not catalog models
        if (e["in_catalog"].as_bool(true)) continue;
        Row r;
        r.name = r.file = e["file"].as_string("");
        r.size_gib = e["size_gib"].as_double(0);
        r.need_gib = r.size_gib + 2.0;
        r.local = true;
        r.path = (fs::path(models_dir) / r.file).string();
        rows.push_back(r);
    }
    return rows;
}

// Downloads one catalog model into models_dir with progress. False + message on failure.
bool download_model(const Row& r, const std::string& models_dir, std::string* err) {
    if (!start_download(r.id, "", "", models_dir, err)) return false;
    const bool tty = is_tty();
    auto last_print = std::chrono::steady_clock::now() - std::chrono::seconds(60);
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        json::Value st;
        json::parse(download_status_json(), &st);
        const std::string state = st["state"].as_string("");
        const std::string phase = st["phase"].as_string("download");
        const double pct = st["percent"].is_number() ? st["percent"].as_double() : -1;
        const auto now = std::chrono::steady_clock::now();
        if (state == "running" && std::chrono::duration<double>(now - last_print).count() >= (tty ? 0.5 : 10.0)) {
            last_print = now;
            const std::string what = phase == "convert" ? "converting" : phase == "verify" ? "verifying" : "downloading";
            const std::string line = fmt("  %s %s: %s  %.0f MB / %.0f MB  %.1f MB/s", what.c_str(), r.id.c_str(), pct >= 0 ? fmt("%.1f%%", pct).c_str() : "...",
                                         st["bytes_done"].as_double() / 1e6, st["bytes_total"].as_double() / 1e6, st["mb_per_s"].as_double());
            out(tty ? "\r" + line + "   " : line + "\n");
        }
        if (state == "done") { if (tty) out("\n"); return true; }
        if (state == "error") {
            if (tty) out("\n");
            *err = st["error"].as_string("download failed");
            return false;
        }
        if (state == "idle") { *err = "the download did not start"; return false; }
    }
}

// ---- smoke test ---------------------------------------------------------------------------------------------------

#if defined(_WIN32)
using sock_t = SOCKET;
inline void close_sock(sock_t s) { closesocket(s); }
constexpr sock_t kBad = INVALID_SOCKET;
inline int os_dup(int fd) { return _dup(fd); }
inline int os_dup2(int a, int b) { return _dup2(a, b); }
inline int os_close(int fd) { return _close(fd); }
inline int os_open_trunc(const char* p) { return _open(p, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, 0600); }
#else
using sock_t = int;
inline void close_sock(sock_t s) { ::close(s); }
constexpr sock_t kBad = -1;
inline int os_dup(int fd) { return ::dup(fd); }
inline int os_dup2(int a, int b) { return ::dup2(a, b); }
inline int os_close(int fd) { return ::close(fd); }
inline int os_open_trunc(const char* p) { return ::open(p, O_WRONLY | O_CREAT | O_TRUNC, 0600); }
#endif

// One blocking POST to 127.0.0.1:port. Reads until the server closes the connection or `timeout_s` passes without data.
bool http_post(int port, const std::string& path, const std::string& token, const std::string& body, int timeout_s, int* status, std::string* resp, std::string* err) {
    std::string e;
    if (!plat::net_init(&e)) { *err = e; return false; }
    sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kBad) { *err = "cannot create a socket"; return false; }
#if defined(_WIN32)
    DWORD tv = static_cast<DWORD>(timeout_s) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
    timeval tv{timeout_s, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) { close_sock(s); *err = "cannot connect to the local server"; return false; }
    const std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nX-Veltra-Token: " + token +
                            "\r\nConnection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < req.size()) {
        const auto n = ::send(s, req.data() + sent, static_cast<int>(req.size() - sent), 0);
        if (n <= 0) { close_sock(s); *err = "cannot send the request"; return false; }
        sent += static_cast<size_t>(n);
    }
    std::string raw;
    char buf[8192];
    for (;;) {
        const auto n = ::recv(s, buf, sizeof buf, 0);
        if (n < 0) { close_sock(s); *err = "no answer within " + std::to_string(timeout_s) + " s"; return false; }
        if (n == 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    close_sock(s);
    const size_t sp = raw.find(' '), he = raw.find("\r\n\r\n");
    if (sp == std::string::npos || he == std::string::npos) { *err = "malformed answer"; return false; }
    *status = std::atoi(raw.c_str() + sp + 1);
    *resp = raw.substr(he + 4);
    return true;
}

// Sends the server's stdout / stderr to a file while the smoke test runs (the engine logs a lot); `g_out` keeps pointing at the console.
struct StdRedirect {
    int saved_out = -1, saved_err = -1;
    std::FILE* console = nullptr;
    bool begin(const std::string& path) {
        std::fflush(stdout);
        std::fflush(stderr);
        const int fd = os_open_trunc(path.c_str());
        if (fd < 0) return false;
        saved_out = os_dup(1);
        saved_err = os_dup(2);
        if (saved_out < 0 || saved_err < 0) { os_close(fd); return false; }
#if defined(_WIN32)
        console = _fdopen(os_dup(saved_out), "w");
#else
        console = fdopen(os_dup(saved_out), "w");
#endif
        os_dup2(fd, 1);
        os_dup2(fd, 2);
        os_close(fd);
        if (console) g_out = console;
        return true;
    }
    void end() {
        if (saved_out < 0) return;
        std::fflush(stdout);
        std::fflush(stderr);
        os_dup2(saved_out, 1);
        os_dup2(saved_err, 2);
        os_close(saved_out);
        os_close(saved_err);
        saved_out = saved_err = -1;
        g_out = stdout;
        if (console) { std::fclose(console); console = nullptr; }
    }
    ~StdRedirect() { end(); }
};

std::string tail_of(const std::string& path, int lines) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string all = ss.str();
    size_t pos = all.size();
    if (pos > 0 && all[pos - 1] == 0x0A) pos--;
    for (int n = 0; n < lines && pos != std::string::npos; n++) pos = pos == 0 ? std::string::npos : all.rfind(static_cast<char>(0x0A), pos - 1);
    return all.substr(pos == std::string::npos ? 0 : pos + 1);
}

struct Smoke {
    bool ok = false;
    double prefill_tps = 0, decode_tps = 0;
    int prompt_tokens = 0, completion_tokens = 0;
    std::string error;
};

std::atomic<int> g_smoke_port{0}, g_smoke_exit{-1};

const char* kSmokeText =
    "Read the following notes and answer in two short sentences. Notes: The lighthouse keeper rose before dawn to check the lamp, "
    "wind the clockwork and write the weather in the log. A small boat had been seen near the rocks the evening before, so the keeper "
    "climbed the spiral stairs twice to scan the water with a brass telescope. By midday the fog lifted, the boat turned out to be a "
    "fisherman mending his nets, and the keeper went back to painting the railing. Question: what did the keeper find out about the boat?";

Smoke run_smoke(const Config& c, const Machine& m, const std::string& model_path, int timeout_s) {
    Smoke r;
    cfg::LaunchInputs li;
    li.cfg = c;
    li.tuning_applies = c.tuned();
    li.kind = cfg::LaunchKind::Smoke;
    li.p_core_cpus = m.topo.p_core_cpus;
#if defined(_WIN32)
    li.max_pin_cpu = 63;
#endif
    li.avail_ram = plat::available_ram_bytes();
    li.model_bytes = plat::file_size_bytes(model_path);
    li.model_path = model_path;
    li.model = read_model_facts(model_path);
    li.models_dir = models_dir_of(c);
    li.env_set = env_is_set;
    const cfg::Launch l = cfg::build_launch(li);
    for (const auto& kv : l.env)
        if (!env_user_set(kv.first)) set_env(kv.first.c_str(), kv.second);

    std::random_device rd;
    std::string token;
    for (int i = 0; i < 32; i++) token += "0123456789abcdef"[rd() & 15];
    auto args = std::make_shared<std::vector<std::string>>();
    args->push_back("veltra");
    args->insert(args->end(), l.args.begin(), l.args.end());
    for (const char* a : {"--host", "127.0.0.1", "--port", "0", "--no-browser", "--require-token"}) args->push_back(a);
    args->push_back(token);

    const std::string log = plat::app_data_dir() + "/setup_smoke.log";
    StdRedirect redirect;
    if (!redirect.begin(log)) { r.error = "cannot write " + log; return r; }
    g_smoke_port = 0;
    g_smoke_exit = -1;
    veltra_set_listen_callback([](int port, void*) { g_smoke_port = port; }, nullptr);
    g_server_thread_started = true;
    std::thread([args] {
        std::vector<char*> av;
        for (std::string& s : *args) av.push_back(s.data());
        av.push_back(nullptr);
        g_smoke_exit = veltra_server_main(static_cast<int>(args->size()), av.data());
    }).detach();

    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    double next_dot = 5;
    out("  Loading the model and starting the server (reading it from disk can take a while)");
    while (g_smoke_port.load() == 0 && g_smoke_exit.load() < 0 && elapsed() < timeout_s) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        if (elapsed() > next_dot) { out("."); next_dot += 5; }
    }
    out("\n");
    auto fail_with = [&](const std::string& why) {
        redirect.end();
        r.error = why + "\n--- last lines of " + log + " ---\n" + tail_of(log, 12);
        return r;
    };
    if (g_smoke_port.load() == 0) return fail_with(g_smoke_exit.load() >= 0 ? "the server stopped (exit code " + std::to_string(g_smoke_exit.load()) + ")"
                                                                            : "the model did not load within " + std::to_string(timeout_s) + " s");
    const int port = g_smoke_port.load();
    auto chat = [&](const std::string& nonce, int max_tokens, json::Value* timings, std::string* e) {
        std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":";
        json::Value::escape_to(body, nonce + kSmokeText);
        body += "}],\"max_tokens\":" + std::to_string(max_tokens) + ",\"temperature\":0,\"stream\":false}";
        int status = 0;
        std::string resp;
        if (!http_post(port, "/v1/chat/completions", token, body, std::max(30, timeout_s / 2), &status, &resp, e)) return false;
        json::Value v;
        if (status != 200 || !json::parse(resp, &v)) { *e = "the server answered HTTP " + std::to_string(status) + ": " + resp.substr(0, 200); return false; }
        *timings = v["timings"];
        return true;
    };
    std::string e;
    json::Value t1, t2;
    out("  Warm-up prompt...\n");
    if (!chat("Warm-up " + std::to_string(static_cast<long long>(std::time(nullptr))) + ". ", 6, &t1, &e)) return fail_with(e);
    out("  Measured prompt...\n");
    if (!chat("Run " + std::to_string(static_cast<long long>(std::time(nullptr)) + 1) + ". ", 64, &t2, &e)) return fail_with(e);
    veltra_request_unload();   // free the model again; the server thread idles until the process ends
    redirect.end();
    r.prompt_tokens = static_cast<int>(t2["prompt_tokens"].as_int());
    r.completion_tokens = static_cast<int>(t2["completion_tokens"].as_int());
    const double pre_s = t2["prefill_s"].as_double(0);
    const int fresh = r.prompt_tokens - static_cast<int>(t2["cached_tokens"].as_int());
    r.prefill_tps = pre_s > 0 ? fresh / pre_s : 0;
    r.decode_tps = t2["tokens_per_second"].as_double(0);
    r.ok = r.decode_tps > 0 && r.completion_tokens > 0;
    if (!r.ok) r.error = "the server answered but reported no timings";
    return r;
}

// ---- setup --------------------------------------------------------------------------------------------------------

struct SetupOpts {
    bool yes = false, no_download = false, skip_smoke = false;
    std::string mode, model, models_dir;
    int smoke_timeout = 900;
};

const char* kSetupHelp =
    "usage: veltra setup [--yes --mode apex|exact] [--model ID|FILE] [--models-dir DIR] [--no-download] [--skip-smoke] [--smoke-timeout SEC]\n"
    "  Four steps: 1 hardware scan + auto-tune, 2 mode, 3 model (filtered by your free RAM), 4 a short smoke test with measured speed.\n"
    "  --yes             no questions (never reads stdin); needs --mode. Without --model the largest local model that fits is used, else\n"
    "                    a small catalog model is downloaded (--no-download: none is chosen and the smoke test is skipped).\n"
    "  --mode apex       --apex: fastest preset; answers can differ slightly from the default mode.\n"
    "  --mode exact      --apex-exact: the same tokens as --pareto-max, faster through drafts.\n"
    "  --model X         a catalog id (e.g. qwen3-1.7b), a file in the models folder, or the path of a .vlt file.\n"
    "  exit codes: 0 ok, 1 error, 2 usage, 3 CPU not supported, 4 smoke test failed, 5 model problem (missing, too big, login needed)\n";

int cmd_setup(const std::vector<std::string>& args) {
    SetupOpts o;
    for (size_t i = 0; i < args.size(); i++) {
        const std::string& a = args[i];
        auto val = [&](std::string* dst) {
            if (i + 1 >= args.size()) { fail(a + " needs a value"); return false; }
            *dst = args[++i];
            return true;
        };
        if (a == "--yes" || a == "-y") o.yes = true;
        else if (a == "--no-download") o.no_download = true;
        else if (a == "--skip-smoke") o.skip_smoke = true;
        else if (a == "--mode") { if (!val(&o.mode)) return kUsage; }
        else if (a == "--model") { if (!val(&o.model)) return kUsage; }
        else if (a == "--models-dir") { if (!val(&o.models_dir)) return kUsage; }
        else if (a == "--smoke-timeout") { std::string v; if (!val(&v)) return kUsage; o.smoke_timeout = std::max(30, std::atoi(v.c_str())); }
        else if (a == "--help" || a == "-h") { std::fputs(kSetupHelp, stdout); return kOk; }
        else { fail("setup: unknown argument " + a); std::fputs(kSetupHelp, stderr); return kUsage; }
    }
    if (!o.mode.empty() && o.mode != "apex" && o.mode != "exact") { fail("--mode must be apex or exact"); return kUsage; }
    if (o.yes && o.mode.empty()) { fail("--yes needs --mode apex|exact"); return kUsage; }
    const bool interactive = !o.yes;
    if (interactive && !is_tty()) { fail("setup asks questions and needs a terminal; for scripts use: veltra setup --yes --mode apex|exact"); return kUsage; }

    cfg::LoadStatus st;
    Config c = load_config_or_default(&st);
    if (!o.models_dir.empty()) c.choices.models_dir = fs::absolute(o.models_dir).string();
    const std::string models_dir = models_dir_of(c);

    // ---- 1/4 hardware + tune
    note("Veltra setup 1/4: hardware scan and auto-tune");
    const Machine m = scan_machine();
    print_machine(m);
    if (!isa_supported(m)) { print_unsupported(m); return kUnsupported; }
    c.machine = m.fp;
    c.tuning = run_tune(m, 8.0);
    if (!save(c)) return kError;

    // ---- 2/4 mode
    note("\nVeltra setup 2/4: mode");
    if (interactive) {
        note("  1) Speed  (--apex)        fastest. The answers can differ slightly from the default mode.");
        note("  2) Exact  (--apex-exact)  the same tokens as --pareto-max (itself a little different from the default mode), faster through drafts.");
        note("  Both presets were measured on Qwen3-30B-A3B on one test machine and are a release candidate; for other models the gain is not measured.");
        std::string a;
        for (;;) {
            a = ask("  Choose 1 or 2 [1]: ", "1");
            if (a == "1" || a == "2") break;
            note("  Please type 1 or 2.");
        }
        c.choices.mode = a == "2" ? "exact" : "apex";
    } else {
        c.choices.mode = o.mode;
    }
    note(std::string("  Mode: ") + (c.choices.mode == "exact" ? "Exact (--apex-exact)" : "Speed (--apex)"));
    if (!save(c)) return kError;

    // ---- 3/4 model
    note("\nVeltra setup 3/4: model (only models that fit your free RAM are offered)");
    const double cache_gib = c.tuning.prompt_cache_mb / 1024.0;
    std::vector<Row> rows = model_rows(m, models_dir);
    std::vector<Row> shown;
    int too_big = 0, unsupported = 0, no_download = 0;
    for (const Row& r : rows) {
        if (!r.supported) { unsupported++; continue; }
        if (r.need_gib + cache_gib > m.hw.ram_free_gib) { too_big++; continue; }
        if (!r.local && !r.installable) { no_download++; continue; }
        shown.push_back(r);
    }
    std::sort(shown.begin(), shown.end(), [](const Row& a, const Row& b) { return a.size_gib < b.size_gib; });
    // recommended: the largest local model that leaves room, else the largest download of at most 5 GiB (never a gated one) that uses at most half of the free RAM
    int rec = -1, rec_local = -1;
    for (size_t i = 0; i < shown.size(); i++) {
        const Row& r = shown[i];
        if (r.local && r.need_gib + cache_gib <= 0.75 * m.hw.ram_free_gib) rec_local = static_cast<int>(i);
        if (!r.local && !r.gated && r.download_gib <= 5.0 && r.need_gib + cache_gib <= 0.5 * m.hw.ram_free_gib) rec = static_cast<int>(i);
    }
    if (rec_local >= 0) rec = rec_local;
    if (rec < 0 && !shown.empty()) rec = 0;
    for (size_t i = 0; i < shown.size(); i++) {
        const Row& r = shown[i];
        std::string how = r.local ? "on disk" : fmt("download %s%s", r.download_gib > 0 ? gib(r.download_gib).c_str() : "?", r.converts ? ", converted here" : "");
        note(fmt("  %zu) %-34s file %.1f GiB, ~%.1f GiB RAM incl. prompt cache  [%s]%s%s", i + 1, r.name.c_str(), r.size_gib, r.need_gib + cache_gib, how.c_str(),
                 r.gated ? " [needs a Hugging Face login]" : "", static_cast<int>(i) == rec ? "  <- recommended" : ""));
    }
    if (too_big) note(fmt("  (%d catalog model(s) hidden: they do not fit %.1f GiB free RAM with room for the system and the prompt cache)", too_big, m.hw.ram_free_gib));
    if (no_download) note(fmt("  (%d more model(s) run in Veltra but have no public download yet: put the .vlt file in %s)", no_download, models_dir.c_str()));
    if (unsupported) note(fmt("  (%d more model(s) in the marketplace cannot run in Veltra yet)", unsupported));

    Row chosen;
    bool have_model = false;
    if (!o.model.empty()) {   // --model: an id / file name from the list, or a path (also in interactive mode)
        std::error_code ec;
        for (const Row& r : rows)
            if (r.id == o.model || r.file == o.model) { chosen = r; have_model = true; }
        if (!have_model && fs::is_regular_file(o.model, ec)) {
            chosen.name = chosen.file = fs::path(o.model).filename().string();
            chosen.path = fs::absolute(o.model).string();
            chosen.size_gib = fs::file_size(chosen.path, ec) / 1073741824.0;
            chosen.need_gib = chosen.size_gib + 2.0;
            chosen.local = true;
            have_model = true;
        }
        if (!have_model) { fail("unknown model '" + o.model + "' (use a catalog id, a file in " + models_dir + " or the path of a .vlt file)"); return kModelProblem; }
        if (!chosen.supported) { fail(chosen.name + " cannot run in Veltra yet"); return kModelProblem; }
    } else if (interactive) {
        if (shown.empty()) {
            note("  No model fits. Free some RAM or put a smaller .vlt file in " + models_dir + ", then run veltra setup again.");
        } else {
            for (;;) {
                const std::string a = ask(fmt("  Choose 1-%zu, or type the path of a .vlt file [%d]: ", shown.size(), rec + 1), std::to_string(rec + 1));
                const int n = std::atoi(a.c_str());
                std::error_code ec;
                if (n >= 1 && n <= static_cast<int>(shown.size())) { chosen = shown[static_cast<size_t>(n - 1)]; have_model = true; break; }
                if (fs::is_regular_file(a, ec)) {
                    chosen.name = chosen.file = fs::path(a).filename().string();
                    chosen.path = fs::absolute(a).string();
                    chosen.size_gib = fs::file_size(chosen.path, ec) / 1073741824.0;
                    chosen.need_gib = chosen.size_gib + 2.0;
                    chosen.local = true;
                    have_model = true;
                    break;
                }
                note("  Not a valid choice.");
            }
        }
    } else if (rec >= 0 && (shown[static_cast<size_t>(rec)].local || !o.no_download)) {   // --yes: the recommended one (a local model, else a small download)
        chosen = shown[static_cast<size_t>(rec)];
        have_model = true;
        note("  --yes: using " + chosen.name);
    }

    std::string model_path;
    if (have_model) {
        if (chosen.need_gib + cache_gib > m.hw.ram_free_gib) {
            const std::string why = fmt("%s needs about %.1f GiB RAM (with the prompt cache), %.1f GiB is free", chosen.name.c_str(), chosen.need_gib + cache_gib, m.hw.ram_free_gib);
            if (!interactive) { fail(why); return kModelProblem; }
            note("  Warning: " + why + ".");
            if (!ask_yes_no("  Use it anyway?", false)) have_model = false;
        }
    }
    if (have_model) {
        if (!chosen.local) {
            if (o.no_download) { fail(chosen.name + " is not on disk and --no-download was given"); return kModelProblem; }
            if (chosen.gated && !hf_token_present()) {
                if (!interactive) { fail(chosen.name + " needs a Hugging Face login: set VELTRA_HF_TOKEN (a read token) and run again"); return kModelProblem; }
                note("  " + chosen.name + " is a gated Hugging Face model: accept its terms on huggingface.co, create a 'read' token and paste it here.");
                note("  The token is only sent to huggingface.co and never shown or logged.");
                const std::string tok = read_secret("  Token (input hidden, Enter to cancel): ");
                if (tok.empty()) { fail("no token given"); return kModelProblem; }
                std::string e;
                if (!ask_yes_no("  Save the token in " + plat::app_data_dir() + "/hf_token.txt for next time?", false)) {
                    set_env("VELTRA_HF_TOKEN", tok);   // this process only
                } else if (!save_hf_token(tok, &e)) {
                    fail(e);
                    return kModelProblem;
                }
            }
            note(fmt("  Downloading %s into %s (%s).", chosen.name.c_str(), models_dir.c_str(), chosen.download_gib > 0 ? gib(chosen.download_gib).c_str() : "size unknown"));
            std::string e;
            if (!download_model(chosen, models_dir, &e)) { fail("download failed: " + e); return kModelProblem; }
            chosen.path = (fs::path(models_dir) / chosen.file).string();
        }
        model_path = chosen.path;
        c.choices.model = model_path;
        note("  Model: " + model_path);
    } else {
        c.choices.model.clear();
        note("  No model chosen yet; open the app and pick one there, or run veltra setup again.");
    }
    if (!save(c)) return kError;

    // ---- 4/4 smoke test
    note("\nVeltra setup 4/4: smoke test");
    int rc = kOk;
    if (o.skip_smoke || model_path.empty()) {
        note(o.skip_smoke ? "  Skipped (--skip-smoke)." : "  Skipped: no model chosen.");
    } else {
        const Smoke s = run_smoke(c, m, model_path, o.smoke_timeout);
        if (s.ok) {
            note(fmt("  Prefill %.1f tokens/s (%d prompt tokens), decode %.1f tokens/s (%d tokens) on this machine, mode %s, %d threads.", s.prefill_tps, s.prompt_tokens,
                     s.decode_tps, s.completion_tokens, c.choices.mode == "exact" ? "Exact" : "Speed", c.tuning.threads));
            note("  One short prompt on this machine: an indication, not a benchmark.");
        } else {
            fail("smoke test failed: " + s.error);
            rc = kSmokeFailed;
        }
    }

    const std::string host = c.choices.host == "0.0.0.0" || c.choices.host == "::" ? "127.0.0.1" : c.choices.host;
    note("\nSetup " + std::string(rc == kOk ? "finished" : "finished with a failed smoke test") + ". Config: " + cfg::config_path());
    note(fmt("Local server address: http://%s:%d/   (start it with: veltra run)", host.c_str(), c.choices.port));
    return rc;
}

// ---- run / serve --------------------------------------------------------------------------------------------------

struct Prepared {
    cfg::Launch launch;
    Config config;
    bool config_found = false;
    bool tuning_applies = false;
    std::string model_path;
    std::string notice;   // why the tuning is not applied / the config is unreadable ("" = nothing to say)
    cfg::ModelFacts model;
    cfg::FitReport fit;
};

Prepared prepare_launch(cfg::LaunchKind kind, const std::vector<std::string>& user_args, bool no_pin, const Machine& m) {
    Prepared p;
    std::string err;
    const cfg::LoadStatus st = cfg::load_config(&p.config, &err);
    p.config_found = st == cfg::LoadStatus::Ok;
    if (st == cfg::LoadStatus::Corrupt) { p.notice = "config.json cannot be read (" + err + "): using the defaults"; p.config = Config(); }
    p.tuning_applies = p.config_found && p.config.tuned() && cfg::same_machine(p.config.machine, m.fp);
    if (p.config_found && p.config.tuned() && !p.tuning_applies)
        p.notice = "config.json was tuned on another machine (" + cfg::describe(p.config.machine) + "): tuning ignored, run veltra tune";
    const std::string models_dir = models_dir_of(p.config);
    const bool user_model = std::find(user_args.begin(), user_args.end(), std::string("--model")) != user_args.end();
    if (!p.config.choices.model.empty() && !user_model) {
        std::string e;
        p.model_path = resolve_model_path(p.config.choices.model, models_dir, &e);
        if (p.model_path.empty()) p.notice += std::string(p.notice.empty() ? "" : "; ") + "default model not found (" + e + ")";
    }
    for (size_t i = 0; i + 1 < user_args.size(); i++)
        if (user_args[i] == "--model") {   // the model the user names beats the config's default, for the defaults and the RAM check
            std::string e;
            const std::string path = resolve_model_path(user_args[i + 1], models_dir, &e);
            p.model_path = path.empty() ? user_args[i + 1] : path;
        }
    p.model = read_model_facts(p.model_path);
    cfg::LaunchInputs li;
    li.cfg = p.config;
    li.config_found = p.config_found;
    li.tuning_applies = p.tuning_applies;
    li.kind = kind;
    li.user_args = user_args;
    li.p_core_cpus = m.topo.p_core_cpus;
#if defined(_WIN32)
    li.max_pin_cpu = 63;   // pinning works inside the first processor group only
#endif
    li.avail_ram = plat::available_ram_bytes();
    li.model_bytes = plat::file_size_bytes(p.model_path);
    li.model_path = p.model_path;
    li.model = p.model;
    li.models_dir = models_dir;
    li.no_pin = no_pin;
    li.env_set = env_is_set;
    p.launch = cfg::build_launch(li);
    p.fit = cfg::check_model_fit(li.model_bytes, li.avail_ram, static_cast<uint64_t>(m.hw.ram_total_gib * 1073741824.0));
    for (const auto& kv : p.launch.env)
        if (!env_user_set(kv.first)) set_env(kv.first.c_str(), kv.second);
    return p;
}

int cmd_serve(const std::vector<std::string>& args_in, bool run) {
    std::vector<std::string> user;
    bool reconfigure = false, no_pin = false, verbose = false;
    for (size_t i = 0; i < args_in.size(); i++) {
        const std::string& a = args_in[i];
        if (a == "--reconfigure") reconfigure = true;
        else if (a == "--no-pin") no_pin = true;
        else if (a == "--verbose") verbose = true;
        else if (i == 0 && !a.empty() && a[0] != '-') {   // veltra run model.vlt: the first bare word is the model (file, catalog id or name in the models folder)
            Config c0;
            std::string e;
            cfg::load_config(&c0, &e);
            const std::string path = resolve_model_path(a, models_dir_of(c0), &e);
            if (path.empty()) { fail("model '" + a + "' not found: " + e + " (give a .vlt file, a catalog id, or a file name in " + models_dir_of(c0) + ")"); return kModelProblem; }
            user.push_back("--model");
            user.push_back(path);
        } else user.push_back(a);
    }
    for (const std::string& a : user)
        if (a == "--help" || a == "-h") {
            std::fputs("usage: veltra serve|run [MODEL] [--reconfigure] [--no-pin] [--verbose] [server flags]\n"
                       "  serve  start the local server with the settings of config.json (console)\n"
                       "  run    the same, and open the chat in your browser (Windows: the veltra.exe window)\n"
                       "  MODEL  a .vlt file, a catalog id or a file name in the models folder; without it the model chosen by setup is used\n"
                       "  Flags you give always win over config.json; --reconfigure runs the tuning again first; --no-pin leaves the\n"
                       "  compute threads unpinned; --verbose prints the machine, the model family and the full server command line.\n"
                       "  Server flags: veltra-server --help.\n", stdout);
            return kOk;
        }
    Machine m = scan_machine();
    if (!isa_supported(m)) { print_unsupported(m); return kUnsupported; }
    if (reconfigure) {
        note("Re-tuning this machine first");
        cfg::LoadStatus st;
        Config c = load_config_or_default(&st);
        c.machine = m.fp;
        c.tuning = run_tune(m, 8.0);
        if (!save(c)) return kError;
    }
    Prepared p = prepare_launch(run ? cfg::LaunchKind::Run : cfg::LaunchKind::Serve, user, no_pin, m);
    if (!reconfigure && p.config_found && p.config.tuned() && !p.tuning_applies && is_tty() && ask_yes_no("This config was tuned on another machine. Tune this one now?", true)) {
        Config c = p.config;
        c.machine = m.fp;
        c.tuning = run_tune(m, 8.0);
        if (!save(c)) return kError;
        p = prepare_launch(run ? cfg::LaunchKind::Run : cfg::LaunchKind::Serve, user, no_pin, m);
    }
    if (!p.config_found && p.notice.empty()) note("No config.json yet: starting with the engine defaults. Run `veltra setup` for the guided setup.");
    if (!p.notice.empty()) note("Note: " + p.notice);
    if (!p.fit.message.empty()) note(std::string(p.fit.fit == cfg::Fit::Pages ? "Warning: " : "Note: ") + p.fit.message);
    if (verbose) {
        print_machine(m);
        note("  Model     " + (p.model_path.empty() ? std::string("none chosen (the server starts empty)") : p.model_path) + "  [family: " + cfg::model_family(p.model) + "]");
    }
    for (const std::string& n : p.launch.notes) note("Note: " + n);
    if (!p.launch.args.empty() || !p.launch.env.empty()) {   // what the config adds to the command line, so nothing is hidden
        std::string s;
        for (const std::string& a : p.launch.args) s += (s.empty() ? "" : " ") + a;
        for (const auto& kv : p.launch.env) s += " " + kv.first + "=" + kv.second;
        note((p.config_found ? "From config.json and the model: " : "Defaults added: ") + s);
    }
    std::vector<std::string> all = {"veltra"};
    all.insert(all.end(), p.launch.args.begin(), p.launch.args.end());
    all.insert(all.end(), user.begin(), user.end());
    if (verbose) {
        std::string s = "veltra-server";
        for (size_t i = 1; i < all.size(); i++) s += " " + all[i];
        for (const auto& kv : p.launch.env) s += "   [env " + kv.first + "=" + kv.second + "]";
        note("  Command   " + s);
    }
    std::vector<char*> av;
    for (std::string& s : all) av.push_back(s.data());
    av.push_back(nullptr);
    return veltra_server_main(static_cast<int>(all.size()), av.data());
}

// ---- convert ------------------------------------------------------------------------------------------------------

std::string shq(const std::string& s) {   // quote one argument for the shell
#if defined(_WIN32)
    return "\"" + s + "\"";
#else
    std::string o = "'";
    for (char ch : s) o += ch == '\'' ? std::string("'\\''") : std::string(1, ch);
    return o + "'";
#endif
}

std::string find_python_dir() {
    std::vector<std::string> cand;
    if (const char* e = std::getenv("VELTRA_PYTHON_DIR")) cand.push_back(e);
    const std::string ex = plat::exe_dir();
    cand.push_back(ex + "/python");
    cand.push_back(ex + "/../python");
#if defined(VELTRA_SOURCE_DIR)
    cand.push_back(std::string(VELTRA_SOURCE_DIR) + "/python");
#endif
    std::error_code ec;
    for (const std::string& d : cand)
        if (fs::is_regular_file(fs::path(d) / "lbt_stream.py", ec)) return fs::weakly_canonical(fs::path(d), ec).string();
    return "";
}

const char* kConvertHelp =
    "usage: veltra convert <hf_dir> -o <model.vlt> [--gguf FILE] [--gguf-py DIR] [--threads N] [--name NAME] [--force] [-- extra converter flags]\n"
    "  Converts a Hugging Face checkpoint (a folder with config.json, tokenizer files and *.safetensors) into a Veltra .vlt model file.\n"
    "  The converter is chosen from config.json \"model_type\":\n"
    "    qwen3        dense Qwen3 (0.6B..8B): converted here, no Python needed\n"
    "    qwen3_moe    Qwen3-30B-A3B family: python/export_qwen3_moe_stream.py (nibble INT4 experts)\n"
    "    qwen3_5_moe  Qwen3.6-35B-A3B: python/export_qwen36_stream.py; needs --gguf (the unsloth UD-Q2_K_XL GGUF supplies the routed experts); tested on Linux only\n"
    "    qwen4_moe    Qwen4-35B-A3B: python/export_qwen4_stream.py; <hf_dir> only needs config.json, model.safetensors.index.json and the tokenizer files; --gguf is the FIRST part\n"
    "                 of an unsloth UD-Q2_K_XL or UD-Q4_K_XL GGUF (the second part next to it); the dense and PLE shards are downloaded from Hugging Face\n"
    "                 (VELTRA_QWEN4_BASE_URL picks a mirror) into <output folder>/qwen4_tmp; needs a C++ compiler for the Q4_K helper; Linux only;\n"
    "                 the output is about 35 GiB (UD-Q2_K_XL) or 39 GiB (UD-Q4_K_XL)\n"
    "  The MoE converters need python3 with numpy and torch (and the gguf package for Qwen3.6/Qwen4, or --gguf-py DIR with the gguf-py folder of llama.cpp).\n"
    "  Install: pip install numpy torch gguf. VELTRA_PYTHON picks the interpreter.\n"
    "  .vlt is the current file name; .lbt is the old name of the same format (the engine reads both). --force skips the free-disk check.\n"
    "  Details and file sizes: docs/CONVERSION.md. Exit codes: 0 ok, 1 error, 2 usage, 5 model problem (unsupported, missing files, disk).\n";

std::string json_str_field(const json::Value& v, const char* key) { return v[key].is_string() ? v[key].as_string() : std::string(); }

int cmd_convert(const std::vector<std::string>& args) {
    std::string src, outfile, gguf, gguf_py, name;
    int threads = 0;
    bool force = false;
    std::vector<std::string> extra;
    for (size_t i = 0; i < args.size(); i++) {
        const std::string& a = args[i];
        auto val = [&](std::string* dst) { if (i + 1 >= args.size()) { fail("convert: " + a + " needs a value"); return false; } *dst = args[++i]; return true; };
        if (a == "--help" || a == "-h") { std::fputs(kConvertHelp, stdout); return kOk; }
        else if (a == "-o" || a == "--out") { if (!val(&outfile)) return kUsage; }
        else if (a == "--gguf") { if (!val(&gguf)) return kUsage; }
        else if (a == "--gguf-py") { if (!val(&gguf_py)) return kUsage; }
        else if (a == "--name") { if (!val(&name)) return kUsage; }
        else if (a == "--threads") { std::string v; if (!val(&v)) return kUsage; threads = std::max(1, std::atoi(v.c_str())); }
        else if (a == "--force") force = true;
        else if (a == "--") { extra.assign(args.begin() + static_cast<long>(i) + 1, args.end()); break; }
        else if (!a.empty() && a[0] != '-' && src.empty()) src = a;
        else { fail("convert: unknown argument " + a); std::fputs(kConvertHelp, stderr); return kUsage; }
    }
    if (src.empty() || outfile.empty()) { fail("convert needs a checkpoint folder and -o <model.vlt>"); std::fputs(kConvertHelp, stderr); return kUsage; }

    std::error_code ec;
    if (!fs::is_regular_file(fs::path(src) / "config.json", ec)) {
        fail("'" + src + "' is not a Hugging Face model folder (no config.json). Download it first, e.g. hf download Qwen/Qwen3-1.7B --local-dir <dir>");
        return kModelProblem;
    }
    std::ifstream cf(fs::path(src) / "config.json", std::ios::binary);
    std::stringstream cs;
    cs << cf.rdbuf();
    json::Value cj;
    std::string perr;
    if (!json::parse(cs.str(), &cj, &perr)) { fail("config.json cannot be parsed: " + perr); return kModelProblem; }
    const std::string model_type = json_str_field(cj, "model_type");
    const cfg::ConvertKind kind = cfg::convert_kind(model_type);
    if (kind == cfg::ConvertKind::Unsupported) {
        std::string arch;
        if (cj["architectures"].is_array() && !cj["architectures"].as_array().empty()) arch = cj["architectures"].as_array()[0].as_string("");
        fail("model_type '" + model_type + "'" + (arch.empty() ? "" : " (" + arch + ")") + " is not supported by this release. Supported: qwen3, qwen3_moe, qwen3_5_moe (Qwen3.6), qwen4_moe (Qwen4).");
        return kModelProblem;
    }

    uint64_t in_bytes = 0;
    unsigned shards = 0;
    for (const auto& e : fs::directory_iterator(src, ec))
        if (e.path().extension() == ".safetensors") { in_bytes += static_cast<uint64_t>(e.file_size(ec)); shards++; }
    if (kind == cfg::ConvertKind::Qwen4) {   // the converter fetches the shards it needs itself: the folder only has to describe the checkpoint
        if (!fs::is_regular_file(fs::path(src) / "model.safetensors.index.json", ec) || !fs::is_regular_file(fs::path(src) / "tokenizer.json", ec)) {
            fail("'" + src + "' needs model.safetensors.index.json and tokenizer.json (hf download Qwen/Qwen4-35B-A3B --include \"*.json\" \"*.jinja\" --local-dir <dir>)");
            return kModelProblem;
        }
        if (gguf.empty()) {
            fail("Qwen4 needs --gguf <Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf or Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf> (the unsloth GGUF; the second part next to it): its routed experts are copied or requantized from that file. See docs/CONVERSION.md.");
            return kUsage;
        }
    } else if (shards == 0) { fail("no *.safetensors files in " + src + " (the download is incomplete?)"); return kModelProblem; }
    if (!fs::path(outfile).has_extension()) outfile += ".vlt";
    if (fs::path(outfile).extension() == ".lbt") note("Note: .lbt is the old name of the format; the file is the same as a .vlt. Use .vlt for new files.");
    if (name.empty()) name = json_str_field(cj, "_name_or_path");
    if (name.empty()) name = fs::path(src).filename().string();

    // free disk space: the output is never bigger than ~30% of the bf16 input (4-bit weights + small tensors); --force skips the check
    fs::path outdir = fs::path(outfile).parent_path();
    if (outdir.empty()) outdir = ".";
    fs::create_directories(outdir, ec);
    uint64_t need = static_cast<uint64_t>(in_bytes * 0.30) + (1ull << 30);
    if (kind == cfg::ConvertKind::Qwen4) need = 40ull << 30;   // UD-Q2_K_XL: 34.96 GiB, UD-Q4_K_XL: 39.05 GiB; scratch shards (<output folder>/qwen4_tmp) come on top
    if (kind == cfg::ConvertKind::HybridMoe && !gguf.empty()) {   // the routed experts come from the GGUF as they are: the output is about the size of the GGUF
        const uint64_t gb = static_cast<uint64_t>(fs::file_size(gguf, ec));
        if (!ec && gb > 0) need = static_cast<uint64_t>(gb * 1.10) + (1ull << 30);
        ec.clear();
    }
    const fs::space_info sp = fs::space(outdir, ec);
    if (kind == cfg::ConvertKind::Qwen4)
        note(fmt("Checkpoint %s: model_type %s; output written to %s (about %.0f GiB, plus scratch space for the downloaded shards)", src.c_str(), model_type.c_str(), outfile.c_str(), need / 1073741824.0));
    else
        note(fmt("Checkpoint %s: model_type %s, %u shard(s), %.1f GiB; output written to %s (needs up to ~%.1f GiB free)", src.c_str(), model_type.c_str(), shards,
                 in_bytes / 1073741824.0, outfile.c_str(), need / 1073741824.0));
    if (!ec && sp.available < need && !force) {
        fail(fmt("only %.1f GiB free in %s, up to %.1f GiB needed (--force skips this check)", sp.available / 1073741824.0, outdir.string().c_str(), need / 1073741824.0));
        return kModelProblem;
    }

    if (kind == cfg::ConvertKind::Dense) {
        if (!gguf.empty()) note("Note: --gguf is not used for dense Qwen3 models.");
        ConvertProgress pr;
        std::atomic<bool> done{false};
        std::thread ticker([&] {
            int last = -1;
            while (!done.load()) {
                const uint64_t t = pr.total.load();
                const int pct = t ? static_cast<int>(100.0 * static_cast<double>(pr.done.load()) / static_cast<double>(t)) : 0;
                if (pct != last) { out_progress(pct); last = pct; }
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            }
        });
        std::string err;
        const bool ok = convert_hf_qwen3(src, outfile, name, threads, &pr, &err);
        done = true;
        ticker.join();
        out("\n");
        if (!ok) { fail("conversion failed: " + err); return kError; }
    } else {
        const std::string pydir = find_python_dir();
        if (pydir.empty()) { fail("the Python converters were not found (python/lbt_stream.py). Run veltra from a source checkout or set VELTRA_PYTHON_DIR."); return kModelProblem; }
#if defined(_WIN32)
        const std::string py = std::getenv("VELTRA_PYTHON") ? std::getenv("VELTRA_PYTHON") : "python";
#else
        const std::string py = std::getenv("VELTRA_PYTHON") ? std::getenv("VELTRA_PYTHON") : "python3";
#endif
        std::string mods = "numpy, torch";
        if ((kind == cfg::ConvertKind::HybridMoe || kind == cfg::ConvertKind::Qwen4) && gguf_py.empty()) mods += ", gguf";   // --gguf-py: the converter takes the gguf package from that folder
#if defined(_WIN32)
        const char* quiet = " >NUL 2>&1";
#else
        const char* quiet = " >/dev/null 2>&1";
#endif
        if (std::system((shq(py) + " -c \"import " + mods + "\"" + quiet).c_str()) != 0) {
            fail("the converter needs " + py + " with these packages: " + mods + ". Install them with: " + py + " -m pip install numpy torch gguf");
            return kModelProblem;
        }
        const char* script = kind == cfg::ConvertKind::Moe ? "/export_qwen3_moe_stream.py" : kind == cfg::ConvertKind::Qwen4 ? "/export_qwen4_stream.py" : "/export_qwen36_stream.py";
        std::string cmd = shq(py) + " " + shq(pydir + script) + (kind == cfg::ConvertKind::Qwen4 ? " --meta-dir " : " --model ") + shq(src) + " --out " + shq(outfile) +
                          " --threads " + std::to_string(threads > 0 ? threads : 8);
        if (!name.empty() && kind != cfg::ConvertKind::Qwen4) cmd += " --model-name " + shq(name);
        if (kind == cfg::ConvertKind::Qwen4) {
#if defined(_WIN32)
            note("Note: the Qwen4 converter has only been run on Linux (it builds a small C++ helper and uses libc).");
#endif
            cmd += " --gguf " + shq(gguf);
            if (!gguf_py.empty()) cmd += " --gguf-py " + shq(gguf_py);
        } else if (kind == cfg::ConvertKind::HybridMoe) {
            if (gguf.empty()) {
                fail("Qwen3.6 needs --gguf <Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf> (from unsloth/Qwen3.6-35B-A3B-GGUF): its routed experts are copied bit-exact from that file. See docs/CONVERSION.md.");
                return kUsage;
            }
            cmd += " --gguf " + shq(gguf);
            if (!gguf_py.empty()) cmd += " --gguf-py " + shq(gguf_py);
        } else {
            cmd += " --fmt n4";
            if (!gguf.empty()) note("Note: --gguf is only used for Qwen3.6; the Qwen3-MoE n4 export is written without it (the GGUF refinement step is in docs/CONVERSION.md).");
        }
        for (const std::string& e : extra) cmd += " " + shq(e);
        note("Running the converter (this can take a long time):\n  " + cmd);
        if (std::system(cmd.c_str()) != 0) { fail("the converter stopped with an error (see its output above)"); return kError; }
    }

    // verify: the file opens as a Veltra model, and say what it is
    lb::LbtFile f;
    lb::ModelConfig mc;
    std::string err;
    if (!f.open(outfile, &err) || !lb::parse_model_config(f, &mc, &err)) { fail("the output file does not open as a Veltra model: " + err); return kError; }
    note(fmt("Done: %s  (%.2f GiB, arch %s, %d layers, %zu tensors%s)", outfile.c_str(), static_cast<double>(plat::file_size_bytes(outfile)) / 1073741824.0, mc.arch.c_str(),
             mc.num_layers, f.tensors().size(), mc.hybrid() ? ", hybrid DeltaNet + attention" : ""));
    note("Run it with: veltra run " + outfile);
    return kOk;
}

// ---- help / dispatch ------------------------------------------------------------------------------------------------

void print_help(std::FILE* f, const Host& host) {
    std::fprintf(f,
                 "Veltra %s - CPU LLM inference (APEX)\n\n"
                 "usage: veltra <command> [options]\n"
                 "  setup    guided setup: hardware scan + auto-tune, mode (Speed / Exact), model, smoke test (veltra setup --help)\n"
                 "  tune     measure this machine again and update the tuning in config.json (--reconfigure does the same; --json prints the profile)\n"
                 "  convert  Hugging Face checkpoint -> .vlt model file (veltra convert --help)\n"
                 "  run      start the server with the config defaults and open the chat%s (veltra run [MODEL] [--verbose])\n"
                 "  serve    start the server with the config defaults in this console\n"
                 "  version  print the version\n\n"
                 "Config: %s\n"
                 "Flags you give on the command line always win over config.json. `veltra-server` is unchanged and ignores the config.\n"
                 "Exit codes: 0 ok, 1 error, 2 usage, 3 CPU not supported, 4 smoke test failed, 5 model problem\n",
                 VELTRA_VERSION, host.windows_exe ? " in the Veltra window" : " in your browser (needs a desktop session; otherwise it prints the address)",
                 cfg::config_path().empty() ? "(no data folder)" : cfg::config_path().c_str());
}

}  // namespace

bool config_exists() {
    std::error_code ec;
    const std::string p = cfg::config_path();
    return !p.empty() && fs::is_regular_file(p, ec);
}

int finish(int rc) {
    std::fflush(nullptr);
    if (g_server_thread_started) std::_Exit(rc);
    return rc;
}

std::vector<std::string> window_server_args(const std::vector<std::string>& user_args, std::string* notice) {
    if (!config_exists()) return {};
    const Machine m = scan_machine();
    Prepared p = prepare_launch(cfg::LaunchKind::Window, user_args, false, m);
    if (notice) *notice = p.notice;
    return p.launch.args;
}

int run_cli(int argc, char** argv, const Host& host) {
    int rc = kOk;
    const std::string cmd = argc > 1 ? argv[1] : "";
    std::vector<std::string> rest;
    for (int i = 2; i < argc; i++) rest.push_back(argv[i]);
    if (cmd.empty() || cmd == "help" || cmd == "--help" || cmd == "-h") {
        print_help(cmd.empty() ? stderr : stdout, host);
        rc = cmd.empty() ? kUsage : kOk;
    } else if (cmd == "version" || cmd == "--version") {
        std::printf("veltra %s\n", VELTRA_VERSION);
    } else if (cmd == "tune" || cmd == "--reconfigure") {
        rc = cmd_tune(rest);
    } else if (cmd == "setup") {
        rc = cmd_setup(rest);
    } else if (cmd == "convert") {
        rc = cmd_convert(rest);
    } else if (cmd == "serve") {
        rc = cmd_serve(rest, false);
    } else if (cmd == "run") {
        rc = cmd_serve(rest, true);
    } else {
        fail("unknown command '" + cmd + "'");
        print_help(stderr, host);
        rc = kUsage;
    }
    std::fflush(nullptr);
    return rc;
}

}  // namespace veltra::cli
