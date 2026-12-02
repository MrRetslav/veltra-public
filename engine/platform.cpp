// engine/platform.cpp - see platform.h. The only engine translation unit that includes OS headers for these calls.
#include "platform.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0A00   // GetLogicalProcessorInformationEx (APEX RC1 physical_perf_cores)
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <windows.h>
#  include <shellapi.h>
#  ifndef PSAPI_VERSION
#    define PSAPI_VERSION 2   // GetProcessMemoryInfo -> K32GetProcessMemoryInfo (kernel32)
#  endif
#  include <psapi.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <pthread.h>
#    include <sched.h>
#  endif
#endif

namespace veltra::plat {

#if defined(_WIN32)

bool map_file_ro(const std::string& path, FileMap* out, std::string* err, MapHints) {
    *out = FileMap{};
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) { if (err) *err = "cannot open " + path; return false; }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart == 0) { CloseHandle(f); if (err) *err = "empty or unreadable file " + path; return false; }
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(f); if (err) *err = "CreateFileMapping failed"; return false; }
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(m); CloseHandle(f); if (err) *err = "MapViewOfFile failed"; return false; }
    out->data = (const uint8_t*)p; out->size = (size_t)sz.QuadPart; out->h_file = f; out->h_map = m;
    return true;
}
void unmap_file(FileMap* m) {
    if (m->data) UnmapViewOfFile(m->data);
    if (m->h_map) CloseHandle((HANDLE)m->h_map);
    if (m->h_file) CloseHandle((HANDLE)m->h_file);
    *m = FileMap{};
}

bool net_init(std::string* err) {
    static int rc = [] { WSADATA wsa; return WSAStartup(MAKEWORD(2, 2), &wsa); }();
    if (rc != 0 && err) *err = "WSAStartup failed: " + std::to_string(rc);
    return rc == 0;
}

bool pin_current_thread(int cpu) {
    if (cpu < 0 || cpu >= 64) return false;   // one processor group (<= 64 logical CPUs)
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu) != 0;
}

std::string exe_dir() {
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return ".";
    std::string s(buf, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? "." : s.substr(0, k);
}

bool open_url(const std::string& url) {
    return (INT_PTR)ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL) > 32;
}

namespace {
bool make_dirs(const std::string& path) {   // mkdir -p
    for (size_t i = 1; i <= path.size(); i++) {
        if (i < path.size() && path[i] != '\\' && path[i] != '/') continue;
        const std::string part = path.substr(0, i);
        if (part.size() == 2 && part[1] == ':') continue;   // "C:"
        if (!CreateDirectoryA(part.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) return false;
    }
    const DWORD a = GetFileAttributesA(path.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}
}  // namespace

std::string app_data_dir() {
    std::string d;
    const char* o = std::getenv("VELTRA_DATA_DIR");
    if (o && *o) d = o;
    else {
        const char* a = std::getenv("APPDATA");
        if (a && *a) d = std::string(a) + "\\Veltra";
        else d = exe_dir() + "\\data";
    }
    return make_dirs(d) ? d : std::string();
}

uint64_t peak_rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc;
    std::memset(&pmc, 0, sizeof pmc);
    pmc.cb = sizeof pmc;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return 0;
    return (uint64_t)pmc.PeakWorkingSetSize;
}

#else  // POSIX

bool map_file_ro(const std::string& path, FileMap* out, std::string* err, MapHints hints) {
    *out = FileMap{};
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "cannot open " + path; return false; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size == 0) { ::close(fd); if (err) *err = "empty or unreadable file " + path; return false; }
    int flags = MAP_PRIVATE;
#ifdef MAP_POPULATE
    if (hints.populate) flags |= MAP_POPULATE;
#endif
    void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, flags, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { if (err) *err = "mmap failed"; return false; }
#ifdef MADV_WILLNEED
    if ((size_t)st.st_size < hints.willneed_below) madvise(p, (size_t)st.st_size, MADV_WILLNEED);
#endif
    out->data = (const uint8_t*)p; out->size = (size_t)st.st_size;
    return true;
}
void unmap_file(FileMap* m) {
    if (m->data) munmap((void*)m->data, m->size);
    *m = FileMap{};
}

bool net_init(std::string*) {
    // A write to a client that vanished must fail with EPIPE, not kill the process.
    std::signal(SIGPIPE, SIG_IGN);
    return true;
}

bool pin_current_thread(int cpu) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cpu;
    return false;
#endif
}

std::string exe_dir() {
#if defined(__linux__)
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        std::string s(buf, (size_t)n);
        const size_t k = s.find_last_of('/');
        if (k != std::string::npos) return s.substr(0, k);
    }
#endif
    return ".";
}

bool open_url(const std::string&) { return false; }

namespace {
bool make_dirs(const std::string& path) {   // mkdir -p
    for (size_t i = 1; i <= path.size(); i++) {
        if (i < path.size() && path[i] != '/') continue;
        const std::string part = path.substr(0, i);
        if (::mkdir(part.c_str(), 0700) != 0 && errno != EEXIST) return false;
    }
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
}  // namespace

std::string app_data_dir() {
    std::string d;
    const char* o = std::getenv("VELTRA_DATA_DIR");
    const char* x = std::getenv("XDG_DATA_HOME");
    const char* h = std::getenv("HOME");
    if (o && *o) d = o;
    else if (x && *x == '/') d = std::string(x) + "/veltra";
    else if (h && *h) d = std::string(h) + "/.local/share/veltra";
    else return {};
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    return make_dirs(d) ? d : std::string();
}

uint64_t peak_rss_bytes() {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, "VmHWM:", 6) == 0) {
            kb = std::strtoull(line + 6, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return kb * 1024;
#else
    return 0;
#endif
}

#endif

int hardware_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n ? (int)n : 1;
}

// ---- APEX RC1 (A2): physical (performance) core count
#if defined(__linux__)
static std::string rc1_read_small(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return std::string();
    char buf[4096];
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    buf[n] = 0;
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ' || s.back() == '\r')) s.pop_back();
    return s;
}
static std::vector<int> rc1_cpu_list(const std::string& s) {   // "0-3,8,10-11"
    std::vector<int> r;
    size_t i = 0;
    while (i < s.size()) {
        char* end = nullptr;
        const long a = std::strtol(s.c_str() + i, &end, 10);
        if (end == s.c_str() + i) break;
        long b = a;
        i = (size_t)(end - s.c_str());
        if (i < s.size() && s[i] == '-') {
            b = std::strtol(s.c_str() + i + 1, &end, 10);
            i = (size_t)(end - s.c_str());
        }
        for (long c = a; c <= b && c < 65536; c++) r.push_back((int)c);
        if (i < s.size() && s[i] == ',') i++;
        else break;
    }
    return r;
}
#endif

int physical_perf_cores(std::string* how) {
    std::string src;
    int n = 0;
#if defined(__linux__)
    std::vector<int> cpus = rc1_cpu_list(rc1_read_small("/sys/devices/system/cpu/online"));
    src = "physical cores";
    if (!cpus.empty()) {
        const std::vector<int> pc = rc1_cpu_list(rc1_read_small("/sys/devices/cpu_core/cpus"));   // Intel hybrid: the P-core CPUs
        if (!pc.empty()) {
            std::vector<int> k;
            for (int c : cpus) if (std::find(pc.begin(), pc.end(), c) != pc.end()) k.push_back(c);
            if (!k.empty()) { cpus = k; src = "P-cores of a hybrid CPU"; }
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof set, &set) == 0) {   // only the CPUs this process may run on
            std::vector<int> k;
            for (int c : cpus) if (c < CPU_SETSIZE && CPU_ISSET(c, &set)) k.push_back(c);
            if (!k.empty() && k.size() < cpus.size()) src += ", affinity mask";
            if (!k.empty()) cpus = k;
        }
        std::vector<std::pair<long, long>> cores;
        for (int c : cpus) {
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
            const std::string pk = rc1_read_small(base + "physical_package_id"), co = rc1_read_small(base + "core_id");
            const std::pair<long, long> id = co.empty() ? std::make_pair(-1L - c, -1L) : std::make_pair(pk.empty() ? 0L : std::atol(pk.c_str()), std::atol(co.c_str()));
            if (std::find(cores.begin(), cores.end(), id) == cores.end()) cores.push_back(id);
        }
        n = (int)cores.size();
    }
#elif defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<unsigned char> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)buf.data(), &len)) {
            std::vector<int> eff;   // EfficiencyClass per physical core (byte 1 of PROCESSOR_RELATIONSHIP; higher = faster core)
            for (DWORD off = 0; off < len;) {
                auto* e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf.data() + off);
                if (e->Relationship == RelationProcessorCore) eff.push_back(((const unsigned char*)&e->Processor)[1]);
                if (e->Size == 0) break;
                off += e->Size;
            }
            if (!eff.empty()) {
                const int mx = *std::max_element(eff.begin(), eff.end()), mn = *std::min_element(eff.begin(), eff.end());
                n = mx == mn ? (int)eff.size() : (int)std::count(eff.begin(), eff.end(), mx);
                src = mx == mn ? "physical cores" : "P-cores of a hybrid CPU";
            }
        }
    }
#endif
    if (n <= 0) {   // unknown topology: the old heuristic (x86 with SMT: half the logical CPUs)
        unsigned hw = std::max(1u, std::thread::hardware_concurrency());
#if defined(__x86_64__) || defined(_M_X64)
        if (hw >= 8 && hw % 2 == 0) hw /= 2;
#endif
        n = (int)hw;
        src = "topology unknown, logical CPUs (halved with SMT)";
    }
    if (how) *how = src;
    return std::max(1, n);
}

uint64_t available_ram_bytes() {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kb = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
    std::fclose(f);
    return (uint64_t)kb * 1024;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullAvailPhys : 0;
#else
    return 0;
#endif
}

uint64_t file_size_bytes(const std::string& path) {
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (path.empty() || !GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &a)) return 0;
    return ((uint64_t)a.nFileSizeHigh << 32) | a.nFileSizeLow;
#else
    struct stat st;
    return !path.empty() && ::stat(path.c_str(), &st) == 0 ? (uint64_t)st.st_size : 0;
#endif
}

}  // namespace veltra::plat
