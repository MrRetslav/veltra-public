// engine/platform.h - the OS layer of Veltra (Linux / Android POSIX and Windows _WIN32).
// Declarations only: no OS header leaks into the engine translation units (windows.h macros stay
// inside engine/platform.cpp). Socket *types* live in engine/http.h (Winsock2 vs BSD sockets);
// process-wide socket start-up (WSAStartup / SIGPIPE) is net_init() below.
//
//   memory-mapped files : mmap / munmap            <-> CreateFileA / CreateFileMappingA / MapViewOfFile
//   sockets             : SIGPIPE ignore           <-> WSAStartup / WSACleanup (closesocket in http.h)
//   threads + affinity  : pthread_setaffinity_np   <-> SetThreadAffinityMask
//   misc                : exe directory, open a URL in the default browser (ShellExecuteA / no-op)
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace veltra::plat {

// Read-only zero-copy mapping of a whole file. Pages fault in lazily unless `populate` is set.
struct FileMap {
    const uint8_t* data = nullptr;
    size_t size = 0;
    void* h_file = nullptr;   // Win32 HANDLEs (unused on POSIX)
    void* h_map = nullptr;
};
struct MapHints {
    bool populate = false;          // POSIX MAP_POPULATE (ignored on Windows)
    size_t willneed_below = 0;      // madvise(WILLNEED) when the file is smaller than this (0 = never)
};
bool map_file_ro(const std::string& path, FileMap* out, std::string* err, MapHints hints = {});
void unmap_file(FileMap* m);   // idempotent

// Process-wide network start-up (WSAStartup on Windows, SIGPIPE ignore on POSIX). Idempotent.
bool net_init(std::string* err);

// Pins the calling thread to one logical CPU. Returns false when unsupported or refused.
bool pin_current_thread(int cpu);
int hardware_threads();
// APEX RC1 (A2): physical cores usable by this process; on hybrid CPUs only the performance cores (Linux /sys/devices/cpu_core,
// Windows EfficiencyClass). SMT siblings never count. `how` (optional) gets a short description of the source. Always >= 1.
int physical_perf_cores(std::string* how = nullptr);

// Directory of the running executable (no trailing slash); "." when unknown.
std::string exe_dir();
// Opens url in the user's default browser (Windows: ShellExecuteA "open"; Linux: xdg-open when a desktop session exists, http:// only).
// Returns false when nothing was started (headless Linux, other platforms): the caller prints the address instead.
bool open_url(const std::string& url);

// Per-user data directory of the app, created on first call (and re-checked on every call):
// env VELTRA_DATA_DIR when set, else %APPDATA%\Veltra (Windows), $XDG_DATA_HOME/veltra or ~/.local/share/veltra.
// "" when it cannot be created.
std::string app_data_dir();
// Peak resident set size of this process in bytes (Linux VmHWM, Windows PeakWorkingSetSize); 0 when unknown.
uint64_t peak_rss_bytes();
// RAM the OS can give to a new allocation without swapping (Linux MemAvailable, Windows ullAvailPhys); 0 when unknown.
uint64_t available_ram_bytes();
// Size of a file in bytes (64-bit on every platform); 0 when it does not exist or cannot be read.
uint64_t file_size_bytes(const std::string& path);

}  // namespace veltra::plat
