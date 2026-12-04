// engine/veltra_cli.h - the `veltra` command: setup, tune, run, serve (docs/SETUP.md).
// Linux: engine/veltra_main.cpp calls run_cli(). Windows: engine/win_app.cpp (veltra.exe, GUI subsystem) calls it for the console
// subcommands and uses window_server_args() when it opens the desktop window.
#pragma once
#include <string>
#include <vector>

namespace veltra::cli {

struct Host {
    bool windows_exe = false;   // veltra.exe: `run` is handled by the window code, the help text says so
};

// argv[0] is the program name; argv[1] the subcommand (setup | tune | run | serve | version | help | --help). Returns the exit code:
// 0 ok, 1 error, 2 usage, 3 this CPU is not supported, 4 smoke test failed, 5 model problem (missing, does not fit, needs a login).
// `serve` and `run` only return when the server cannot start.
int run_cli(int argc, char** argv, const Host& host);

// The exit value for main() / WinMain(): flushes the output and, when the setup smoke test left its server thread behind (it cannot be
// joined), ends the process right here (_Exit) instead of returning.
int finish(int rc);

// <app data dir>/config.json exists
bool config_exists();

// Windows window start: the config as server arguments (mode, models folder, default model, threads, prompt cache; the variables the
// engine reads are set in this process), leaving out what `user_args` already say. Empty without a config. `notice` (optional) gets a
// line for the user when the config was made on another machine (tuning is then left out) or cannot be read.
std::vector<std::string> window_server_args(const std::vector<std::string>& user_args, std::string* notice);

}  // namespace veltra::cli
