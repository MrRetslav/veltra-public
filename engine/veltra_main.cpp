// engine/veltra_main.cpp - main() of the `veltra` command on Linux (setup | tune | run | serve). On Windows veltra.exe is
// engine/win_app.cpp, which calls the same run_cli().
#include "veltra_cli.h"

int main(int argc, char** argv) {
    veltra::cli::Host host;
    return veltra::cli::finish(veltra::cli::run_cli(argc, argv, host));
}
