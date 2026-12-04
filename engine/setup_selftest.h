// engine/setup_selftest.h - self-test of the pure logic behind `veltra setup` / `veltra tune` (no model needed): CPU topology parsing against
// generated sysfs fixture trees, the thread-count choice from a bandwidth curve, config round trip + atomic write + fingerprint,
// config -> server flags precedence, prompt-cache eviction. Returns the number of failures; appends one line per check to `report`.
#pragma once
#include <string>

namespace veltra {
int run_setup_selftest(std::string& report);
}
