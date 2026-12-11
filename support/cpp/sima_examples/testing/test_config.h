#pragma once

#include "sima_examples/config.h"

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace sima_examples::testing {

using ConfigScalars = std::map<std::string, std::string>;
using ConfigLists = std::map<std::string, std::vector<std::string>>;
// A list of mappings by key, such as one "model" entry per stream, each entry by field.
using ConfigEntries = std::map<std::string, std::vector<ConfigScalars>>;

// Locate examples/*/<example_name>/src/common/config.yaml from the apps root.
std::filesystem::path example_common_config_path(const std::string& example_name);

// Load the shipped src/common/config.yaml for an example, placeholders included, as the e2e
// writers copy it.
const Config& example_common_config(const std::string& example_name);

// The shipped config at path read as an edited copy: each placeholder in a value holds its test
// value, such as 127.0.0.1 for <insight-host-ip>, so a unit test reads every key. A placeholder
// without a test value throws with its name. Mirrors shipped_config in tests/utils/config_cases.py.
Config shipped_config(const std::filesystem::path& path);

// Resolve the configured model filename under the active test model directory.
std::string configured_model_path(const std::string& example_name, const std::string& models_dir);

// Every model the scope runs this example's e2e suite with, in scope order: the suite's
// model first, then the variants when SIMANEAT_APPS_TEST_MODEL_VARIANTS=1 added them to
// SIMANEAT_APPS_TEST_MODEL_FILES. Falls back to the single configured model.
std::vector<std::string> configured_model_paths(const std::string& example_name,
                                                const std::string& models_dir);

// The name an e2e case runs under: `case_name` alone when the suite has one model, or
// `case_name_<model id>` when it runs the same case with several, so output directories
// and [OK]/[FAIL] lines tell the runs apart.
std::string model_case_label(const std::string& case_name, const std::string& model_path,
                             std::size_t model_count);

// Read a required scalar from an example src/common/config.yaml under:
// <section>.<key>
int e2e_int(const std::string& example_name, const std::string& section, const std::string& key);

// Write an e2e runtime config by starting from src/common/config.yaml and applying
// only test-harness overrides. The generated config omits testing.* keys. It holds the
// scalars of src/common/config.yaml, and a list or a list of mappings only when given here.
std::filesystem::path write_e2e_config(const std::string& example_name,
                                       const std::filesystem::path& config_path,
                                       const ConfigScalars& overrides,
                                       const ConfigLists& list_overrides = {},
                                       const ConfigEntries& entry_overrides = {});

} // namespace sima_examples::testing
