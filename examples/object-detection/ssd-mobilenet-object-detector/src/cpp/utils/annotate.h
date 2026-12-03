// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// The annotated images' file names. Mirrors utils/annotate.py in the Python implementation.

#pragma once

#include "sima_examples/image_folder.h"

#include <filesystem>
#include <string>

namespace annotate {

// The annotated PNG's file name. It keeps the source extension, so frame.jpg and frame.png do
// not write the same file.
inline std::string output_name(const std::filesystem::path& image_path) {
  return sima_examples::output_name(image_path, "_" + image_path.extension().string().substr(1));
}

} // namespace annotate
