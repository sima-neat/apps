// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// The Insight metadata entries of one frame: objects in frame pixels. The segments come from the
// shared sima_examples/segmentation_egress.h, and the poses from sima_examples/pose_egress.h.
// Mirrors utils/insight_metadata.py in the Python implementation, so both send the same JSON.

#pragma once

#include "neat.h"
#include "sima_examples/segmentation_egress.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace insight_metadata {

using Entry = sima_examples::segmentation_egress::Entry;

// The `objects` entries of `boxes`, in frame pixels.
std::vector<Entry> objects(const std::vector<simaai::neat::Box>& boxes,
                           const std::vector<std::string>& labels, int frame_w, int frame_h);

} // namespace insight_metadata
