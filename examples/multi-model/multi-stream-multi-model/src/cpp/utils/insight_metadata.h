// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// The Insight metadata entries of one frame: objects or poses in frame pixels. The segments come
// from the shared sima_examples/segmentation_egress.h.
// Mirrors utils/insight_metadata.py in the Python implementation, so both send the same JSON.

#pragma once

#include "neat.h"
#include "sima_examples/segmentation_egress.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace insight_metadata {

using Entry = sima_examples::segmentation_egress::Entry;

// The order in which the BoxDecode pose payload emits the 17 COCO keypoints. Insight joins the
// skeleton by these names.
constexpr std::array<const char*, 17> kCocoKeypointNames = {
    "nose",           "left_eye",   "right_eye",   "left_ear",   "right_ear",   "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
    "right_hip",      "left_knee",  "right_knee",  "left_ankle", "right_ankle"};

// The `objects` entries of `boxes`, in frame pixels.
std::vector<Entry> objects(const std::vector<simaai::neat::Box>& boxes,
                           const std::vector<std::string>& labels, int frame_w, int frame_h);

// The `poses` entries of `boxes` [N, 6] in frame pixels and their `keypoints` [N, 17, 3]
// (x, y, visibility).
std::vector<Entry> poses(const std::vector<float>& boxes, const std::vector<float>& keypoints);

} // namespace insight_metadata
