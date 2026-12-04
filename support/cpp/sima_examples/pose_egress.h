// Copyright 2026 SiMa Technologies, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The `poses` entries Insight draws as skeletons. Mirrors sima_examples.pose_egress in
// support/python.

#pragma once

#include "neat.h"
#include "sima_examples/segmentation_egress.h"

#include <array>
#include <vector>

namespace sima_examples::pose_egress {

using Entry = segmentation_egress::Entry;

// The order in which the BoxDecode pose payload emits the 17 COCO keypoints. Insight joins the
// skeleton by these names.
constexpr std::array<const char*, 17> kCocoKeypointNames = {
    "nose",           "left_eye",   "right_eye",   "left_ear",   "right_ear",   "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
    "right_hip",      "left_knee",  "right_knee",  "left_ankle", "right_ankle"};

// The `poses` entries of `boxes` [N, 6] in frame pixels and their `keypoints` [N, 17, 3]
// (x, y, visibility). A pose has no `id`: Insight colors a pose by its `id`, and an index within
// the frame would change a person's color whenever the order changes.
std::vector<Entry> poses(const std::vector<float>& boxes, const std::vector<float>& keypoints);

// The `poses` entries of one decode_pose result, read from its tensors. A frame with nothing
// found has zero rows.
std::vector<Entry> decoded_poses(const simaai::neat::PoseDecodeTensors& decoded);

} // namespace sima_examples::pose_egress
