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

#include "sima_examples/pose_egress.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace sima_examples::pose_egress {
namespace {

using segmentation_egress::round_confidence;

std::vector<float> float_values(const simaai::neat::Tensor& tensor) {
  const std::vector<std::uint8_t> bytes = tensor.copy_dense_bytes_tight();
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  return values;
}

} // namespace

std::vector<Entry> poses(const std::vector<float>& boxes, const std::vector<float>& keypoints) {
  const std::size_t keypoint_set = kCocoKeypointNames.size() * 3;
  if (boxes.size() / 6 != keypoints.size() / keypoint_set) {
    throw std::runtime_error("pose decode returned " + std::to_string(boxes.size() / 6) +
                             " boxes but " + std::to_string(keypoints.size() / keypoint_set) +
                             " keypoint sets");
  }
  std::vector<Entry> entries;
  for (std::size_t i = 0; i < boxes.size() / 6; ++i) {
    const float* box = boxes.data() + i * 6;
    const float* points = keypoints.data() + i * keypoint_set;
    Entry joints = Entry::array();
    for (std::size_t k = 0; k < kCocoKeypointNames.size(); ++k) {
      joints.push_back({{"name", kCocoKeypointNames[k]},
                        {"x", std::lround(points[k * 3])},
                        {"y", std::lround(points[k * 3 + 1])},
                        {"confidence", round_confidence(points[k * 3 + 2])}});
    }
    entries.push_back(
        {{"id", "pose_" + std::to_string(i + 1)},
         {"label", "person"},
         {"confidence", round_confidence(box[4])},
         {"bbox",
          {std::lround(box[0]), std::lround(box[1]), std::lround(std::max(0.0f, box[2] - box[0])),
           std::lround(std::max(0.0f, box[3] - box[1]))}},
         {"keypoints", std::move(joints)}});
  }
  return entries;
}

std::vector<Entry> decoded_poses(const simaai::neat::PoseDecodeTensors& decoded) {
  return poses(float_values(decoded.boxes), float_values(decoded.keypoints));
}

} // namespace sima_examples::pose_egress
