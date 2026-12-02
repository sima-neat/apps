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

// The `segments` entries Insight draws as instance outlines, and the fit of a frame's entries
// into one metadata message. Mirrors sima_examples.segmentation_egress in support/python.

#pragma once

#include "neat.h"

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sima_examples::segmentation_egress {

// Keeps its keys in insertion order, as Python's json does, so both languages send the same bytes.
using Entry = nlohmann::ordered_json;

// MetadataSender rejects a message above 65507 bytes. Entries beyond this budget are left out,
// lowest confidence first, so a crowded frame still sends its best entries.
constexpr std::size_t kMetadataByteBudget = 32768;
// A mask cell belongs to the object when its value is at least half of full scale (255).
constexpr double kMaskThreshold = 0.5;

// A score rounded to three decimals.
double round_confidence(double value);

// The whole pixels the box (x1, y1, x2, y2) covers, at least one, inside the frame.
cv::Rect frame_rect(const float* box, int frame_w, int frame_h);

// The mask cells under the frame rectangle `rect`, through the model's letterbox.
cv::Rect mask_rect(const cv::Rect& rect, int frame_w, int frame_h, int mask_w, int mask_h);

// The outline, in frame pixels, of the largest region of `mask` inside `rect`, or empty when it
// has fewer than three corners.
std::vector<cv::Point> mask_polygon(const cv::Mat& mask, const cv::Rect& rect, int frame_w,
                                    int frame_h);

// The `segments` entries of `boxes` [N, 6] (x1, y1, x2, y2, score, class_id) in frame pixels and
// their letterboxed `masks` [N, mask_h, mask_w], as decode_segmentation returns them, each with
// its outline as a polygon. A detection whose mask has no outline is left out.
std::vector<Entry> segments(const std::vector<float>& boxes, const std::vector<std::uint8_t>& masks,
                            int mask_w, int mask_h, const std::vector<std::string>& labels,
                            int frame_w, int frame_h);

// The `segments` entries of one decode_segmentation result, read from its tensors. A frame with
// nothing found has zero rows.
std::vector<Entry> decoded_segments(const simaai::neat::SegmentationDecodeTensors& decoded,
                                    const std::vector<std::string>& labels, int frame_w,
                                    int frame_h);

// The `data` of one message, {key: [...]}, with the entries that fit kMetadataByteBudget,
// highest confidence first, and how many were left out.
std::pair<std::string, int> data_json(const std::string& key, std::vector<Entry> entries);

} // namespace sima_examples::segmentation_egress
