// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// The boxes in a BBOX payload: a 32-bit count followed by that many 24-byte box records.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace pcie_high_density {

struct Box {
  float x1 = 0.0F;
  float y1 = 0.0F;
  float x2 = 0.0F;
  float y2 = 0.0F;
  float score = 0.0F;
  int class_id = -1;
};

struct RawBox {
  std::int32_t x = 0;
  std::int32_t y = 0;
  std::int32_t w = 0;
  std::int32_t h = 0;
  float score = 0.0F;
  std::int32_t class_id = -1;
};

static_assert(sizeof(RawBox) == 24U);

// Boxes clamped to a width x height frame. Throws when the count exceeds the payload or top_k.
inline std::vector<Box> parse_bbox_payload(const std::uint8_t* data, std::size_t size, int width,
                                           int height, int top_k) {
  if (!data || size < sizeof(std::uint32_t)) {
    throw std::runtime_error("BBOX payload is smaller than its count header");
  }

  std::uint32_t count = 0;
  std::memcpy(&count, data, sizeof(count));
  const std::size_t capacity = (size - sizeof(count)) / sizeof(RawBox);
  if (count > capacity) {
    throw std::runtime_error("BBOX count exceeds payload capacity");
  }
  if (top_k > 0 && count > static_cast<std::uint32_t>(top_k)) {
    throw std::runtime_error("BBOX count exceeds inference.max_detections");
  }

  std::vector<Box> boxes;
  boxes.reserve(count);
  const std::uint8_t* records = data + sizeof(count);
  for (std::size_t index = 0; index < count; ++index) {
    RawBox raw{};
    std::memcpy(&raw, records + index * sizeof(RawBox), sizeof(raw));
    const float x1 = std::clamp(static_cast<float>(raw.x), 0.0F, static_cast<float>(width));
    const float y1 = std::clamp(static_cast<float>(raw.y), 0.0F, static_cast<float>(height));
    const float x2 = std::clamp(static_cast<float>(raw.x + raw.w), 0.0F, static_cast<float>(width));
    const float y2 =
        std::clamp(static_cast<float>(raw.y + raw.h), 0.0F, static_cast<float>(height));
    boxes.push_back(Box{x1, y1, x2, y2, raw.score, raw.class_id});
  }
  return boxes;
}

} // namespace pcie_high_density
