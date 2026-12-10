// The line sizes of the annotated image, so that boxes and landmarks stay visible from a
// 640x640 image to a 1920x1080 one. src/python/utils/overlay.py does the same in Python.
#pragma once

#include <algorithm>

namespace overlay {

constexpr int kMinThickness = 3;
constexpr int kMinRadius = 4;

struct LineSizes {
  int thickness;
  int radius;
};

// The box thickness and the landmark radius, in pixels: the longer side / 320 and / 240,
// rounded to the nearest integer, and at least 3 and 4. Integer arithmetic, so Python gets the
// same values: 640x640 gives {3, 4} and 1920x1080 gives {6, 8}.
inline LineSizes line_sizes(int width, int height) {
  const int longer = std::max(width, height);
  return {std::max(kMinThickness, (longer + 160) / 320),
          std::max(kMinRadius, (longer + 120) / 240)};
}

} // namespace overlay
