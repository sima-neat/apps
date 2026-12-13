// Checks that the model can take an image of a given size. src/python/utils/images.py mirrors it.
#pragma once

#include <string>
#include <utility>

namespace images {

// The largest image the model accepts: width, height.
using ImageSize = std::pair<int, int>;

// Why the model cannot take an image of this size, or "" when it can.
inline std::string size_problem(int width, int height, ImageSize max_size) {
  if (width > max_size.first || height > max_size.second) {
    return std::to_string(width) + "x" + std::to_string(height) +
           " is larger than inference.input_max_width x inference.input_max_height (" +
           std::to_string(max_size.first) + "x" + std::to_string(max_size.second) + ")";
  }
  return "";
}

} // namespace images
