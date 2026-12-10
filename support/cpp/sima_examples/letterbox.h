#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sima_examples {

// Where Neat's centered letterbox places a frame in a model input, to map boxes back or letterbox
// images on the host. Mirrors sima_examples.letterbox in support/python.

// Where a frame lands in the model input: scaled to `width` x `height` pixels at `pad_left`,
// `pad_top`. Frame pixels times `scale_x` and `scale_y` are model-input pixels.
struct Letterbox {
  int width = 0;
  int height = 0;
  int pad_left = 0;
  int pad_top = 0;
  float scale_x = 1.0f;
  float scale_y = 1.0f;
};

// As Neat Core 0.6.2 places it: the axis of the smaller scale fills the input, the other rounds
// up in float32, and the left or top pad is half the free space, rounded down.
inline Letterbox letterbox(int frame_width, int frame_height, int input_width, int input_height) {
  if (frame_width <= 0 || frame_height <= 0 || input_width <= 0 || input_height <= 0) {
    throw std::invalid_argument("letterbox needs positive sizes, got a " +
                                std::to_string(frame_width) + "x" + std::to_string(frame_height) +
                                " frame in a " + std::to_string(input_width) + "x" +
                                std::to_string(input_height) + " input");
  }
  const std::int64_t rows_at_input_width = std::int64_t{frame_height} * input_width;
  const std::int64_t columns_at_input_height = std::int64_t{frame_width} * input_height;
  Letterbox fit;
  if (rows_at_input_width < columns_at_input_height) {
    fit.width = input_width;
    fit.height = static_cast<int>(std::ceil(static_cast<float>(rows_at_input_width) /
                                            static_cast<float>(frame_width)));
  } else {
    fit.width = static_cast<int>(std::ceil(static_cast<float>(columns_at_input_height) /
                                           static_cast<float>(frame_height)));
    fit.height = input_height;
  }
  fit.pad_left = (input_width - fit.width) / 2;
  fit.pad_top = (input_height - fit.height) / 2;
  fit.scale_x = static_cast<float>(fit.width) / static_cast<float>(frame_width);
  fit.scale_y = static_cast<float>(fit.height) / static_cast<float>(frame_height);
  return fit;
}

} // namespace sima_examples
