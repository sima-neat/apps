#pragma once

#include <neat.h>
#include "neat/nodes.h"
#include "neat/models.h"

#include <opencv2/core/mat.hpp>
#include <opencv2/videoio.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace sima_examples {

void require(bool cond, const std::string& msg);
double time_ms();

bool infer_dims(const simaai::neat::Tensor& t, int& w, int& h);

// A decoded NV12 frame as BGR or RGB, converted from a view of its mapped planes with no copy.
bool nv12_to_bgr(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err);
bool nv12_to_rgb(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err);
// A decoded 4:2:2 frame (NV16, as most USB webcams decode) as packed 4:2:2 (CV_8UC2, Y0 U0 Y1
// V0), every row keeping its own chroma. Reads the Y and UV planes at their own offsets and
// strides; cv::COLOR_YUV2BGR_YUY2 converts the result.
bool nv16_to_yuy2(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err);
// The same frame to BGR on the CPU, for occasional saved frames.
bool nv16_to_bgr(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err);

// A float32 tensor's values, copied once into the returned vector. Throws for another type.
std::vector<float> tensor_to_floats(const simaai::neat::Tensor& t);

struct MetadataBox {
  std::string id;
  std::string label;
  float confidence = 0.0f;
  float x = 0.0f;
  float y = 0.0f;
  float w = 0.0f;
  float h = 0.0f;
};

std::string metadata_boxes_data_json(const std::string& array_key,
                                     const std::vector<MetadataBox>& boxes);

} // namespace sima_examples
