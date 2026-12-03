#include "sima_examples/example_utils.h"

#include <neat.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

using json = nlohmann::json;

namespace sima_examples {

void require(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

double time_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool infer_dims(const simaai::neat::Tensor& t, int& w, int& h) {
  w = t.width();
  h = t.height();
  if ((w <= 0 || h <= 0) && t.shape.size() >= 2) {
    h = static_cast<int>(t.shape[0]);
    w = static_cast<int>(t.shape[1]);
  }
  return (w > 0 && h > 0);
}

bool nv16_to_yuy2(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err) {
  if (t.image_format() != simaai::neat::ImageSpec::PixelFormat::NV16) {
    err = "expected NV16 tensor";
    return false;
  }
  const simaai::neat::Plane* y = nullptr;
  const simaai::neat::Plane* uv = nullptr;
  for (const auto& plane : t.planes) {
    if (plane.role == simaai::neat::PlaneRole::Y)
      y = &plane;
    if (plane.role == simaai::neat::PlaneRole::UV)
      uv = &plane;
  }
  int w = 0;
  int h = 0;
  if (!y || !uv || y->strides_bytes.empty() || uv->strides_bytes.empty() || !infer_dims(t, w, h)) {
    err = "NV16 tensor without Y/UV planes";
    return false;
  }
  // The payload is the whole mapped buffer, so plane offsets index into it.
  const std::vector<uint8_t> payload = t.copy_payload_bytes();
  const auto y_stride = static_cast<std::size_t>(y->strides_bytes[0]);
  const auto uv_stride = static_cast<std::size_t>(uv->strides_bytes[0]);
  if (static_cast<std::size_t>(uv->byte_offset) + uv_stride * static_cast<std::size_t>(h) >
      payload.size()) {
    err = "NV16 payload smaller than its planes";
    return false;
  }
  // Each row keeps its own chroma: Y and UV bytes interleave into packed 4:2:2 (Y0 U0 Y1 V0).
  out.create(h, w, CV_8UC2);
  for (int row = 0; row < h; ++row) {
    const uint8_t* y_row = payload.data() + y->byte_offset + row * y_stride;
    const uint8_t* uv_row = payload.data() + uv->byte_offset + row * uv_stride;
    uint8_t* dst = out.ptr(row);
    for (int x = 0; x < w; ++x) {
      dst[2 * x] = y_row[x];
      dst[2 * x + 1] = uv_row[x];
    }
  }
  return true;
}

bool nv16_to_bgr(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err) {
  cv::Mat yuy2;
  if (!nv16_to_yuy2(t, yuy2, err))
    return false;
  cv::cvtColor(yuy2, out, cv::COLOR_YUV2BGR_YUY2);
  return true;
}

namespace {

bool nv12_convert(const simaai::neat::Tensor& t, int code, cv::Mat& out, std::string& err) {
  const auto nv12 = t.map_nv12_read();
  if (!nv12.has_value()) {
    err = "expected NV12 tensor";
    return false;
  }
  const auto& view = nv12->view;
  // cvtColorTwoPlane only reads the views while the mapping lives, so dropping const writes
  // nothing.
  const cv::Mat y(view.height, view.width, CV_8UC1, const_cast<std::uint8_t*>(view.y),
                  static_cast<std::size_t>(view.y_stride));
  const cv::Mat uv(view.height / 2, view.width / 2, CV_8UC2, const_cast<std::uint8_t*>(view.uv),
                   static_cast<std::size_t>(view.uv_stride));
  cv::cvtColorTwoPlane(y, uv, out, code);
  return true;
}

} // namespace

bool nv12_to_bgr(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err) {
  return nv12_convert(t, cv::COLOR_YUV2BGR_NV12, out, err);
}

bool nv12_to_rgb(const simaai::neat::Tensor& t, cv::Mat& out, std::string& err) {
  return nv12_convert(t, cv::COLOR_YUV2RGB_NV12, out, err);
}

std::vector<float> tensor_to_floats(const simaai::neat::Tensor& t) {
  if (t.dtype != simaai::neat::TensorDType::Float32) {
    throw std::runtime_error("Expected Float32 tensor output");
  }
  const std::size_t bytes = t.dense_bytes_tight();
  if (bytes == 0) {
    throw std::runtime_error("Tensor output is empty");
  }
  if (bytes % sizeof(float) != 0) {
    throw std::runtime_error("Tensor plane size is not a multiple of float");
  }
  std::vector<float> out(bytes / sizeof(float));
  if (!t.copy_dense_bytes_tight_to(reinterpret_cast<std::uint8_t*>(out.data()), bytes)) {
    throw std::runtime_error("Tensor output copy failed");
  }
  return out;
}

std::string metadata_boxes_data_json(const std::string& array_key,
                                     const std::vector<MetadataBox>& boxes) {
  json data;
  data[array_key] = json::array();
  for (const auto& box : boxes) {
    data[array_key].push_back({
        {"id", box.id},
        {"label", box.label},
        {"confidence", box.confidence},
        {"bbox", {box.x, box.y, box.w, box.h}},
    });
  }
  return data.dump();
}

} // namespace sima_examples
