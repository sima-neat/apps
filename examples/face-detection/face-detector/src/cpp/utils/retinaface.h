// RetinaFace decode on the host: the priors, the box and landmark decode, and NMS.
// Core gap: Neat has no BoxDecodeType for RetinaFace, so the host decodes its raw outputs.
// src/python/utils/retinaface.py does the same in Python.
#pragma once

#include "neat.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace retinaface {

// The priors assume a 640x640 input: feature maps of 80, 40, and 20 cells.
constexpr int kInferW = 640;
constexpr int kInferH = 640;

// RetinaFace MobileNet-0.25 prior settings.
constexpr std::array<std::array<int, 2>, 3> kMinSizes = {{{16, 32}, {64, 128}, {256, 512}}};
constexpr std::array<int, 3> kSteps = {8, 16, 32};
constexpr std::array<float, 2> kVariance = {0.1f, 0.2f};

struct PreprocMeta {
  int orig_h = 0;
  int orig_w = 0;
  int padded_h = 0;
  int padded_w = 0;
  int pad_top = 0;
  int pad_left = 0;
};

struct Detection {
  float x1 = 0;
  float y1 = 0;
  float x2 = 0;
  float y2 = 0;
  float score = 0;
  std::optional<std::array<float, 10>> landmarks;
};

struct Prior {
  float cx, cy, sx, sy;
};

// A face in normalized model coordinates, before it is scaled to the image.
struct Candidate {
  float x1, y1, x2, y2, score;
  std::optional<std::array<float, 10>> landm;
};

inline std::vector<Prior> make_priors(int image_h, int image_w) {
  std::vector<Prior> priors;
  priors.reserve(16800);
  for (size_t k = 0; k < kSteps.size(); ++k) {
    const int step = kSteps[k];
    const int fh = static_cast<int>(std::ceil(static_cast<float>(image_h) / step));
    const int fw = static_cast<int>(std::ceil(static_cast<float>(image_w) / step));
    // Match RetinaFaceSpy.py: iterate H-major then W-major.
    for (int i = 0; i < fh; ++i) {
      for (int j = 0; j < fw; ++j) {
        for (int ms : kMinSizes[k]) {
          const float s_kx = static_cast<float>(ms) / static_cast<float>(image_w);
          const float s_ky = static_cast<float>(ms) / static_cast<float>(image_h);
          const float cx = (static_cast<float>(j) + 0.5f) * static_cast<float>(step) /
                           static_cast<float>(image_w);
          const float cy = (static_cast<float>(i) + 0.5f) * static_cast<float>(step) /
                           static_cast<float>(image_h);
          priors.push_back(Prior{cx, cy, s_kx, s_ky});
        }
      }
    }
  }
  return priors;
}

// The face probability of one prior from its background and face logits.
inline float face_probability(float bg, float fg) {
  const float m = std::max(bg, fg);
  const float e0 = std::exp(bg - m);
  const float e1 = std::exp(fg - m);
  return e1 / (e0 + e1);
}

// The box x1, y1, x2, y2 that one prior's four offsets dx, dy, dw, dh describe.
inline std::array<float, 4> decode_box(const Prior& p, const float* loc) {
  const float cx = p.cx + loc[0] * kVariance[0] * p.sx;
  const float cy = p.cy + loc[1] * kVariance[0] * p.sy;
  const float w = p.sx * std::exp(loc[2] * kVariance[1]);
  const float h = p.sy * std::exp(loc[3] * kVariance[1]);
  return {cx - w / 2.0f, cy - h / 2.0f, cx + w / 2.0f, cy + h / 2.0f};
}

// The five landmarks, as x, y pairs, that one prior's ten offsets describe.
inline std::array<float, 10> decode_landmarks(const Prior& p, const float* landm) {
  std::array<float, 10> lm{};
  for (int j = 0; j < 10; j += 2) {
    const float lx = landm[static_cast<size_t>(j)];
    const float ly = landm[static_cast<size_t>(j + 1)];
    lm[static_cast<size_t>(j)] = p.cx + lx * kVariance[0] * p.sx;
    lm[static_cast<size_t>(j + 1)] = p.cy + ly * kVariance[0] * p.sy;
  }
  return lm;
}

// Greedy NMS over candidates sorted best first: the indices it keeps.
// Match Python py_cpu_nms (+1 convention for area/intersection).
inline std::vector<size_t> nms(const std::vector<Candidate>& cands, float nms_iou) {
  std::vector<size_t> order(cands.size());
  for (size_t i = 0; i < cands.size(); ++i) {
    order[i] = i;
  }
  std::vector<size_t> keep_idx;
  keep_idx.reserve(cands.size());
  while (!order.empty()) {
    const size_t i = order.front();
    keep_idx.push_back(i);

    std::vector<size_t> next;
    next.reserve(order.size() > 0 ? order.size() - 1 : 0);
    const float area_i = (cands[i].x2 - cands[i].x1 + 1.0f) * (cands[i].y2 - cands[i].y1 + 1.0f);
    for (size_t p = 1; p < order.size(); ++p) {
      const size_t j = order[p];
      const float xx1 = std::max(cands[i].x1, cands[j].x1);
      const float yy1 = std::max(cands[i].y1, cands[j].y1);
      const float xx2 = std::min(cands[i].x2, cands[j].x2);
      const float yy2 = std::min(cands[i].y2, cands[j].y2);
      const float w = std::max(0.0f, xx2 - xx1 + 1.0f);
      const float h = std::max(0.0f, yy2 - yy1 + 1.0f);
      const float inter = w * h;
      const float area_j = (cands[j].x2 - cands[j].x1 + 1.0f) * (cands[j].y2 - cands[j].y1 + 1.0f);
      const float den = area_i + area_j - inter;
      const float ovr = den > 0.0f ? (inter / den) : 0.0f;
      if (ovr <= nms_iou) {
        next.push_back(j);
      }
    }
    order.swap(next);
  }
  return keep_idx;
}

inline std::vector<float> tensor_to_f32(const simaai::neat::Tensor& t) {
  if (t.dtype != simaai::neat::TensorDType::Float32)
    throw std::runtime_error("expected Float32 tensor");
  const std::vector<uint8_t> raw = t.copy_dense_bytes_tight();
  if (raw.size() % sizeof(float) != 0)
    throw std::runtime_error("tensor raw byte size is not float-aligned");
  std::vector<float> out(raw.size() / sizeof(float));
  std::memcpy(out.data(), raw.data(), raw.size());
  return out;
}

struct TensorDims4 {
  int64_t batch = 0;
  int64_t d1 = 0;
  int64_t d2 = 0;
  int64_t d3 = 0;
};

inline TensorDims4 get_tensor_dims_4d_batch1(const simaai::neat::Tensor& t,
                                             const char* tensor_name) {
  if (t.shape.size() != 4) {
    throw std::runtime_error(std::string(tensor_name) + ": expected rank-4 tensor");
  }
  TensorDims4 dims;
  dims.batch = t.shape[0];
  dims.d1 = t.shape[1];
  dims.d2 = t.shape[2];
  dims.d3 = t.shape[3];
  if (dims.batch != 1) {
    throw std::runtime_error(std::string(tensor_name) + ": expected batch size 1");
  }
  if (dims.d1 <= 0 || dims.d2 <= 0 || dims.d3 <= 0) {
    throw std::runtime_error(std::string(tensor_name) + ": invalid tensor shape");
  }
  return dims;
}

inline std::vector<float> transpose_0312_drop_batch(const std::vector<float>& in,
                                                    const TensorDims4& dims,
                                                    const char* tensor_name) {
  const size_t elems =
      static_cast<size_t>(dims.d1) * static_cast<size_t>(dims.d2) * static_cast<size_t>(dims.d3);
  if (in.size() != elems) {
    throw std::runtime_error(std::string(tensor_name) + ": unexpected raw tensor size");
  }
  std::vector<float> out(elems);
  for (int64_t a = 0; a < dims.d3; ++a) {
    for (int64_t b = 0; b < dims.d1; ++b) {
      for (int64_t c = 0; c < dims.d2; ++c) {
        const size_t src =
            (static_cast<size_t>(b) * static_cast<size_t>(dims.d2) + static_cast<size_t>(c)) *
                static_cast<size_t>(dims.d3) +
            static_cast<size_t>(a);
        const size_t dst =
            (static_cast<size_t>(a) * static_cast<size_t>(dims.d1) + static_cast<size_t>(b)) *
                static_cast<size_t>(dims.d2) +
            static_cast<size_t>(c);
        out[dst] = in[src];
      }
    }
  }
  return out;
}

inline std::vector<float> reshape_rows_grouped(const std::vector<float>& transposed,
                                               int64_t channels, int group_size,
                                               const char* tensor_name) {
  if (channels <= 0 || channels % group_size != 0) {
    throw std::runtime_error(std::string(tensor_name) + ": channels not divisible by group size");
  }
  if (transposed.size() % static_cast<size_t>(channels) != 0) {
    throw std::runtime_error(std::string(tensor_name) + ": transposed size is not channel-aligned");
  }

  const size_t cells = transposed.size() / static_cast<size_t>(channels);
  std::vector<float> rows;
  rows.reserve((transposed.size() / static_cast<size_t>(group_size)) *
               static_cast<size_t>(group_size));

  for (size_t cell = 0; cell < cells; ++cell) {
    const size_t base = cell * static_cast<size_t>(channels);
    for (int64_t off = 0; off < channels; off += group_size) {
      for (int g = 0; g < group_size; ++g) {
        rows.push_back(transposed[base + static_cast<size_t>(off) + static_cast<size_t>(g)]);
      }
    }
  }
  return rows;
}

inline void append_rows_python_style(const simaai::neat::Tensor& tensor, int group_size,
                                     const char* tensor_name, std::vector<float>& out_rows) {
  const TensorDims4 dims = get_tensor_dims_4d_batch1(tensor, tensor_name);
  const std::vector<float> raw = tensor_to_f32(tensor);
  const std::vector<float> transposed = transpose_0312_drop_batch(raw, dims, tensor_name);
  const std::vector<float> rows =
      reshape_rows_grouped(transposed, dims.d2, group_size, tensor_name);
  out_rows.insert(out_rows.end(), rows.begin(), rows.end());
}

inline void decode_outputs(const std::vector<simaai::neat::Tensor>& tensors,
                           std::vector<Detection>& out, const PreprocMeta& meta, float conf_thr,
                           float nms_iou, int top_k, int keep_top_k, bool with_landmarks) {
  if (tensors.size() != 9) {
    throw std::runtime_error("expected exactly 9 tensors for RetinaFace (got " +
                             std::to_string(tensors.size()) + ")");
  }

  // Tensors arrive as [N,H,C,W]; transpose to [N,W,H,C], then group anchors in C.
  // Order is [land2, land1, land0, box2, box1, box0, cls2, cls1, cls0].
  // Concatenate as [level0(80), level1(40), level2(20)] before RetinaFace decode.
  std::vector<float> land_rows; // flattened rows of 10
  std::vector<float> box_rows;  // flattened rows of 4
  std::vector<float> cls_rows;  // flattened rows of 2 (logits)

  append_rows_python_style(tensors[2], /*group_size=*/10, "land0", land_rows);
  append_rows_python_style(tensors[1], /*group_size=*/10, "land1", land_rows);
  append_rows_python_style(tensors[0], /*group_size=*/10, "land2", land_rows);

  append_rows_python_style(tensors[5], /*group_size=*/4, "box0", box_rows);
  append_rows_python_style(tensors[4], /*group_size=*/4, "box1", box_rows);
  append_rows_python_style(tensors[3], /*group_size=*/4, "box2", box_rows);

  append_rows_python_style(tensors[8], /*group_size=*/2, "cls0", cls_rows);
  append_rows_python_style(tensors[7], /*group_size=*/2, "cls1", cls_rows);
  append_rows_python_style(tensors[6], /*group_size=*/2, "cls2", cls_rows);

  const std::vector<Prior> priors = make_priors(kInferH, kInferW);
  if (priors.size() != 16800) {
    throw std::runtime_error("unexpected priors count: " + std::to_string(priors.size()));
  }
  const size_t num_rows = priors.size();
  if (box_rows.size() != num_rows * 4) {
    throw std::runtime_error("box rows size mismatch vs priors");
  }
  if (cls_rows.size() != num_rows * 2) {
    throw std::runtime_error("class rows size mismatch vs priors");
  }
  if (land_rows.size() != num_rows * 10) {
    throw std::runtime_error("landmark rows size mismatch vs priors");
  }

  std::vector<Candidate> cands;
  cands.reserve(2048);
  for (size_t i = 0; i < num_rows; ++i) {
    const float prob = face_probability(cls_rows[i * 2 + 0], cls_rows[i * 2 + 1]);
    if (!(prob > conf_thr)) {
      continue;
    }

    const Prior& p = priors[i];
    const std::array<float, 4> box = decode_box(p, &box_rows[i * 4]);

    Candidate cand;
    cand.x1 = box[0];
    cand.y1 = box[1];
    cand.x2 = box[2];
    cand.y2 = box[3];
    cand.score = prob;

    if (with_landmarks) {
      cand.landm = decode_landmarks(p, &land_rows[i * 10]);
    }
    cands.push_back(cand);
  }

  // Sort by score desc and keep top-k before NMS (like RetinaFaceSpy).
  std::sort(cands.begin(), cands.end(),
            [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  if (top_k > 0 && static_cast<size_t>(top_k) < cands.size()) {
    cands.resize(static_cast<size_t>(top_k));
  }

  std::vector<Candidate> kept;
  for (const size_t i : nms(cands, nms_iou)) {
    kept.push_back(cands[i]);
  }

  // Keep top-k after NMS (like RetinaFaceSpy).
  if (keep_top_k > 0 && static_cast<size_t>(keep_top_k) < kept.size()) {
    kept.resize(static_cast<size_t>(keep_top_k));
  }

  // Scale boxes from normalized model coords -> padded -> original
  out.clear();
  out.reserve(kept.size());
  for (const auto& k : kept) {
    Detection d;
    d.score = k.score;
    d.x1 = k.x1 * static_cast<float>(meta.padded_w) - static_cast<float>(meta.pad_left);
    d.x2 = k.x2 * static_cast<float>(meta.padded_w) - static_cast<float>(meta.pad_left);
    d.y1 = k.y1 * static_cast<float>(meta.padded_h) - static_cast<float>(meta.pad_top);
    d.y2 = k.y2 * static_cast<float>(meta.padded_h) - static_cast<float>(meta.pad_top);

    if (k.landm.has_value()) {
      std::array<float, 10> lm = *k.landm;
      for (int i = 0; i < 10; i += 2) {
        lm[static_cast<size_t>(i)] =
            lm[static_cast<size_t>(i)] * static_cast<float>(meta.padded_w) -
            static_cast<float>(meta.pad_left);
        lm[static_cast<size_t>(i + 1)] =
            lm[static_cast<size_t>(i + 1)] * static_cast<float>(meta.padded_h) -
            static_cast<float>(meta.pad_top);
      }
      d.landmarks = lm;
    }
    out.push_back(d);
  }
}

} // namespace retinaface
