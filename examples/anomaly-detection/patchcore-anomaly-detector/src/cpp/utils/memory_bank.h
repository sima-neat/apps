#pragma once

#include <opencv2/core/mat.hpp>

/// The PatchCore memory bank on the host, as utils/memory_bank.py is in Python: memory_bank.npy
/// holds the coreset, and bank_meta.json pins it to the model it was built for.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace patchcore {

/// The file's SHA-256 in lowercase hex, which pins bank_meta.json to its model and bank files.
std::string sha256_file(const std::filesystem::path& path);

/// A dense (H, W, C) tensor of patch-feature embeddings, row-major with C fastest.
struct PatchEmbeddings {
  int height = 0;
  int width = 0;
  int channels = 0;
  std::vector<float> values; // size == height * width * channels

  [[nodiscard]] std::size_t patch_count() const {
    return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  }
};

/// The model output as (H, W, C), finding the channel axis in `shape` so an NCHW output reads
/// too.
PatchEmbeddings extract_hwc(const std::vector<int64_t>& shape, std::vector<float> flat,
                            int embed_dim);

/// Nearest-neighbor distance from every patch in an image to the memory bank.
struct AnomalyResult {
  std::vector<float> score_map; // size == height * width, row-major (H, W)
  float image_score = 0.0f;     // PatchCore-reweighted image-level anomaly score
};

/// The row indices of a greedy farthest-point coreset of the (n, embed_dim) `vectors`,
/// max(1, round(n * ratio)) of them, chosen in the full embedding space.
std::vector<std::size_t> greedy_coreset_indices(const std::vector<float>& vectors,
                                                std::size_t embed_dim, double ratio,
                                                std::uint64_t seed);

/// Coreset of "normal" patch-feature vectors, plus nearest-neighbor anomaly scoring.
class MemoryBank {
public:
  MemoryBank() = default;

  static MemoryBank load(const std::filesystem::path& path);
  void save(const std::filesystem::path& path) const;

  /// Pool every patch of every image, then keep a coreset of `coreset_ratio` of them.
  static MemoryBank build(const std::vector<PatchEmbeddings>& per_image_embeddings,
                          double coreset_ratio, std::uint64_t seed);

  /// Each patch's nearest-bank distance, and the image score reweighted as the paper's Eq. 7-8
  /// do. With `num_neighbors` <= 1, the image score is the map's maximum.
  [[nodiscard]] AnomalyResult score(const PatchEmbeddings& embeddings, int num_neighbors) const;
  [[nodiscard]] AnomalyResult score(const cv::Mat& patches, int num_neighbors) const;

  [[nodiscard]] std::size_t size() const {
    return num_vectors_;
  }
  [[nodiscard]] std::size_t embed_dim() const {
    return embed_dim_;
  }
  [[nodiscard]] bool empty() const {
    return num_vectors_ == 0;
  }

private:
  std::vector<float> vectors_; // row-major (num_vectors_, embed_dim_)
  std::size_t num_vectors_ = 0;
  std::size_t embed_dim_ = 0;
};

/// `p`-th percentile (linear interpolation, matching numpy.percentile's default)
/// of a list of per-image anomaly scores. Throws if `scores` is empty.
float percentile_threshold(std::vector<float> scores, double percentile);

/// A patch distance as the 0 to 1 confidence Insight shows as a percentage: 0.5 at the
/// calibrated threshold, 1 at twice the threshold or more.
double confidence(double score, double threshold);

/// bank_meta.json: what a scoring run needs to trust and read memory_bank.npy.
struct BankMeta {
  std::string model_sha256;
  // Pins this metadata to the memory_bank.npy its threshold was derived from.
  // Empty when absent from bank_meta.json; verify_bank_hash then skips the check.
  std::string bank_sha256;
  std::string model_filename;
  std::string backbone;
  std::string torchvision_weights;
  int embed_dim = 0;
  int patch_grid_h = 0;
  int patch_grid_w = 0;
  double coreset_ratio = 0.0;
  std::uint64_t seed = 0;
  int num_nominal_images = 0;
  int bank_size = 0;
  int num_neighbors = 0;
  double gaussian_sigma = 0.0;
  double threshold_value = 0.0;
  double threshold_percentile = 0.0;
  int threshold_num_images = 0;
  // Map value at which a region is outlined, separate from threshold_value. If absent,
  // recalibrate.
  bool has_patch_threshold = false;
  double patch_threshold_value = 0.0;
  std::string created_at;
};

BankMeta load_bank_meta(const std::filesystem::path& path);
void save_bank_meta(const std::filesystem::path& path, const BankMeta& meta);

/// The per-patch scores of `result`, a grid_h x grid_w map, upsampled to a side x side
/// CV_32FC1 map and smoothed with `sigma`; the map covers the whole frame.
cv::Mat anomaly_map(const AnomalyResult& result, int grid_h, int grid_w, int side, double sigma);

/// Current UTC time as "%Y-%m-%dT%H:%M:%SZ", for `BankMeta::created_at`.
std::string current_utc_timestamp();

/// Throws `std::runtime_error` if `meta.model_sha256` does not match the sha256
/// of `model_path`.
void verify_bank_matches_model(const BankMeta& meta, const std::filesystem::path& model_path);

/// Throws when `meta.bank_sha256` is set and `bank_path` is not the bank the threshold came
/// from.
void verify_bank_hash(const BankMeta& meta, const std::filesystem::path& bank_path);

} // namespace patchcore
