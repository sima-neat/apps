// The PointPillars grid the two model packages were compiled for, and the scatter of the pillar
// features onto the backbone's canvas on the CPU. Core gap: SimaPillarScatter documents BF16
// features, but on Neat Core 0.6.2 it fails at Graph::build on the pillar feature network's
// output with "SimaPillarScatter ingress requires typed single-plane tensors; detessellate
// image/tile inputs first".
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pointpillars {

// OpenPCDet's KITTI pointpillar.yaml: 0.16 m pillars over x 0 to 69.12 m, y -39.68 to 39.68 m,
// z -3 to 1 m, which gives a canvas of 496 rows (y) by 432 columns (x).
constexpr std::array<float, 3> kVoxelSize = {0.16f, 0.16f, 4.0f};
constexpr std::array<float, 6> kRange = {0.0f, -39.68f, -3.0f, 69.12f, 39.68f, 1.0f};
constexpr int kGridRows = 496;
constexpr int kGridCols = 432;
// The pillar feature network takes at most this many pillars of this many points.
constexpr int kMaxPillars = 12000;
constexpr int kMaxPointsPerPillar = 32;
constexpr int kPointFeatures = 10;
constexpr int kPillarFeatures = 64;

// Copies the BF16 features of pillar i, which start at features + i * feature_stride bytes, into
// canvas cell (row, column) = (coordinates[2i], coordinates[2i + 1]) of a [496, 432, 64] BF16
// canvas. It first clears the cells in `cells`, the previous frame's, and then holds this frame's
// cells there, so a frame touches only its own pillars and not the whole 27 MB canvas.
inline void scatter(const uint8_t* features, std::size_t feature_stride, const int32_t* coordinates,
                    int count, std::vector<int32_t>& cells, uint16_t* canvas) {
  constexpr std::size_t cell_bytes = kPillarFeatures * sizeof(uint16_t);
  for (const int32_t cell : cells) {
    std::memset(canvas + static_cast<std::size_t>(cell) * kPillarFeatures, 0, cell_bytes);
  }
  cells.resize(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const int32_t cell = coordinates[2 * i] * kGridCols + coordinates[2 * i + 1];
    cells[static_cast<std::size_t>(i)] = cell;
    std::memcpy(canvas + static_cast<std::size_t>(cell) * kPillarFeatures,
                features + static_cast<std::size_t>(i) * feature_stride, cell_bytes);
  }
}

} // namespace pointpillars
