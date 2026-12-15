// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "neat.h"

#include <string>
#include <vector>

namespace pcie_high_density {

// Core's PCIeSink takes one stream; this node routes each stream's results to its own neatpciesink
// pad.
class PcieResultSink final : public simaai::neat::Node {
public:
  PcieResultSink(int stream_count, int pcie_queue);

  std::string kind() const override {
    return "PcieMultiStreamResultSink";
  }
  std::string user_label() const override {
    return "pcie-multi-stream-result-sink";
  }
  simaai::neat::NodeCapsBehavior caps_behavior() const override {
    return simaai::neat::NodeCapsBehavior::Dynamic;
  }
  simaai::neat::MemoryContract memory_contract() const override {
    return simaai::neat::MemoryContract::AllowEitherButReport;
  }
  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;

private:
  int stream_count_ = 0;
  int pcie_queue_ = 0;
};

} // namespace pcie_high_density
