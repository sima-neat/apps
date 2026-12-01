// Copyright 2026 SiMa Technologies, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "results.h"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace results {

std::string classification_line(const std::vector<float>& values) {
  const auto best = std::max_element(values.begin(), values.end());
  std::ostringstream line;
  line << std::fixed << std::setprecision(3) << "class_id=" << best - values.begin()
       << " score=" << *best;
  return line.str();
}

std::string depth_line(const std::vector<float>& values) {
  const auto [smallest, largest] = std::minmax_element(values.begin(), values.end());
  std::ostringstream line;
  line << std::fixed << std::setprecision(3) << "depth min=" << *smallest << " max=" << *largest;
  return line.str();
}

} // namespace results
