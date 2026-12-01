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

// The printed result lines of the models whose results do not go to Insight. Mirrors
// utils/results.py in the Python implementation, so both implementations print the same lines.

#pragma once

#include <string>
#include <vector>

namespace results {

// The highest-scoring class of a classification output, and its score.
std::string classification_line(const std::vector<float>& values);

// The smallest and largest values of a depth map.
std::string depth_line(const std::vector<float>& values);

} // namespace results
