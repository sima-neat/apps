cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(pcie-high-density-multi-stream-object-detector LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")

sima_neat_apps_module(
  "pcie-high-density-multi-stream-object-detector"
  UNIT_TEST
  OUTPUT_TARGET_VAR PCIE_HIGH_DENSITY_TARGET
)

set(PCIE_HIGH_DENSITY_UTILS "${CMAKE_CURRENT_LIST_DIR}/utils/pcie_result_sink.cpp")
target_sources("${PCIE_HIGH_DENSITY_TARGET}" PRIVATE ${PCIE_HIGH_DENSITY_UTILS})

# The unit test routes results through the demux element in process, so it compiles the utils too.
if(TARGET pcie-high-density-multi-stream-object-detector_unit_test)
  target_sources(pcie-high-density-multi-stream-object-detector_unit_test
    PRIVATE ${PCIE_HIGH_DENSITY_UTILS})
endif()
