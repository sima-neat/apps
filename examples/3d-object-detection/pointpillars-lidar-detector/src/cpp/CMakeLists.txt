cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(pointpillars-lidar-detector LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")
sima_neat_apps_module("pointpillars-lidar-detector" UNIT_TEST E2E_TEST
                      OUTPUT_TARGET_VAR POINTPILLARS_TARGET)

# The scatter, the anchor-head decode, and the bird's-eye view; the unit test includes the same
# headers.
target_sources(${POINTPILLARS_TARGET} PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/utils/anchor_head.h"
  "${CMAKE_CURRENT_LIST_DIR}/utils/bev_image.h"
  "${CMAKE_CURRENT_LIST_DIR}/utils/pillars.h"
)
