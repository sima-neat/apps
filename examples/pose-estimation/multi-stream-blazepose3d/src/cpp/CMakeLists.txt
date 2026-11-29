cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(multi-stream-blazepose3d LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")

sima_neat_apps_module(
  "multi-stream-blazepose3d"
  OUTPUT_TARGET_VAR BLAZEPOSE3D_TARGET
  UNIT_TEST
  E2E_TEST
)

set(BLAZEPOSE3D_UTILS "${CMAKE_CURRENT_LIST_DIR}/utils/pose.cpp")
target_sources(${BLAZEPOSE3D_TARGET} PRIVATE ${BLAZEPOSE3D_UTILS})

# The unit test checks the pose logic in process, so it compiles the utils too.
if (TARGET multi-stream-blazepose3d_unit_test)
  target_sources(multi-stream-blazepose3d_unit_test PRIVATE ${BLAZEPOSE3D_UTILS})
endif()
