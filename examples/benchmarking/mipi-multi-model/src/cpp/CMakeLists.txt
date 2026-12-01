cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(mipi-multi-model LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")

sima_neat_apps_module(
  "mipi-multi-model"
  OUTPUT_TARGET_VAR MIPI_MULTI_MODEL_TARGET
  UNIT_TEST
  E2E_TEST
)

set(MIPI_MULTI_MODEL_UTILS "${CMAKE_CURRENT_LIST_DIR}/utils/results.cpp")
target_sources(${MIPI_MULTI_MODEL_TARGET} PRIVATE ${MIPI_MULTI_MODEL_UTILS})

# The unit test checks the result lines in process, so it compiles the utils too.
if (TARGET mipi-multi-model_unit_test)
  target_sources(mipi-multi-model_unit_test PRIVATE ${MIPI_MULTI_MODEL_UTILS})
endif()
