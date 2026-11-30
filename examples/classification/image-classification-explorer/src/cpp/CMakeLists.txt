cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(image-classification-explorer LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")
sima_neat_apps_module("image-classification-explorer" UNIT_TEST E2E_TEST
                      OUTPUT_TARGET_VAR EXPLORER_TARGET)

# The crop, the top-1 class, and the report; the unit test includes the same headers.
target_sources(${EXPLORER_TARGET} PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/utils/classify.h"
  "${CMAKE_CURRENT_LIST_DIR}/utils/preprocess.h"
  "${CMAKE_CURRENT_LIST_DIR}/utils/report.h"
)
