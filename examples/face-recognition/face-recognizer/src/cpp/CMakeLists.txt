cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(face-recognizer LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")
sima_neat_apps_module("face-recognizer" UNIT_TEST E2E_TEST OUTPUT_TARGET_VAR FACE_RECOGNIZER_TARGET)

# SCRFD decoding, face alignment, and the gallery; the unit test includes the same headers.
target_sources(${FACE_RECOGNIZER_TARGET} PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/utils/scrfd.h"
  "${CMAKE_CURRENT_LIST_DIR}/utils/recognition.h"
)
