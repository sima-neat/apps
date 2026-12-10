cmake_minimum_required(VERSION 3.16)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(face-detector LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  include(CTest)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../../../../cmake/ExampleModule.cmake")
sima_neat_apps_module("face-detector" UNIT_TEST E2E_TEST
                      OUTPUT_TARGET_VAR FACE_DETECTOR_TARGET)

# The RetinaFace decode and the overlay line sizes; the unit test includes the same headers.
target_sources(${FACE_DETECTOR_TARGET} PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/utils/overlay.h"
  "${CMAKE_CURRENT_LIST_DIR}/utils/retinaface.h"
)

