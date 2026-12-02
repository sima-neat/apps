cmake_minimum_required(VERSION 3.16)

project(pcie-high-density-multi-stream-object-detector-host LANGUAGES CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(PkgConfig REQUIRED)
find_package(SimaPCIeHost CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED)

pkg_check_modules(GST REQUIRED IMPORTED_TARGET
  gstreamer-1.0
  gstreamer-app-1.0
  gstreamer-rtsp-1.0
  glib-2.0
)
pkg_check_modules(YAML_CPP REQUIRED IMPORTED_TARGET yaml-cpp)

get_filename_component(APPS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)
get_filename_component(APP_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

add_executable(pcie-high-density-multi-stream-object-detector-host
  main.cpp
  "${APPS_ROOT}/support/cpp/sima_examples/config.cpp"
)

target_link_libraries(pcie-high-density-multi-stream-object-detector-host
  PRIVATE
    SimaPCIeHost::sima_neat_pcie_host
    PkgConfig::GST
    PkgConfig::YAML_CPP
    nlohmann_json::nlohmann_json
)

target_include_directories(pcie-high-density-multi-stream-object-detector-host
  PRIVATE
    "${APPS_ROOT}/support/cpp"
)

target_compile_definitions(pcie-high-density-multi-stream-object-detector-host
  PRIVATE
    PCIE_HIGH_DENSITY_SOURCE_DIR="${CMAKE_CURRENT_LIST_DIR}"
)

if(BUILD_TESTING)
  add_executable(pcie-high-density-host-unit-test
    "${APP_ROOT}/tests/cpp/test_host.cpp"
  )
  target_link_libraries(pcie-high-density-host-unit-test
    PRIVATE
      SimaPCIeHost::sima_neat_pcie_host
      PkgConfig::GST
  )
  add_test(
    NAME pcie-high-density-multi-stream-object-detector.host_unit
    COMMAND pcie-high-density-host-unit-test
  )
  set_tests_properties(pcie-high-density-multi-stream-object-detector.host_unit
    PROPERTIES LABELS "unit"
  )

  # test_process.cpp needs OpenCV for its saved-frame checks, so the e2e test leaves it out.
  add_executable(pcie-high-density-e2e-test
    "${APP_ROOT}/tests/cpp/test_e2e.cpp"
    "${APPS_ROOT}/support/cpp/sima_examples/config.cpp"
    "${APPS_ROOT}/support/cpp/sima_examples/testing/metadata_json_listener.cpp"
    "${APPS_ROOT}/support/cpp/sima_examples/testing/test_config.cpp"
  )
  target_link_libraries(pcie-high-density-e2e-test
    PRIVATE
      PkgConfig::YAML_CPP
      nlohmann_json::nlohmann_json
  )
  target_include_directories(pcie-high-density-e2e-test
    PRIVATE
      "${APPS_ROOT}/support/cpp"
  )
  target_compile_definitions(pcie-high-density-e2e-test
    PRIVATE
      PCIE_HIGH_DENSITY_APP_ROOT="${APP_ROOT}"
      PCIE_HIGH_DENSITY_HOST_BINARY="$<TARGET_FILE:pcie-high-density-multi-stream-object-detector-host>"
  )
  add_test(
    NAME pcie-high-density-multi-stream-object-detector.e2e
    COMMAND pcie-high-density-e2e-test
  )
  set_tests_properties(pcie-high-density-multi-stream-object-detector.e2e
    PROPERTIES
      LABELS "e2e"
      SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "${APPS_ROOT}"
  )
endif()
