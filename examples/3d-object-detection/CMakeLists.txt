foreach(example IN ITEMS
    pointpillars-lidar-detector
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${example}/src/cpp/CMakeLists.txt")
    add_subdirectory(${example}/src/cpp "${example}_cpp")
  endif()
endforeach()
