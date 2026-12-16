function(sima_neat_apps_add_example example_name)
  set(one_value_args OUTPUT_TARGET_VAR)
  cmake_parse_arguments(APP "" "${one_value_args}" "" ${ARGN})

  set(source_path "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
  if (NOT EXISTS "${source_path}")
    set(source_path "${CMAKE_CURRENT_SOURCE_DIR}/${example_name}/main.cpp")
  endif()
  if (NOT EXISTS "${source_path}")
    message(FATAL_ERROR "Missing example source: ${source_path}")
  endif()

  string(MAKE_C_IDENTIFIER "${CMAKE_CURRENT_SOURCE_DIR}_${example_name}" target_suffix)
  set(target_name "app_${target_suffix}")
  file(RELATIVE_PATH example_source_dir "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")

  add_executable("${target_name}" "${source_path}")

  target_link_libraries("${target_name}"
    PRIVATE
      SimaNeatApps::sima_neat
      SimaNeatApps::support_runtime
  )

  target_include_directories("${target_name}"
    PRIVATE
      ${PROJECT_SOURCE_DIR}
  )

  target_compile_definitions("${target_name}"
    PRIVATE
      SIMANEAT_APPS_EXAMPLE_SOURCE_DIR="${example_source_dir}"
  )

  set_target_properties("${target_name}" PROPERTIES OUTPUT_NAME "${example_name}")
  install(TARGETS "${target_name}" DESTINATION "${example_source_dir}/pre-built" COMPONENT runtime)

  if (APP_OUTPUT_TARGET_VAR)
    set(${APP_OUTPUT_TARGET_VAR} "${target_name}" PARENT_SCOPE)
  endif()
endfunction()

add_subdirectory(classification)
add_subdirectory(object-detection)
add_subdirectory(tracking)
add_subdirectory(segmentation)
add_subdirectory(pose-estimation)
add_subdirectory(depth-estimation)
add_subdirectory(face-detection)
add_subdirectory(face-recognition)
add_subdirectory(genai)
add_subdirectory(feature-extraction)
add_subdirectory(multi-model)
add_subdirectory(anomaly-detection)
add_subdirectory(3d-object-detection)
