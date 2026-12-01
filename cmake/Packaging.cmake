# What the bundle (runtime) and the test bundle (tests) ship, except the binaries and deps/*.json.

# REGEX matches the absolute path, so it starts at this checkout's examples folder.
string(REGEX REPLACE "([][+.*()^$?|\\\\])" "\\\\\\1" _examples "${CMAKE_CURRENT_SOURCE_DIR}/examples")
set(_python_cache PATTERN "__pycache__" EXCLUDE PATTERN ".pytest_cache" EXCLUDE
  PATTERN "*.pyc" EXCLUDE PATTERN "*.pyo" EXCLUDE)

# Models, databases, and logs a local run leaves in an example stay out.
install(DIRECTORY examples/ DESTINATION examples COMPONENT runtime USE_SOURCE_PERMISSIONS
  FILES_MATCHING
    REGEX "^${_examples}/[^/]+/[^/]+/(README\\.md|run\\.sh|setup\\.sh)$"
    REGEX "^${_examples}/[^/]+/[^/]+/src/(python|common|cpp)/"
    PATTERN "tests" EXCLUDE
    PATTERN "pre-built" EXCLUDE
    PATTERN "CMakeLists.txt" EXCLUDE
    PATTERN "*.onnx" EXCLUDE
    PATTERN "*.db" EXCLUDE
    PATTERN "*.lock" EXCLUDE
    PATTERN "*.log" EXCLUDE
    ${_python_cache})

install(FILES support/README.md DESTINATION support COMPONENT runtime)
install(DIRECTORY support/labels support/python DESTINATION support COMPONENT runtime
  USE_SOURCE_PERMISSIONS ${_python_cache})
install(DIRECTORY support/cpp/sima_examples DESTINATION support/cpp COMPONENT runtime
  USE_SOURCE_PERMISSIONS PATTERN "testing" EXCLUDE)
install(DIRECTORY assets/datasets DESTINATION assets COMPONENT runtime
  USE_SOURCE_PERMISSIONS PATTERN ".DS_Store" EXCLUDE)
# neat-genai-studio's run.sh update runs this copy, so it fetches with the script of its own
# version.
install(PROGRAMS scripts/get-example.sh DESTINATION scripts COMPONENT runtime)

install(DIRECTORY examples/ DESTINATION examples COMPONENT tests USE_SOURCE_PERMISSIONS
  FILES_MATCHING
    REGEX "^${_examples}/[^/]+/[^/]+/tests/"
    PATTERN ".env.local" EXCLUDE
    ${_python_cache})
install(FILES tests/conftest.py DESTINATION examples COMPONENT tests)
install(DIRECTORY tests/ DESTINATION tests COMPONENT tests USE_SOURCE_PERMISSIONS
  PATTERN ".env.local" EXCLUDE ${_python_cache})
install(FILES deps/manifest.json DESTINATION deps COMPONENT tests)
install(PROGRAMS scripts/download_models.sh DESTINATION scripts COMPONENT tests)
install(DIRECTORY assets/datasets-test DESTINATION assets COMPONENT tests
  USE_SOURCE_PERMISSIONS PATTERN ".DS_Store" EXCLUDE)
