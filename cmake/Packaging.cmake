# What the two archives of scripts/ci/package-apps.sh ship, besides the binaries, which
# examples/CMakeLists.txt and cmake/ExampleModule.cmake install. The runtime component is the
# customer bundle (prebuilt-apps/), and the tests component is the overlay CI unpacks over it.
# FILES_MATCHING still creates every folder it walks, so packaging deletes empty folders.

set(_python_cache PATTERN "__pycache__" EXCLUDE PATTERN ".pytest_cache" EXCLUDE
  PATTERN "*.pyc" EXCLUDE PATTERN "*.pyo" EXCLUDE)

# Each example's README.md, run.sh, setup.sh, and src/python, src/common, and src/cpp folders.
# Models, databases, and logs a local run leaves there stay out.
install(DIRECTORY examples/ DESTINATION examples COMPONENT runtime USE_SOURCE_PERMISSIONS
  FILES_MATCHING
    REGEX "/examples/[^/]+/[^/]+/(README\\.md|run\\.sh|setup\\.sh)$"
    REGEX "/examples/[^/]+/[^/]+/src/(python|common|cpp)/"
    PATTERN "tests" EXCLUDE
    PATTERN "pre-built" EXCLUDE
    PATTERN "CMakeLists.txt" EXCLUDE
    PATTERN "*.onnx" EXCLUDE
    PATTERN "*.db" EXCLUDE
    PATTERN "*.lock" EXCLUDE
    PATTERN "*.log" EXCLUDE
    ${_python_cache})

# Python examples import support/python, configs name support/labels, and support/cpp ships
# as reference source.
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

# Each example's tests folder, the repository's tests, and what tests/test.sh needs next to it.
install(DIRECTORY examples/ DESTINATION examples COMPONENT tests USE_SOURCE_PERMISSIONS
  FILES_MATCHING
    REGEX "/examples/[^/]+/[^/]+/tests/"
    PATTERN ".env.local" EXCLUDE
    ${_python_cache})
install(FILES tests/conftest.py DESTINATION examples COMPONENT tests)
install(DIRECTORY tests/ DESTINATION tests COMPONENT tests USE_SOURCE_PERMISSIONS
  PATTERN ".env.local" EXCLUDE ${_python_cache})
install(FILES deps/manifest.json DESTINATION deps COMPONENT tests)
install(PROGRAMS scripts/download_models.sh DESTINATION scripts COMPONENT tests)
install(DIRECTORY assets/datasets-test DESTINATION assets COMPONENT tests
  USE_SOURCE_PERMISSIONS PATTERN ".DS_Store" EXCLUDE)
