# High-density detector E2E tests

The E2E tests run C++ and Python separately with H.264 and H.265. For each codec, they select one 1280×720 source at 30 FPS or 29.97 FPS, verified with OpenCV, from `SIMANEAT_TEST_RTSP_H264_URLS` or `SIMANEAT_TEST_RTSP_H265_URLS` and open it 20 times. Configure each source with the matching codec, no B-frames, and a one-second-or-shorter keyframe interval; the tests trust this configuration instead of inspecting codec and B-frame metadata. Use footage containing objects recognized by the configured model; every stream must produce at least one detection. This tests 20 application streams with one unique publisher per codec.

The test receiver, rather than the application, owns the warm-up and the measurement. After it observes 100 unique metadata frames from every stream, it counts unique received frames over a 9 s window. The floors depend on the DevKit's SOM, which the test reads from `MemTotal` in `/proc/meminfo`. A `MemTotal` above 8 GiB means a 16 GiB SOM, because an 8 GiB SOM cannot report more. Aggregate throughput must exceed 550 FPS on a 16 GiB SOM and 500 FPS on an 8 GiB SOM. Every stream must exceed half its even share of that floor, 13.75 FPS or 12.5 FPS, so a starved stream fails. If `/proc/meminfo` has no `MemTotal`, the test fails instead of guessing a floor. A guessed floor would either hide a drop on a 16 GiB SOM or fail a healthy 8 GiB SOM.

Each run prints its throughput and floors as one JSON line per codec. pytest shows this line only for a failed test, so add `PYTEST_ADDOPTS=-rP` to see it for a passed Python test. The rate counts only unique messages that the receiver accepts. Nonblocking sends that are dropped before delivery do not count. The receiver validates the object-detection schema, channel, stream and frame identity, and PTS on every message. Every stream must also produce at least one useful detection. Video publishing remains enabled, but the test does not measure browser rendering.

The initial per-stream progress deadline defaults to 90000 ms and the ongoing measured-stream deadline defaults to 30000 ms. Override them with `SIMANEAT_APPS_HIGH_DENSITY_INITIAL_PROGRESS_TIMEOUT_MS` and `SIMANEAT_APPS_HIGH_DENSITY_STREAM_PROGRESS_TIMEOUT_MS`. `SIMANEAT_APPS_TEST_TIMEOUT_MS` remains the total test timeout (default 180000 ms). Missing-stream failures report both warm-up and measured counts. After the window ends, the receiver sends `SIGINT` to the continuously running application and requires a clean exit within five seconds; a forced kill fails the test.

From the repository root on Modalix, use an explicit local environment file containing the codec URLs and an absolute shared model directory. For a focused run, supply a complete local scope with this example enabled and other examples disabled. The current scope validator requires entries for every example:

```bash
export SIMANEAT_APPS_TEST_SCOPE_FILE=/path/to/local-scope.yaml
export SIMANEAT_APPS_TEST_MODELS_DIR=/path/to/models
./tests/test.sh --e2e --cpp --strict --config /path/to/test.env
./tests/test.sh --e2e --python --strict --config /path/to/test.env
```
