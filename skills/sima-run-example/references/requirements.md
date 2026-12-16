# Requirements

How to read what an example needs from its README and `config.yaml`, and how to check its
run. Every Apps README has the sections `Prerequisites`, `Install Apps`, `Prepare the Model`,
`Configure`, and `Run`, in that order. A section such as `Prepare Insight` or
`Prepare the Input` may follow `Prepare the Model`, and `Expected Result` and
`Troubleshooting` may follow `Run`.

## The input kind

Read `input`, or `io` when there is no `input`, in the config that step 3 of the skill chose.
Its comments list the other input types and the keys each reads.

| The config has | The input kind is | The input comes from |
|---|---|---|
| `input.type: rtsp`, or an `rtsp://` URL in `input.source` | RTSP streams, one per `input.source` entry | a catalog video that Insight streams |
| `input.source` set to a folder, such as `assets/datasets/coco` | a folder of images | the folder under `assets/datasets/` |
| `io.input_dir` set to a folder | a folder of images | the folder under `assets/datasets/` |
| `input.type: usb` or `mipi` | a camera on the DevKit | the camera, found as `Configure` says |
| `input` with only `width`, `height`, and `fps` | the MIPI camera the README names, one stream | the camera, found as `Configure` says |
| `input.type: http` | an MJPEG stream over HTTP | an Insight stream or a camera URL |
| `input.source` set to a `.wav` file, such as `assets/datasets/speech/sample.wav`, with no `input.type` or `input.type: file` | a recording | the shipped WAV file under `assets/datasets/speech/`; a speech example |
| `input.type: microphone` | a microphone on the DevKit | an ALSA capture device that `arecord -L` lists, set in `input.source`; `live-speech-transcriber` only |
| no `input` | nothing to supply, such as a GenAI example | the README's `Configure` section |

An example that takes several input types sets one in the packaged config. Run that type
unless the user asked for another. An `input.source` list with several entries asks for one
stream per entry. Supply as many streams as the packaged list holds, even when the README
allows fewer, unless the user named a number.

## The input the README names

Read `Prerequisites` and each `Prepare` section for the input the example was made for:

- For RTSP, the README names a catalog asset path, such as
  `<source_id>/<profile>/<profile>_<codec>.mp4`, and the FPS to stream it at. Use both
  exactly.
- For images, the README names the folder under `assets/datasets/`, and the config's
  `input.source` or `io.input_dir` holds the same folder.
- For speech, the README names the shipped recording, `assets/datasets/speech/sample.wav`,
  and the packaged config reads it. Use it unless the user asked for a microphone. Only
  `live-speech-transcriber` records one: set `input.type: microphone` and `input.source` to
  a capture device from `arecord -L` on the DevKit, as the README's `Configure` section
  says. Ask the user to start speaking when the first line appears and to keep speaking;
  recording starts before the model loads, the first words appear once it has loaded, and
  the run ends only when stopped.
  `speech-transcriber` reads only WAV files, so tell the user that and run it on a WAV file.

If the README names no catalog video, choose one as
[Insight](insight.md#choose-a-catalog-video) says, and tell the user which video you chose and
why. If the README says that no catalog video fits, such as a drone tracker that needs drones
in the sky, ask the user for a video or an RTSP URL.

## The keys to set

`Configure` names each key the user edits, one bullet each. Set those keys and no others:

- An RTSP `input.source` gets the URL the user gave, unchanged, or else the URL of the
  Insight stream, as the DevKit reaches it. When
  Insight runs on the DevKit, that host is `127.0.0.1`. A README's advice against `localhost`
  is for an Insight on another machine.
- `input.codec` gets the codec of the stream: `h264`, `h265`, or `mjpeg`. Insight's
  `hevc` is `h265`.
- `input.width`, `input.height`, and `input.fps` stay at `0` when the README says that 0 reads
  the value from the stream. Otherwise they get the stream's values.
- `output.insight.host` gets the Insight host as the DevKit reaches it.
  `output.insight.video_port_base` and `output.insight.metadata_port_base` get the ports the
  DevKit must send to, plus the first free channel. Stream `i` then shows on channel
  `first + i`, not on channel `i` as the config comments say. Report the channels you used.
- `output.dir`, or `io.output_dir`, keeps its packaged value unless the folder is not writable.

## Check the run

`Expected Result` lists the lines the run prints and the files it writes. Check each one:

- Each line the README shows appears in the output, with the README's values or values of the
  same kind. A `processed=` or `Done:` count is above zero. For a run you stop, a line that
  the README shows at exit can be missing, as
  [environment](environment.md#run-on-the-devkit) says.
- For a folder of images, `output.dir` or `io.output_dir` holds the files `Expected Result`
  names. When it promises one file per input image, count both folders and check the file
  name pattern. When it names one file for the whole run, such as a CSV report, check that
  the file exists and holds the rows the README describes.
- For Insight output, the video and metadata counters of every channel the run sends to rise,
  as [Insight](insight.md#check-the-output) says.
- For a speech example, the first line names the model and the source, and the transcript
  streams onto one line below it. With the shipped WAV, the words `Expected Result` quotes
  appear, from `severe weather` at the start to `primitive tools` at the end, and the run
  ends with `transcribed in <seconds> s`. With a microphone, the run prints words as the
  user speaks and, once you stop it, `stopped after <seconds> s`.
- No line that `Troubleshooting` lists as an error appears.
- The run finds something, not only that it sends. Insight counts metadata messages, and an
  example sends one per frame even when it finds nothing, so its counters rise for an empty
  result. Read the result counts the example prints, such as `poses=` or `(<n> detections)`.
  Some examples print them only after a config key such as `runtime.profile` is `true`. When it
  prints them only at exit, stop it after the Insight check, read them, and start it again for
  the user. When it prints none, [count them](#count-the-results). A count near zero on most
  frames fails the check: name the input and the count, because the input shows nothing the
  model finds, such as people too small for a pose estimator, or the example is broken.

For a run that keeps running, check its log after 10 seconds, and again after the first
counters rise. A run that exits early fails the check, even with exit code 0. Check the lines
`Expected Result` shows at exit only after you stop the run.

## Count the results

For an example that sends metadata to Insight and prints no result counts, run it once more for
a short time with the metadata sent to `scripts/count_results.py` of this skill instead of
Insight. Copy the script to `/tmp` on the DevKit, and stop the first run before this one. Copy
the config the run used to `count.yaml` in the same folder, because a model path can be
relative to the config file. In the copy, set the Insight host to `127.0.0.1`, the video port
to `19000`, and the metadata port to `19100`. From the bundle root on the DevKit:

```bash
python3 /tmp/count_results.py --video-port 19000 --metadata-port 19100 --channels <streams> --seconds 40 & C=$!
sleep 1; timeout -s INT -k 10 35 <run command> --config <config folder>/count.yaml > /tmp/<example>-count.log 2>&1; wait $C
```

It prints, for each channel, the messages received, how many hold results, the average per
message, and the labels. With many streams it can miss messages, so read the rate from
Insight's counters and only the results from here. Then remove `count.yaml`, and start the
example again with its own config for the user.
