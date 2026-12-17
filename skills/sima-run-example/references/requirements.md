# Requirements

How to read what an example needs from its README and `config.yaml`, and how to check its
run. Every Apps README has the sections `Prerequisites`, `Install Apps`, `Prepare the Model`,
`Configure`, and `Run`, in that order. A section such as `Prepare Insight` or
`Prepare the Input` may follow `Prepare the Model`, and `Expected Result` and
`Troubleshooting` may follow `Run`.

- [The input kind](#the-input-kind)
- [The input the README names](#the-input-the-readme-names)
- [The keys to set](#the-keys-to-set)
- [Check the run](#check-the-run)

## The input kind

Read `input`, or `io` when there is no `input`, in the config the run reads.
Its comments list the other input types and the keys each reads.

A released bundle can spell the same keys in an older way, such as `source.type`,
`source.rtsp.url`, and `source.rtsp.codec` for `input.type`, `input.source`, and `input.codec`, or
`output.insight.video_port` and `metadata_port` for `video_port_base` and `metadata_port_base`. Set
the keys its config has, and read `source` as `input` here.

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
| no `input`, `io`, or `source` | nothing to supply, such as a GenAI example | the README's `Configure` section |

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

`Configure` names each key the user edits. Set those keys, and others only when the user asked or
[the check](#check-the-run) needs them, such as a frame limit or a folder for saved frames:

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
- The results fit the input. An example sends one metadata message per frame even when it finds
  nothing, so rising counters prove delivery, not results. Read the results the example prints,
  such as `poses=` or `(<n> detections)`, after you stop it if it prints them only then, or the
  frames it saves when the README names a key for that. When it gives neither,
  [read its metadata](insight.md#read-the-metadata). Then compare:
  - An input that shows what the example detects gives results on most frames. Almost none means
    that the example or its config is broken.
  - An input without it gives none, or a few wrong ones, and that run passes. An anomaly detector on
    good parts reports no defect, as its README says. A broken example finds nothing either, so also
    run it once on an input that shows what it detects, and report both runs.

  If you could not read the results, report that only the delivery is confirmed.

For a run that keeps running, check its log after 10 seconds, and again after the first counters
rise. A run that exits early fails the check, even with exit code 0.
