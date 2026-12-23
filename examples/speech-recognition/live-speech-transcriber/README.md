# Live Speech Transcriber

## Metadata

| Field | Value |
| --- | --- |
| Category | speech-recognition |
| Difficulty | Intermediate |
| Tags | speech, asr, streaming, microphone, parakeet, fluid-speech-pro, nemotron, onnxruntime |
| Languages | Python |
| Status | stable |
| Binary Name | live-speech-transcriber |
| Model | parakeet_tdt_0_6b_v3 (w8a16) |

## Concept

Transcribes a microphone or a 16 kHz mono WAV file with Parakeet TDT or Nemotron ASR Streaming, and streams the text onto one line as the speech arrives.

![live-speech-transcriber graph topology](../../../portal/assets/examples/speech-recognition/live-speech-transcriber/topology.svg)

The application reads the WAV file, or records from the microphone with `arecord` from before the model loads, so nothing said while the model loads is lost. It turns the audio into features, runs the encoder `Model` on the MLA, and decodes the text on the CPU with ONNX Runtime. Parakeet reads a 14 s window every 2 s and adds words after each window. Nemotron reads the audio in 320 ms or 80 ms chunks, as the downloaded model sets, and passes each call's state outputs back in as inputs on the next call. The application prints only the words each step adds, so the transcript grows on one line.

The encoder runs in a `Graph` of an `Input`, `model.inference()`, and an `Output`. The `Model` stops its route after the MLA, so it returns the encoder's output and the application decodes it on the CPU without a second model.

## Preview

![Live speech transcriber preview](../../../portal/assets/examples/speech-recognition/live-speech-transcriber/image.png)

The preview is Parakeet transcribing the shipped WAV file on a Modalix DevKit.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access from the DevKit, to download the model and to install ONNX Runtime and the tokenizer library with `pip`.
- For live transcription, a USB microphone or headset on the DevKit.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/speech-recognition/live-speech-transcriber
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The [model browser](https://developer.sima.ai/models/) has every model below in the `w8a16` variant. A variant names the number format the model was compiled with: `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. The default model is Parakeet TDT 0.6B v3, `parakeet_tdt_0_6b_v3`. Download it and unpack it with `sima-cli` 2.1.25 or newer, because older releases refuse the licenses of these packages:

```bash
sima-cli models download --id parakeet_tdt_0_6b_v3 --variant w8a16
unzip -o models/parakeet_tdt_0_6b_v3/w8a16/parakeet_tdt_0_6b_v3_w8a16_default.zip -d models/parakeet_tdt_0_6b_v3/w8a16
```

`unzip` puts the encoder package, `parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz`, next to the ZIP file. Beside it, the `model/` folder holds the runtime files the application reads: `runtime_config.json`, `processor_config.json`, `frontend.npz`, `tokenizer.json`, and the CPU decoder, `predictor_cpu_int8.onnx` and `joiner_cpu_int8.onnx`. The shipped `model.id` and `model.path` already name the default model.

If the run fails because it cannot find `runtime_config.json` or an ONNX file, the `model/` folder is not beside the encoder package. Keep both as `unzip` lays them out.

To use another model, download it in the `w8a16` variant. The loop downloads every model it lists, so delete from the list each ID that you do not use:

```bash
for id in fluid_speech_pro_verbatim fluid_speech_pro_clean nemotron_3_5_asr_streaming_0_6b_320ms nemotron_3_5_asr_streaming_0_6b_80ms; do
  sima-cli models download --id ${id} --variant w8a16
  unzip -o models/${id}/w8a16/${id}_w8a16_default.zip -d models/${id}/w8a16
done
```

Then set `model.id` and `model.path` in `${APP_DIR}/src/common/config.yaml` to the row of the model you use. A relative `model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| `model.id` | ID | `model.path` | Role |
| --- | --- | --- | --- |
| `parakeet` | `parakeet_tdt_0_6b_v3` | `../../../../../models/parakeet_tdt_0_6b_v3/w8a16/parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz` | Default |
| `parakeet` | `fluid_speech_pro_verbatim` | `../../../../../models/fluid_speech_pro_verbatim/w8a16/fluid_speech_pro_verbatim_w8a16_mpk.tar.gz` | Supported |
| `parakeet` | `fluid_speech_pro_clean` | `../../../../../models/fluid_speech_pro_clean/w8a16/fluid_speech_pro_clean_w8a16_mpk.tar.gz` | Supported |
| `nemotron` | `nemotron_3_5_asr_streaming_0_6b_320ms` | `../../../../../models/nemotron_3_5_asr_streaming_0_6b_320ms/w8a16/nemotron_3_5_asr_streaming_0_6b_320ms_w8a16_mpk.tar.gz` | Supported |
| `nemotron` | `nemotron_3_5_asr_streaming_0_6b_80ms` | `../../../../../models/nemotron_3_5_asr_streaming_0_6b_80ms/w8a16/nemotron_3_5_asr_streaming_0_6b_80ms_w8a16_mpk.tar.gz` | Supported |

Fluid Speech Pro is a fine-tune of Parakeet TDT 0.6B v3, so it runs with `model.id` set to `parakeet`. The verbatim model writes every word, fillers and repeats included, and the clean model leaves them out. Of the Nemotron models, the 80 ms model returns text sooner, and the 320 ms model is more accurate.

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

The application prints each error with the prefix `[ERR] `, which the messages below leave out.

- `input.type` holds `file`, which reads the WAV file that `input.source` names.
- `input.source` holds `assets/datasets/speech/sample.wav`, 42 s of English speech. It joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split with 0.5 s of silence between them. Each is scaled to a peak of half full scale and converted to 16-bit PCM. FLEURS is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Set `input.source` to your own 16 kHz mono 16-bit PCM WAV file to use your own. The application reads only WAV files. A relative path starts at the working directory, `prebuilt-apps/`.
- If the run prints `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`, convert the file with `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.
- For live transcription, set `input.type` to `microphone` and `input.source` to a capture device name, such as `plughw:CARD=I3000,DEV=0`. List the names on the DevKit with `arecord -L | grep -A1 '^plughw'`.
- If `arecord` prints `audio open error: Device or resource busy`, another program records from the microphone, such as Insight's Test microphone. Stop that program and run again.
- If `arecord` prints `audio open error: No such device`, the microphone is unplugged, or `input.source` names another device. Plug in the microphone, or set `input.source` to a name that `arecord -L` lists.
- `inference.language` holds `"auto"`, which lets Nemotron detect the spoken language. Parakeet and Fluid Speech Pro detect the language themselves. If Nemotron writes the text in the wrong language, set it to a code from `support/labels/nemotron_languages.txt`, such as `"en"`, `"de"`, or `"fr-CA"`. Keep the code in quotes. YAML reads the bare Norwegian code `no` as false, and the run then prints `inference.language must be a string, got 'False'`.

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

If the run prints `'tokenizers.Tokenizer' object has no attribute 'decode'`, the environment has tokenizers 1.0 or newer, so run the `pip install` command again, which installs a tokenizers release below 1.0.

With `input.type` set to `microphone`, the application transcribes until you stop it. To stop a run, press Ctrl-C or send `SIGTERM`. The application then stops after the current step and prints `stopped after <seconds> s`.

## Expected Result

Below the line `model=<model.id> source=<input.source>`, the application streams the transcript onto one line as each step adds words. With the shipped WAV file, the transcript starts with "Severe weather is" and holds the words "thunderstorms", "philosopher", and "copper". The run ends with `transcribed in <seconds> s`, a time that includes loading the model.
