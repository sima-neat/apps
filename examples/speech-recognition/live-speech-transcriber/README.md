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

```text
How does audio move through live-speech-transcriber?

   ┌────────────────────────────────┐
   │ file_blocks or                 │
   │ microphone_blocks (utils/)     │
   └────────────────────────────────┘
                    │ 100 ms blocks of 16 kHz samples
                    ▼
   ┌────────────────────────────────┐
   │ Parakeet windows or            │
   │ Nemotron chunks                │
   └────────────────────────────────┘
                    │ inputs as BF16 tensors
╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮
┆ RUN               ▼                        ┆
┆  ┌────────────────────────────────┐        ┆
┆  │ Input "features"               │◄───┐   ┆
┆  └────────────────────────────────┘    │   ┆
┆                   │ BF16 tensors       │   ┆
┆                   ▼                    │   ┆
┆  ┌────────────────────────────────┐    │   ┆
┆  │ Encoder Model, MLA only        │    │   ┆
┆  └────────────────────────────────┘    │   ┆
┆                   │ encoded rows       │   ┆
┆                   ▼                    │   ┆
┆  ┌────────────────────────────────┐    │   ┆
┆  │ Output "encoded"               │────┘   ┆
┆  └────────────────────────────────┘ states ┆
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯
                    ▼ new encoded rows
   ┌────────────────────────────────┐
   │ TdtGreedyDecoder or            │
   │ RnntGreedyDecoder,             │
   │ ONNX Runtime on the CPU        │
   └────────────────────────────────┘
                    │ text so far
                    ▼
   ┌────────────────────────────────┐
   │ terminal: the words each step  │
   │ adds, streamed onto one line   │
   └────────────────────────────────┘
```

- `model.id` picks the model's class, and each class holds that model's whole Neat flow: `ParakeetTdt_0_6b_v3` in `utils/parakeet.py` and `Nemotron_3_5_AsrStreaming_0_6b` in `utils/nemotron.py`. Each model splits the audio, carries state, and decodes in its own way, so `main.py` only reads the config, picks the audio source, and prints the words each step adds.
- `input.type` picks the audio source in `utils/audio_source.py`: `file_blocks` reads the WAV file, and `microphone_blocks` records from the microphone with `arecord`. Both hand the model 100 ms blocks, and each model's class collects them until a chunk or a window is complete. A thread reads `arecord`, so the microphone loses no audio while a model loads or decodes.
- Both models run their encoder MPK on the MLA through a `Graph` built from `model.inference()` with `mla_only`. The application converts the inputs to BF16 itself, so the encoder takes them without a cast stage, sends them as one tensor list in the MPK's input order, and reads the encoded rows back as float32 for the decoder.
- Parakeet reads a 14 s window every 2 s, 10 s before the new audio and 2 s after it, and keeps no state. Nemotron reads the audio in 320 ms or 80 ms chunks, depending on the model you download, and each call's state outputs go back in as inputs on the next call.
- The predictor and the joiner of each package decode the encoded rows on the CPU with ONNX Runtime: greedy RNN-T for Nemotron, greedy token-and-duration (TDT) for Parakeet.

## Preview

![Live speech transcriber preview](../../../portal/assets/examples/speech-recognition/live-speech-transcriber/image.png)

The preview is Parakeet transcribing the shipped WAV file on a Modalix DevKit.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access from the DevKit, to install ONNX Runtime and the tokenizer library with `pip`.
- For live transcription, a USB microphone or headset on the DevKit.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Run the example itself on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/speech-recognition/live-speech-transcriber
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

The default model is Parakeet TDT 0.6B v3. Download it from the [model browser](https://developer.sima.ai/models/) and unpack it with `sima-cli` 2.1.20 or newer:

```bash
sima-cli models download --id parakeet_tdt_0_6b_v3 --variant w8a16
```

```bash
unzip -o models/parakeet_tdt_0_6b_v3/w8a16/parakeet_tdt_0_6b_v3_w8a16_default.zip -d models/parakeet_tdt_0_6b_v3/w8a16
```

The ZIP file holds a `model/` folder with the encoder package, `parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz`, and the runtime files the application reads beside it: `runtime_config.json`, `processor_config.json`, `frontend.npz`, `tokenizer.json`, and the CPU decoder, `predictor_cpu_int8.onnx` and `joiner_cpu_int8.onnx`. Keep them in one folder.

For Nemotron, replace `parakeet_tdt_0_6b_v3` with `nemotron_3_5_asr_streaming_0_6b_320ms` or `nemotron_3_5_asr_streaming_0_6b_80ms` in both commands. The 80 ms model returns text sooner, and the 320 ms model is more accurate.

For Fluid Speech Pro, a Parakeet TDT 0.6B v3 fine-tune, replace `parakeet_tdt_0_6b_v3` with `fluid_speech_pro_verbatim` or `fluid_speech_pro_clean` in both commands, and keep `model.id: parakeet`. Verbatim writes every word, fillers and repeats included, and clean leaves them out.

`model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| `model.id` | Model | `model.path` | Role |
| --- | --- | --- | --- |
| `parakeet` | `parakeet_tdt_0_6b_v3` (`w8a16`) | `../../../../../models/parakeet_tdt_0_6b_v3/w8a16/model/parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz` | Default |
| `parakeet` | `fluid_speech_pro_verbatim` (`w8a16`) | `../../../../../models/fluid_speech_pro_verbatim/w8a16/model/fluid_speech_pro_verbatim_w8a16_mpk.tar.gz` | Supported |
| `parakeet` | `fluid_speech_pro_clean` (`w8a16`) | `../../../../../models/fluid_speech_pro_clean/w8a16/model/fluid_speech_pro_clean_w8a16_mpk.tar.gz` | Supported |
| `nemotron` | `nemotron_3_5_asr_streaming_0_6b_320ms` (`w8a16`) | `../../../../../models/nemotron_3_5_asr_streaming_0_6b_320ms/w8a16/model/nemotron_3_5_asr_streaming_0_6b_320ms_w8a16_mpk.tar.gz` | Supported |
| `nemotron` | `nemotron_3_5_asr_streaming_0_6b_80ms` (`w8a16`) | `../../../../../models/nemotron_3_5_asr_streaming_0_6b_80ms/w8a16/model/nemotron_3_5_asr_streaming_0_6b_80ms_w8a16_mpk.tar.gz` | Supported |

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

- `model.id`: `parakeet` for Parakeet and Fluid Speech Pro, or `nemotron`.
- `model.path`: the model's encoder package, with its runtime files beside it. The table above lists each.
- `input.type`: `file` or `microphone`.
- `input.source`: for `file`, a 16 kHz mono 16-bit PCM WAV file. The shipped `assets/datasets/speech/sample.wav` is 42 s of English speech. For `microphone`, a capture device name such as `plughw:CARD=I3000,DEV=0`. List the names on the DevKit:

  ```bash
  arecord -L | grep -A1 '^plughw'
  ```
- `inference.language`: for Nemotron, the spoken language, a code from `support/labels/nemotron_languages.txt` such as `en`, `de`, or `fr-CA`, or `auto` to let Nemotron detect it; Nemotron reads its language input from the code's line. Parakeet detects the language itself and ignores the key.

To convert another recording, run `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

With a microphone, the application transcribes until you stop it. Stop it with Ctrl-C, or with `SIGTERM`; it stops after the current step and prints `stopped after <seconds> s`.

## Expected Result

The application prints the model and the source, then streams the transcript onto one line as each step adds words, and ends with the time the run took, model loading included:

```text
model=parakeet source=assets/datasets/speech/sample.wav
Severe weather is the generic term for any dangerous weather phenomenon ... relatively simple to mine with primitive tools.
transcribed in <seconds> s
```

The recording says: "Severe weather is the generic term for any dangerous weather phenomenon with the potential to cause damage, serious social disruption, or loss of human life. High winds, hail, excessive precipitation, and wildfires are forms and effects of severe weather, as are thunderstorms, tornadoes, waterspouts, and cyclones. Aristotle, a philosopher, theorised that everything is made up of a mixture of one or more of four elements. They were earth, water, air, and fire. People have known about basic chemical elements such as gold, silver, and copper from antiquity, as these can all be discovered in nature in native form and are relatively simple to mine with primitive tools." Each model writes spelling and punctuation its own way.

Parakeet adds words after each encoder call, every 2 s of audio, and Nemotron every 320 ms or 80 ms. The first call waits for the encoder to load, which took 17 s for Parakeet on a DevKit. From a microphone, Parakeet's text follows the speech by about 4 s.

## Troubleshooting

- `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`: convert the file with the ffmpeg command above.
- `model.id: unknown value`: set `parakeet` or `nemotron`.
- `inference.language: unknown value '<code>' for nemotron`: Nemotron does not support that language. Use a code from the file the error names, such as `en`, or `auto`.
- `No such file or directory` for `runtime_config.json` or an ONNX file: keep the encoder package and its runtime files in one folder, as the ZIP file unpacks them.
- `No module named 'onnxruntime'` or `'tokenizers'`: install `requirements.txt` into the `pyneat` environment.
- `audio open error: Device or resource busy`: another program records from the microphone, such as Insight's Test microphone. Stop it and run again.
- `audio open error: No such device`: the microphone is unplugged, or `input.source` names another device. List the names with the `arecord -L` command above.

## Source Files

- Application: `src/python/main.py`
- The WAV file and microphone blocks: `src/python/utils/audio_source.py`
- Parakeet's windows, log-mel frontend, encoder run, and TDT decoder: `src/python/utils/parakeet.py`
- Nemotron's chunks, log-mel frontend, encoder run with state feedback, and RNN-T decoder: `src/python/utils/nemotron.py`
- Shared runtime files: `src/common/`

The shipped `assets/datasets/speech/sample.wav` joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split with 0.5 s of silence between them, each scaled to a peak of half full scale and converted to 16-bit PCM. FLEURS is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
