# Speech Transcriber

## Metadata

| Field | Value |
| --- | --- |
| Category | speech-recognition |
| Difficulty | Intermediate |
| Tags | speech, asr, parakeet, nemotron, whisper, onnxruntime |
| Languages | Python |
| Status | stable |
| Binary Name | speech-transcriber |
| Model | parakeet_tdt_0_6b_v3 (w8a16) |

## Concept

Transcribes a 16 kHz mono WAV file with Parakeet TDT, Nemotron ASR Streaming, or Whisper and streams the text onto one line as each step decodes it.

```text
How does audio move through speech-transcriber?

   ┌────────────────────────────────┐
   │ read_wav                       │
   └────────────────────────────────┘
                    │ 16 kHz samples
                    ├─────────────────────────────────────────────┐
                    ▼ parakeet, nemotron                          ▼ whisper
   ┌────────────────────────────────┐            ┌────────────────────────────────┐
   │ Parakeet windows or            │            │ split_into_clips (utils/)      │
   │ Nemotron chunks                │            └────────────────────────────────┘
   └────────────────────────────────┘                             │ clips of up to 30 s
                    │ inputs as BF16 tensors                      ▼
╭┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╮    ┌────────────────────────────────┐
┆ RUN               ▼                        ┆    │ pyneat.genai.ASRModel          │
┆  ┌────────────────────────────────┐        ┆    │ stream() per clip              │
┆  │ Input "features"               │◄───┐   ┆    └────────────────────────────────┘
┆  └────────────────────────────────┘    │   ┆                    │ text pieces
┆                   │ BF16 tensors       │   ┆                    ▼
┆                   ▼                    │   ┆    ┌────────────────────────────────┐
┆  ┌────────────────────────────────┐    │   ┆    │ joined into the text so far    │
┆  │ Encoder Model, MLA only        │    │   ┆    └────────────────────────────────┘
┆  └────────────────────────────────┘    │   ┆                    │
┆                   │ encoded rows       │   ┆                    │
┆                   ▼                    │   ┆                    │
┆  ┌────────────────────────────────┐    │   ┆                    │
┆  │ Output "encoded"               │────┘   ┆                    │
┆  └────────────────────────────────┘ states ┆                    │
╰┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄│┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╯                    │
                    ▼ new encoded rows                            │
   ┌────────────────────────────────┐                             │
   │ TdtGreedyDecoder or            │                             │
   │ RnntGreedyDecoder,             │                             │
   │ ONNX Runtime on the CPU        │                             │
   └────────────────────────────────┘                             │
                    │ text so far                                 │ text so far
                    ▼                                             ▼
   ┌───────────────────────────────────────────────────────────────────────────────┐
   │ terminal: the words each step adds, streamed onto one line                    │
   └───────────────────────────────────────────────────────────────────────────────┘
```

- `model.id` picks the model's class, and each class holds that model's whole Neat flow: `ParakeetTdt_0_6b_v3` in `utils/parakeet.py`, `Nemotron_3_5_AsrStreaming_0_6b` in `utils/nemotron.py`, and `Whisper` in `utils/whisper.py`. Each model splits the audio, carries state, and decodes in its own way, so `main.py` only reads the config and the WAV file and prints the words each step adds.
- Parakeet and Nemotron run their encoder MPK on the MLA through a `Graph` built from `model.inference()` with `mla_only`. The application converts the inputs to BF16 itself, so the encoder takes them without a cast stage, sends them as one tensor list in the MPK's input order, and reads the encoded rows back as float32 for the decoder.
- Parakeet reads a 14 s window every 2 s, 10 s before the new audio and 2 s after it, and keeps no state. Nemotron reads the audio in 560 ms chunks, and each call's state outputs go back in as inputs on the next call.
- The predictor and the joiner of each package decode the encoded rows on the CPU with ONNX Runtime: greedy RNN-T for Nemotron, greedy token-and-duration (TDT) for Parakeet.
- Whisper runs through `pyneat.genai.ASRModel`, which hears at most 30 s per request. The application cuts longer audio into 30 s clips, so a word across a clip edge can be lost.

## Preview

![Speech transcriber preview](../../../portal/assets/examples/speech-recognition/speech-transcriber/image.png)

The preview is Parakeet transcribing the shipped WAV file on a Modalix DevKit.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access from the DevKit, to install ONNX Runtime and the tokenizer library with `pip`.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Run the example itself on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/speech-recognition/speech-transcriber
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

For Nemotron, replace `parakeet_tdt_0_6b_v3` with `nemotron_3_5_asr_streaming_0_6b` in both commands.

Whisper comes from SiMa.ai's [Speech & Audio collection](https://huggingface.co/collections/simaai/speech-and-audio-models) on Hugging Face as a model folder. For large-v3-turbo, replace `whisper-small-a16w8` with `whisper-large-v3-turbo-a16w8` in the last command:

```bash
source ~/pyneat/bin/activate
pip install huggingface_hub
hf download simaai/whisper-small-a16w8 --local-dir models/whisper-small-a16w8
```

`model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| `model.id` | Model | `model.path` | Role |
| --- | --- | --- | --- |
| `parakeet` | `parakeet_tdt_0_6b_v3` (`w8a16`) | `../../../../../models/parakeet_tdt_0_6b_v3/w8a16/model/parakeet_tdt_0_6b_v3_w8a16_mpk.tar.gz` | Default |
| `nemotron` | `nemotron_3_5_asr_streaming_0_6b` (`w8a16`) | `../../../../../models/nemotron_3_5_asr_streaming_0_6b/w8a16/model/nemotron_3_5_asr_streaming_0_6b_w8a16_mpk.tar.gz` | Supported |
| `whisper` | `simaai/whisper-small-a16w8` | `../../../../../models/whisper-small-a16w8` | Supported |
| `whisper` | `simaai/whisper-large-v3-turbo-a16w8` | `../../../../../models/whisper-large-v3-turbo-a16w8` | Supported |

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

- `model.id`: `parakeet`, `nemotron`, or `whisper`.
- `model.path`: the encoder package for Nemotron or Parakeet, with its runtime files beside it, or the model folder for Whisper. The table above lists each.
- `input.source`: a 16 kHz mono 16-bit PCM WAV file. The shipped `assets/datasets/speech/sample.wav` is 42 s of English speech.
- `inference.language`: `auto`, or a locale such as `en-US` or `de-DE`. Nemotron takes the locale as its language prompt, and `processor_config.json` in its package lists the locales. Whisper takes the language part, `en` for `en-US`. Parakeet detects the language itself and ignores the key.

To convert another recording, run `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

Stop it with Ctrl-C, or with `SIGTERM`; it stops after the current step and prints `stopped after <seconds> s`.

## Expected Result

The application prints the model, the WAV file, and its length, then streams the transcript onto one line as each step adds words, and ends with the time the run took, model loading included:

```text
model=parakeet source=assets/datasets/speech/sample.wav audio=41.6 s
Severe weather is the generic term for any dangerous weather phenomenon ... relatively simple to mine with primitive tools.
transcribed in <seconds> s
```

The recording says: "Severe weather is the generic term for any dangerous weather phenomenon with the potential to cause damage, serious social disruption, or loss of human life. High winds, hail, excessive precipitation, and wildfires are forms and effects of severe weather, as are thunderstorms, tornadoes, waterspouts, and cyclones. Aristotle, a philosopher, theorised that everything is made up of a mixture of one or more of four elements. They were earth, water, air, and fire. People have known about basic chemical elements such as gold, silver, and copper from antiquity, as these can all be discovered in nature in native form and are relatively simple to mine with primitive tools." Each model writes spelling and punctuation its own way.

Parakeet and Nemotron add words after each encoder call, every 2 s and every 560 ms of audio. Whisper adds each piece of text as it streams it. The first call waits for the encoder to load, which took 17 s for Parakeet on a DevKit.

## Troubleshooting

- `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`: convert the file with the ffmpeg command above.
- `model.id: unknown value`: set `parakeet`, `nemotron`, or `whisper`.
- `inference.language: unknown value '<locale>' for nemotron`: use a locale from `processor_config.json` in the Nemotron package, or `auto`.
- `No such file or directory` for `runtime_config.json` or an ONNX file: keep the encoder package and its runtime files in one folder, as the ZIP file unpacks them.
- `No module named 'onnxruntime'` or `'tokenizers'`: install `requirements.txt` into the `pyneat` environment.
- A word missing at 30 s with Whisper: the word fell on a clip edge.

## Source Files

- Application: `src/python/main.py`
- Parakeet's windows, log-mel frontend, encoder run, and TDT decoder: `src/python/utils/parakeet.py`
- Nemotron's chunks, log-mel frontend, encoder run with state feedback, and RNN-T decoder: `src/python/utils/nemotron.py`
- Whisper's clips, language, and `ASRModel` requests: `src/python/utils/whisper.py`
- Shared runtime files: `src/common/`

The shipped `assets/datasets/speech/sample.wav` joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split with 0.5 s of silence between them, each scaled to a peak of half full scale and converted to 16-bit PCM. FLEURS is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
