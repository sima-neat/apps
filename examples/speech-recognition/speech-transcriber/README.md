# Speech Transcriber

## Metadata

| Field | Value |
| --- | --- |
| Category | speech-recognition |
| Difficulty | Intermediate |
| Tags | speech, asr, whisper, translation |
| Languages | Python |
| Status | stable |
| Binary Name | speech-transcriber |
| Model | simaai/whisper-small-a16w8 |

## Concept

Transcribes a 16 kHz mono WAV file with Whisper, or translates its speech into English, and prints the text as Whisper writes it.

![speech-transcriber graph topology](../../../portal/assets/examples/speech-recognition/speech-transcriber/topology.svg)

The application reads the WAV file, sends it to `ASRModel` in clips, and prints the new words of each text piece on the terminal, so the transcript grows on one line. The application cuts the recording into clips of at most 30 s at quiet moments, and sends no request for a clip without speech.

Each clip goes to `ASRModel.stream()` as the `audio` of a `GenerationRequest`, a `Tensor` held in memory, so the application writes no clip files. The request also carries `language` and `asr_task`, which selects `Transcribe` or `Translate`. `stream()` returns the text piece by piece, so the terminal shows each word as Whisper writes it instead of after the whole clip.

## Preview

![Speech transcriber preview](../../../portal/assets/examples/speech-recognition/speech-transcriber/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access, to download the model with `pip` and `hf`.

## Install Apps

Install on the Modalix DevKit, or under `/workspace` in a Neat SDK container paired with it. Only the example itself must run on the DevKit. `sima-cli neat install apps` also offers to install the compatible Neat Library and Insight, and skips them when they are up to date. To keep the Neat Library and Insight you have without being asked, run the install as `NEAT_APPS_SKIP_DEPENDENCIES=1 sima-cli neat install apps`. Use it only when the installed Neat Library already matches the bundle. See [Install Apps](https://github.com/sima-neat/apps/blob/main/README.md#install-apps).

Install the latest Neat Apps runtime and enter the installed bundle:

```bash
sima-cli neat install apps
cd prebuilt-apps
APP_DIR=examples/speech-recognition/speech-transcriber
```

Run the remaining commands from `prebuilt-apps/`.

## Prepare the Model

Whisper comes as a model folder from SiMa.ai's [Speech & Audio collection](https://huggingface.co/collections/simaai/speech-and-audio-models) on Hugging Face. The default model is Whisper small. Download it:

```bash
source ~/pyneat/bin/activate
pip install huggingface_hub
hf download simaai/whisper-small-a16w8 --local-dir models/whisper-small-a16w8
```

To use Whisper large-v3-turbo, download it as well:

```bash
hf download simaai/whisper-large-v3-turbo-a16w8 --local-dir models/whisper-large-v3-turbo-a16w8
```

`model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| Model | `model.path` | Role |
| --- | --- | --- |
| `simaai/whisper-small-a16w8` | `../../../../../models/whisper-small-a16w8` | Default |
| `simaai/whisper-large-v3-turbo-a16w8` | `../../../../../models/whisper-large-v3-turbo-a16w8` | Supported |

If the run fails while it loads the model, because the model folder is incomplete or older than the installed Neat Library, download the model again.

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

- If you use Whisper large-v3-turbo, set `model.path` to its value in the table above.
- `input.source` holds `assets/datasets/speech/sample.wav`, 42 s of English speech. It joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split, which is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Set it to your own 16 kHz mono 16-bit PCM WAV file to use your own. The application reads only WAV files. A relative path starts at the working directory, `prebuilt-apps/`.
- The application starts each error message with `[ERR] `. If the run prints `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`, convert the file with `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.
- `inference.language` holds `"auto"`, which lets Whisper detect the spoken language. If the text comes out in the wrong language, set it to a code from `support/labels/whisper_languages.txt`, such as `"en"` or `"de"`. Keep the value in quotes, because YAML reads the bare Norwegian code `no` as false.
- If the run prints `inference.language must be a string, got 'False'`, write the code in quotes, as `"no"`.
- `inference.task` holds `transcribe`, which writes the speech in its spoken language. Set it to `translate` to write English text for speech in another language.
- If you set `inference.task` to `translate`, use Whisper small, because Whisper large-v3-turbo does not translate.

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

To stop a run early, press Ctrl-C or send `SIGTERM`. The application then stops after the current piece of text and prints `stopped after <seconds> s`.

## Expected Result

Below the line `model=<model folder> source=<input.source>`, the application streams the transcript onto one line as Whisper writes each piece. With the shipped WAV file, the transcript starts with "Severe weather is" and holds the words "thunderstorms", "philosopher", and "copper". The run ends with `transcribed in <seconds> s`, a time that includes loading the model.
