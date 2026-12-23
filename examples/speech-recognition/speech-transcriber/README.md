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
| Model | whisper_small (w8a16) |

## Concept

Transcribes a 16 kHz mono WAV file with Whisper, or translates its speech into English, and prints the text as Whisper writes it.

![speech-transcriber graph topology](../../../portal/assets/examples/speech-recognition/speech-transcriber/topology.svg)

The application reads the WAV file, sends it to `ASRModel` in clips, and prints the new words of each text piece on the terminal, so the transcript grows on one line. The application cuts the recording into clips of at most 30 s at quiet moments, and sends no request for a clip without speech.

Each clip goes to `ASRModel.stream()` as the `audio` of a `GenerationRequest`, a `Tensor` held in memory, so the application writes no clip files. The request also carries `language` and `asr_task`, which selects `Transcribe` or `Translate`. `stream()` returns the text piece by piece, so the terminal shows each word as Whisper writes it instead of after the whole clip.

## Preview

![Speech transcriber preview](../../../portal/assets/examples/speech-recognition/speech-transcriber/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access, to download the model.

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

The [model browser](https://developer.sima.ai/models/) has both models below in the `w8a16` variant. A variant names the number format the model was compiled with: `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. The default model is Whisper small, `whisper_small`. Download it with `sima-cli` 2.1.19 or newer:

```bash
sima-cli models download --id whisper_small --variant w8a16
```

To use Whisper large-v3-turbo, download it as well:

```bash
sima-cli models download --id whisper_large_v3_turbo --variant w8a16
```

Whisper comes as a model folder, so there is no ZIP file to unpack. `sima-cli` names the folder after the model's display name, with spaces, such as `models/Whisper Small`. The shipped `model.path` already names the default model. A relative `model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| ID | `model.path` | Role |
| --- | --- | --- |
| `whisper_small` | `../../../../../models/Whisper Small` | Default |
| `whisper_large_v3_turbo` | `../../../../../models/Whisper Large v3 Turbo` | Supported |

## Configure

Open `${APP_DIR}/src/common/config.yaml`. The application prints each error with the prefix `[ERR] `, which the messages below leave out.

- If you use Whisper large-v3-turbo, set `model.path` to its value in the table above.
- `input.source` holds `assets/datasets/speech/sample.wav`, 42 s of English speech. It joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split with 0.5 s of silence between them. Each is scaled to a peak of half full scale and converted to 16-bit PCM. FLEURS is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Set `input.source` to your own 16 kHz mono 16-bit PCM WAV file to use your own. The application reads only WAV files. A relative path starts at the working directory, `prebuilt-apps/`.
- If the run prints `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`, convert the file with `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.
- `inference.language` holds `"auto"`, which lets Whisper detect the spoken language. If the text comes out in the wrong language, set it to a code from `support/labels/whisper_languages.txt`, such as `"en"` or `"de"`. Keep the code in quotes. YAML reads the bare Norwegian code `no` as false, and the run then prints `inference.language must be a string, got 'False'`.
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
