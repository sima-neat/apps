# Speech Transcriber

## Metadata

| Field | Value |
| --- | --- |
| Category | speech-recognition |
| Difficulty | Intermediate |
| Tags | speech, asr, whisper, cohere-transcribe, translation, onnxruntime |
| Languages | Python |
| Status | stable |
| Binary Name | speech-transcriber |
| Model | whisper_small (w8a16) |

## Concept

Transcribes a 16 kHz mono WAV file with Whisper or Cohere Transcribe 2.0 Nano, or translates its speech into English with Whisper, and prints the transcript.

![speech-transcriber graph topology](../../../portal/assets/examples/speech-recognition/speech-transcriber/topology.svg)

With Whisper, the application reads the WAV file, sends it to `ASRModel` in clips, and prints the new words of each text piece on the terminal, so the transcript grows on one line. The application cuts the recording into clips of at most 30 s at quiet moments, and sends no request for a clip without speech.

Each clip goes to `ASRModel.stream()` as the `audio` of a `GenerationRequest`, a `Tensor` held in memory, so the application writes no clip files. The request also carries `language` and `asr_task`, which selects `Transcribe` or `Translate`. `stream()` returns the text piece by piece, so the terminal shows each word as Whisper writes it instead of after the whole clip.

Cohere splits the recording into clips of up to 35 s at the quietest 100 ms in the last 5 s. If the speaker never pauses there, a cut can split a word and the transcript can lose it. The encoder runs once per clip on the MLA. The INT8 decoder runs on the CPU with ONNX Runtime and returns one token at a time. The application prints the text once the clip is complete.

## Preview

![Speech transcriber preview](../../../portal/assets/examples/speech-recognition/speech-transcriber/image.png)

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access to download the model and install Python packages.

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

The [model browser](https://developer.sima.ai/models/) has the models below in the `w8a16` variant. A variant names the number format the model was compiled with: `w8a16` stores the weights as 8-bit integers and the activations in BF16, a 16-bit floating-point format. The default model is Whisper small, `whisper_small`. Download it with `sima-cli` 2.1.19 or newer:

```bash
sima-cli models download --id whisper_small --variant w8a16
```

To use Whisper large-v3-turbo, download it as well:

```bash
sima-cli models download --id whisper_large_v3_turbo --variant w8a16
```

Whisper comes as a model folder, so there is no ZIP file to unpack. `sima-cli` names the folder after the model's display name, with spaces, such as `models/Whisper Small`.

Cohere Transcribe 2.0 Nano comes as a ZIP file. Download it and unpack it:

```bash
sima-cli models download --id cohere_transcribe_2_0_nano --variant w8a16
```

```bash
unzip -o models/cohere_transcribe_2_0_nano/w8a16/cohere_transcribe_2_0_nano_w8a16_default.zip -d models/cohere_transcribe_2_0_nano/w8a16
```

The ZIP file holds the encoder package, `cohere_transcribe_2_0_nano_w8a16_mpk.tar.gz`, and beside it a `model/` folder with the runtime files the application reads: `runtime_config.json`, `processor_config.json`, `frontend.npz`, `tokenizer.json`, and the CPU decoder step, `decoder_cpu_int8.onnx`. Keep them as the ZIP file unpacks them. The `licenses/` folder holds the model's license.

The shipped `model.path` already names the default model. A relative `model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| `model.id` | Model | `model.path` | Role |
| --- | --- | --- | --- |
| `whisper` | `whisper_small` (`w8a16`) | `../../../../../models/Whisper Small` | Default |
| `whisper` | `whisper_large_v3_turbo` (`w8a16`) | `../../../../../models/Whisper Large v3 Turbo` | Supported |
| `cohere` | `cohere_transcribe_2_0_nano` (`w8a16`) | `../../../../../models/cohere_transcribe_2_0_nano/w8a16/cohere_transcribe_2_0_nano_w8a16_mpk.tar.gz` | Supported |

## Configure

Open `${APP_DIR}/src/common/config.yaml`. The application prints each error with the prefix `[ERR] `, which the messages below leave out.

- Set `model.id` and `model.path` together using the table above. Older configurations without `model.id` use Whisper. If the run cannot find `runtime_config.json` or the decoder, keep the unpacked `model/` folder beside the Cohere encoder.
- `input.source` holds `assets/datasets/speech/sample.wav`, 42 s of English speech. It joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split with 0.5 s of silence between them. Each is scaled to a peak of half full scale and converted to 16-bit PCM. FLEURS is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Set `input.source` to your own 16 kHz mono 16-bit PCM WAV file to use your own. The application reads only WAV files. A relative path starts at the working directory, `prebuilt-apps/`.
- If the run prints `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`, convert the file with `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.
- `inference.language`: the spoken language, a code from the model's file in `support/labels/`. For Whisper, a code from `whisper_languages.txt` such as `en`, `de`, or `cy`, or `auto` to let Whisper detect it. For Cohere, one of the 14 codes of `cohere_languages.txt`: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, or `zh`. The example does not detect the language for Cohere, so `auto` is an error. Keep the value quoted, as the packaged config does: YAML reads a bare Norwegian `no` as `false`, so write `language: "no"`.
- `inference.task`: `transcribe`, or `translate` to write English text for speech in another language. Only Whisper small translates: Whisper large-v3-turbo ignores `translate` and writes the spoken language, and Cohere takes only `transcribe`.

For Cohere on the shipped English sample, set these keys and leave the others:

```yaml
model:
  id: cohere
  path: ../../../../../models/cohere_transcribe_2_0_nano/w8a16/cohere_transcribe_2_0_nano_w8a16_mpk.tar.gz
inference:
  language: "en"
```

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

If a module is missing, install the requirements in the active `pyneat` environment. If the run prints `'tokenizers.Tokenizer' object has no attribute 'token_to_id'`, the environment has tokenizers 1.0 or newer, so run the `pip install` command again, which installs a tokenizers release below 1.0. To stop early, press Ctrl-C or send `SIGTERM`. The application finishes the current piece of text (the current clip for Cohere) and prints `stopped after <seconds> s`.

## Expected Result

The first line names the model and the input file. Whisper prints each piece as it arrives. Cohere prints the sample in two parts. Check for “Severe weather is” at the start, then “thunderstorms”, “philosopher”, “copper” and “primitive tools” in that order. The final line reports `transcribed in <seconds> s`, including model loading.

On a Modalix DevKit, Whisper small took 5.1 s for the 42 s sample. Cohere took 25 s, including 19 s to load the package and prepare the encoder. Its first text appeared after about 24 s.
