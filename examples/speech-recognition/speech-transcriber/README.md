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
| Model | simaai/whisper-small-a16w8 |

## Concept

Transcribes a 16 kHz mono WAV file with Whisper or Cohere Transcribe 2.0 Nano, or translates its speech into English with Whisper, and prints the text as the model writes it.

![speech-transcriber graph topology](../../../portal/assets/examples/speech-recognition/speech-transcriber/topology.svg)

- `model.id` picks the model's class, and each class holds that model's whole Neat flow: `Whisper` in `utils/whisper.py` and `CohereTranscribe_2_0_Nano` in `utils/cohere.py`. Each model splits the audio, runs, and decodes in its own way, so `main.py` only reads the config, checks the language and the task against the model, and prints the words each step adds.
- Whisper loads its model folder with `pyneat.genai.ASRModel`, and sends each clip as a `GenerationRequest` whose `audio` is a float32 tensor tagged as 16 kHz mono audio, with the language and the task. Each request carries the task, so Whisper transcribes the speech, or translates it into English.
- Whisper hears at most 30 s per request. `speech_clips` cuts each clip at the quietest 100 ms in the last 5 s of its 30 s, so long audio needs few cuts and a cut falls between words when the speaker pauses, and the application sends no request for a clip without speech.
- Cohere hears at most 35 s per encoder call. `clip_bounds` cuts a longer recording as Cohere's own feature extractor does: each clip ends where the quietest 100 ms of its last 5 s starts, and the next clip starts there, so no audio is left out or read twice. When the speaker pauses for 100 ms or more in those 5 s, the cut falls in the pause. Without such a pause, the cut falls inside speech, and the model can drop the word it splits.
- For each clip, the application computes the log-mel features and runs the encoder package on the MLA through a `pyneat.Model`: it sends the features, masks, and bias as float32 arrays, in the package's input order, and the package converts them to BF16 itself. The encoder returns the keys and values each decoder layer attends to.
- The package's INT8 decoder step then writes the clip's text on the CPU with ONNX Runtime, one token per call, starting from a prompt that names the spoken language. The example transcribes Cohere's 14 languages, always names the language in the prompt, and does not translate with Cohere.

## Preview

![Speech transcriber preview](../../../portal/assets/examples/speech-recognition/speech-transcriber/image.png)

The preview is Whisper small transcribing the shipped WAV file on a Modalix DevKit.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access from the DevKit, to download Whisper with `pip` and `hf`, and to install the Python packages the application imports with `pip`.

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

Whisper comes from SiMa.ai's [Speech & Audio collection](https://huggingface.co/collections/simaai/speech-and-audio-models) on Hugging Face as a model folder. The default is Whisper small. For large-v3-turbo, replace `whisper-small-a16w8` with `whisper-large-v3-turbo-a16w8` in the last command:

```bash
source ~/pyneat/bin/activate
pip install huggingface_hub
hf download simaai/whisper-small-a16w8 --local-dir models/whisper-small-a16w8
```

Cohere Transcribe 2.0 Nano comes from the [model browser](https://developer.sima.ai/models/) as a package. Download it and unpack it:

```bash
sima-cli models download --id cohere_transcribe_2_0_nano --variant w8a16
```

```bash
unzip -o models/cohere_transcribe_2_0_nano/w8a16/cohere_transcribe_2_0_nano_w8a16_default.zip -d models/cohere_transcribe_2_0_nano/w8a16
```

The ZIP file holds the encoder package, `cohere_transcribe_2_0_nano_w8a16_mpk.tar.gz`, and beside it a `model/` folder with the runtime files the application reads: `runtime_config.json`, `processor_config.json`, `frontend.npz`, `tokenizer.json`, and the CPU decoder step, `decoder_cpu_int8.onnx`. Keep them as the ZIP file unpacks them. The `licenses/` folder holds the model's license.

`model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| `model.id` | Model | `model.path` | Role |
| --- | --- | --- | --- |
| `whisper` | `simaai/whisper-small-a16w8` | `../../../../../models/whisper-small-a16w8` | Default |
| `whisper` | `simaai/whisper-large-v3-turbo-a16w8` | `../../../../../models/whisper-large-v3-turbo-a16w8` | Supported |
| `cohere` | `cohere_transcribe_2_0_nano` (`w8a16`) | `../../../../../models/cohere_transcribe_2_0_nano/w8a16/cohere_transcribe_2_0_nano_w8a16_mpk.tar.gz` | Supported |

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

- `model.id`: `whisper` or `cohere`.
- `model.path`: Whisper's model folder, or Cohere's encoder package, with its runtime files in the `model/` folder beside it. The table above lists each.
- `input.source`: a 16 kHz mono 16-bit PCM WAV file. The shipped `assets/datasets/speech/sample.wav` is 42 s of English speech.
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

To convert another recording, run `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

To stop a long file early, press Ctrl-C, or send `SIGTERM`; the application stops after the current piece of text, which for Cohere is the current clip, and prints `stopped after <seconds> s`.

## Expected Result

The application prints the model folder or package and the source, then streams the transcript onto one line, and ends with the time the run took, model loading included. Whisper adds words as it writes each piece, and Cohere adds each clip's text when the clip is decoded, so the sample arrives in two parts:

```text
model=whisper-small-a16w8 source=assets/datasets/speech/sample.wav
Severe weather is the generic term for any dangerous weather phenomenon ... relatively simple to mine with primitive tools.
transcribed in <seconds> s
```

The recording says: "Severe weather is the generic term for any dangerous weather phenomenon with the potential to cause damage, serious social disruption, or loss of human life. High winds, hail, excessive precipitation, and wildfires are forms and effects of severe weather, as are thunderstorms, tornadoes, waterspouts, and cyclones. Aristotle, a philosopher, theorised that everything is made up of a mixture of one or more of four elements. They were earth, water, air, and fire. People have known about basic chemical elements such as gold, silver, and copper from antiquity, as these can all be discovered in nature in native form and are relatively simple to mine with primitive tools." Each model writes spelling and punctuation its own way.

Whisper small transcribed the 42 s file in 5.1 s on a DevKit, model loading included. Cohere took 25 s: 19 s to load the package and build the encoder's run, then the text of the first clip, 30 s of audio, appeared after 24 s, and the text of the second clip, 11 s of audio, 1.3 s later.

## Troubleshooting

- `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`: convert the file with the ffmpeg command above.
- `<config> is missing model.id`: the config was written before the example had two models. Add `id: whisper` under `model`.
- `model.id: unknown value`: set `whisper` or `cohere`.
- `inference.language: unknown value '<code>' for whisper` or `for cohere`: the model does not support that language. Use a code from the file the error names, such as `en`. `auto` works only for Whisper: for Cohere, name the language.
- `inference.task: unknown value 'translate' (expected transcribe)`: Cohere does not translate. Set `transcribe`, or use Whisper small to translate.
- `inference.task: unknown value`: set `transcribe` or `translate`.
- `No such file or directory` for `runtime_config.json` or an ONNX file: keep the `model/` folder beside Cohere's encoder package, as the ZIP file unpacks them.
- `No module named 'onnxruntime'`, `'tokenizers'`, or `'scipy'`: install `requirements.txt` into the `pyneat` environment, as `Run` shows.

## Source Files

- Application: `src/python/main.py`
- Whisper's model, clips, and requests: `src/python/utils/whisper.py`
- Cohere's clips, log-mel features, encoder run, and greedy decoder: `src/python/utils/cohere.py`
- Shared runtime files: `src/common/`

The shipped `assets/datasets/speech/sample.wav` joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split with 0.5 s of silence between them, each scaled to a peak of half full scale and converted to 16-bit PCM. FLEURS is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
