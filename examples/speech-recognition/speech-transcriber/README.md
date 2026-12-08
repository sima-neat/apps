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

```text
How does audio move through speech-transcriber?

   ┌────────────────────────────────┐
   │ read_wav (sima_examples.wav)   │
   └────────────────────────────────┘
                    │ 16 kHz samples
                    ▼
   ┌────────────────────────────────┐
   │ speech_clips (utils/)          │
   └────────────────────────────────┘
                    │ clips of up to 30 s, cut at quiet moments
                    ▼
   ┌────────────────────────────────┐
   │ pyneat.genai.ASRModel          │
   │ stream() per clip              │
   └────────────────────────────────┘
                    │ text pieces
                    ▼
   ┌────────────────────────────────┐
   │ terminal: the words each piece │
   │ adds, streamed onto one line   │
   └────────────────────────────────┘
```

- `main.py` holds the whole Neat flow: it loads the model folder with `pyneat.genai.ASRModel`, and sends each clip as a `GenerationRequest` whose `audio` is a float32 tensor tagged as 16 kHz mono audio, with the language and the task.
- Whisper hears at most 30 s per request. `speech_clips` in `utils/whisper.py` cuts each clip at the quietest 100 ms in the last 5 s of its 30 s, so long audio needs few cuts and a cut falls between words when the speaker pauses, and the application sends no request for a clip without speech.
- Each request carries the task, so Whisper transcribes the speech, or translates it into English.

## Preview

![Speech transcriber preview](../../../portal/assets/examples/speech-recognition/speech-transcriber/image.png)

The preview is Whisper small transcribing the shipped WAV file on a Modalix DevKit.

## Prerequisites

- `sima-cli` ([documentation](https://developer.sima.ai/software/tools/sima-cli/)) on the Modalix DevKit, or in a Neat SDK container paired with it.
- Internet access from the DevKit, to download the model with `pip` and `hf`.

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

`model.path` starts at the config file, so each value reaches `prebuilt-apps/models/` with `../../../../../models/`:

| Model | `model.path` | Role |
| --- | --- | --- |
| `simaai/whisper-small-a16w8` | `../../../../../models/whisper-small-a16w8` | Default |
| `simaai/whisper-large-v3-turbo-a16w8` | `../../../../../models/whisper-large-v3-turbo-a16w8` | Supported |

## Configure

Open `${APP_DIR}/src/common/config.yaml`.

- `model.path`: the model folder. The table above lists each.
- `input.source`: a 16 kHz mono 16-bit PCM WAV file. The shipped `assets/datasets/speech/sample.wav` is 42 s of English speech.
- `inference.language`: the spoken language, a code from `support/labels/whisper_languages.txt` such as `en`, `de`, or `cy`, or `auto` to let Whisper detect it.
- `inference.task`: `transcribe`, or `translate` to write English text for speech in another language. Whisper large-v3-turbo ignores `translate` and writes the spoken language, so use Whisper small to translate.

To convert another recording, run `ffmpeg -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <output>.wav` on a machine with ffmpeg.

## Run

```bash
source ~/pyneat/bin/activate
pip install -r ${APP_DIR}/src/python/requirements.txt
python3 ${APP_DIR}/src/python/main.py \
  --config ${APP_DIR}/src/common/config.yaml
```

To stop a long file early, press Ctrl-C, or send `SIGTERM`; the application stops after the current piece of text and prints `stopped after <seconds> s`.

## Expected Result

The application prints the model folder and the source, then streams the transcript onto one line as Whisper writes each piece, and ends with the time the run took, model loading included:

```text
model=whisper-small-a16w8 source=assets/datasets/speech/sample.wav
Severe weather is the generic term for any dangerous weather phenomenon ... relatively simple to mine with primitive tools.
transcribed in <seconds> s
```

The recording says: "Severe weather is the generic term for any dangerous weather phenomenon with the potential to cause damage, serious social disruption, or loss of human life. High winds, hail, excessive precipitation, and wildfires are forms and effects of severe weather, as are thunderstorms, tornadoes, waterspouts, and cyclones. Aristotle, a philosopher, theorised that everything is made up of a mixture of one or more of four elements. They were earth, water, air, and fire. People have known about basic chemical elements such as gold, silver, and copper from antiquity, as these can all be discovered in nature in native form and are relatively simple to mine with primitive tools." Each model writes spelling and punctuation its own way.

Whisper small transcribed the 42 s file in 5.1 s on a DevKit, model loading included.

## Troubleshooting

- `input.source: <file> must be a 16 kHz mono 16-bit PCM WAV file`: convert the file with the ffmpeg command above.
- `inference.language: unknown value '<code>' for whisper`: Whisper does not support that language. Use a code from the file the error names, such as `en`, or `auto`.
- `inference.task: unknown value`: set `transcribe` or `translate`.

## Source Files

- Application, with the model, the requests, and the streamed text: `src/python/main.py`
- Whisper's clips: `src/python/utils/whisper.py`
- Shared runtime files: `src/common/`

The shipped `assets/datasets/speech/sample.wav` joins four recordings of the [FLEURS](https://huggingface.co/datasets/google/fleurs) English (en_us) test split with 0.5 s of silence between them, each scaled to a peak of half full scale and converted to 16-bit PCM. FLEURS is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Development From Source

To modify or test this example, use the [Apps contributor workflow](https://github.com/sima-neat/apps/blob/main/CONTRIBUTING.md).
