# GenAI

Choose the handle for an LLM, VLM, or speech (ASR) model. A detection task never needs this
file.

The GenAI APIs run LLM, VLM, and ASR models from a deployed LLiMa model directory, not from a
classic `*_mpk.tar.gz` archive. [GenAI](core-api/outputs/genai.md#options) defines every
class, request field, and result named here.

## Choose the handle

| The application | Use |
|---|---|
| Calls a model in-process and may not know its task | `genai::GenAIModel` / `pyneat.genai.GenAIModel`, which detects LLM, VLM, or ASR |
| Calls a text-only LLM or an image-capable VLM | `genai::VisionLanguageModel` / `pyneat.genai.VisionLanguageModel` |
| Transcribes speech with a Whisper model directory | `genai::ASRModel` / `pyneat.genai.ASRModel` |
| Transcribes speech with an encoder package, an `*_mpk.tar.gz` beside a `model/` folder, such as Parakeet, Nemotron, or Fluid Speech Pro | No GenAI handle: the encoder runs as a Neat `Model`, and the application prepares its features and decodes on the CPU, as `live-speech-transcriber` in the installed examples does. A package that takes float32 inputs and converts them itself, such as Cohere Transcribe, needs no graph: `speech-transcriber` runs NumPy arrays through the runner that `Model::build(...)` returns |
| Serves one or more models over HTTP to a browser, UI, or remote client | `genai::GenAIServer` / `pyneat.genai.GenAIServer` |
| Runs GenAI as one stage inside a larger `Graph` | `genai::graphs::VisionLanguage(...)` or `genai::graphs::SpeechTranscriber(...)` |

Direct in-process calls are the simplest path for embedded logic and tests. Choose
`GenAIServer` when the boundary is HTTP. An application that detects and then generates holds
its GenAI model beside its Neat `Model` in one process on Neat Core newer than 0.6.2, as
the installed example `tracked-object-describer` does: it loads a `VisionLanguageModel` after the
detector's `Model` and calls `run()` from a worker thread, so a generation never blocks the pull
loop, and joins that thread before the process exits, as the
[GenAI](core-api/outputs/genai.md#pitfalls) pitfalls require. On Neat Core 0.6.2 and older the second of the two fails to open the MLA, as
[GenAI](core-api/outputs/genai.md#pitfalls) says ([core#1564](https://github.com/sima-neat/core/issues/1564)): with the GenAI model built first,
building the `Model`'s graph ends the process after `get_handle:FATAL:cannot respecify argc/argv`,
and with the `Model` built first, loading the GenAI model raises
`RuntimeError: Failed to connect MLA-RT`. On those versions the GenAI side runs behind
`GenAIServer` in its own process. Either way the two share the MLA, so bound and pace generation
as the optimizer skill's "Pace GenAI generation against inference" describes.

## Build the request

- When the user supplies the model directory, check `task()`, `accepts_text()`,
  `accepts_image()`, `accepts_audio()`, and `model_id()` before building a task-specific
  request.
  [GenAIModel methods](core-api/outputs/genai.md#genaimodel-methods) lists them.
- Use `run(request)` for a full result, and `stream(request)` for incremental output or
  cancellation.
- One prompt or chat message carries direct images or cached images, not both. A chat
  history can mix them across messages.
- [GenerationRequest](core-api/outputs/genai.md#generationrequest) gives the fields for a
  prompt or chat history, images, audio, reasoning, and tools.
- For Whisper, send `audio` as 16 kHz mono clips of at most 30 s, tagged with an `AudioSpec`,
  and translate with Whisper small or medium, not large-v3-turbo. Core has no audio input
  node, so a microphone is read through `arecord`. [GenAI](core-api/outputs/genai.md#pitfalls)
  gives each of these.

## Measure it

The Model Browser gives an LLM or VLM its time to first token and its decode and prefill
rates. It gives an ASR model the latency of one step and no accuracy. Measure the
application's own KPIs on the DevKit. `GenerationResult.metrics` holds `tokens_per_second`,
`time_to_first_token_s`, and `generated_tokens` for each request, as
[Result types](core-api/outputs/genai.md#result-types) says.

## Serve it over HTTP

- Add each model directory under a stable served name.
- The server listens on every network interface by default. Set `host = "127.0.0.1"` when
  only programs on the board call the server.
  [GenAIServerOptions](core-api/outputs/genai.md#genaiserveroptions) gives the defaults, and
  [GenAIServer methods](core-api/outputs/genai.md#genaiserver-methods) the lifetime calls.
- Bind it only to a trusted interface, or put it behind a network layer that controls access
  and encrypts traffic, as [GenAI](core-api/outputs/genai.md#pitfalls) says.

## GenAI in a graph

GenAI graph fragments follow the same named-endpoint rules as other graphs.
[Graph fragments](core-api/outputs/genai.md#graph-fragments) gives both fragments in each
language.
