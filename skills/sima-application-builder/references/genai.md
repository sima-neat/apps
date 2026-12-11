# GenAI

The GenAI APIs run LLM, VLM, and ASR models from a deployed LLiMa model directory, not from a
classic `*_mpk.tar.gz` archive. `include/neat/genai.h`, `include/genai/`, and Core's
`docs/develop-apps/development-workflow/genai-model/` define them.

## Choose the handle

| The application | Use |
|---|---|
| Calls a model in-process and may not know its task | `genai::GenAIModel` / `pyneat.genai.GenAIModel`, which detects LLM, VLM, or ASR |
| Calls a text-only LLM or an image-capable VLM | `genai::VisionLanguageModel` / `pyneat.genai.VisionLanguageModel` |
| Transcribes speech | `genai::ASRModel` / `pyneat.genai.ASRModel` |
| Serves one or more models over HTTP to a browser, UI, or remote client | `genai::GenAIServer` / `pyneat.genai.GenAIServer` |
| Runs GenAI as one stage inside a larger `Graph` | `genai::graphs::VisionLanguage(...)` or `genai::graphs::SpeechTranscriber(...)` |

Direct in-process calls are the simplest path for embedded logic and tests. Choose
`GenAIServer` when the boundary is HTTP. Choose it also when the same process already holds a
Neat `Model`: a GenAI model and a Neat `Model` cannot be built in one process
([core#1564](https://github.com/sima-neat/core/issues/1564)). With the GenAI model built first,
building the `Model`'s graph ends the process after `get_handle:FATAL:cannot respecify argc/argv`.
With the `Model` built first, loading the GenAI model raises
`RuntimeError: Failed to connect MLA-RT`. The two share the MLA across processes, so an
application that detects and then generates runs the GenAI model behind `GenAIServer` in its own
process and calls it over HTTP.

When a model directory fails to load with `key 'log_probe_enabled' not found`, the directory
is older than the installed Core. Download the model again.

## GenAIModel

- `task()`, `accepts_text()`, `accepts_image()`, `accepts_audio()`, and `model_id()` describe
  the model. When the user supplies the model directory, check them before building a
  task-specific request.
- `run(request)` waits for a full `GenerationResult`. `stream(request)` yields `TokenSample`
  values. Use it for incremental output or cancellation.
- The Model Browser gives an LLM or VLM its time to first token and its decode and prefill
  rates. It gives an ASR model no numbers. Measure the application's own KPIs on the DevKit.
  `GenerationResult.metrics` (`GenerationMetrics` in `include/genai/GenAIValueTypes.h`) holds
  `tokens_per_second`, `time_to_first_token_s`, and `generated_tokens` for each request.

## GenerationRequest

- Use `prompt` for a single-turn request, with `system_prompt` when needed. Use `messages` for
  chat history, with images attached per message. A request carries one of the two.
- Use `images` for VLM prompt images. A request carries direct images or cached images, not both.
  To reuse images across requests, call `VisionLanguageModel::encode(images)` once, then set
  `use_cached_images = true` on each request (or on the `ChatMessage`) instead of passing
  `images`. `cached_image_count()` reports how many are cached.
- Use `audio` or `audio_file` for ASR. Set `language` when the source language is known, or
  leave it `auto`, and choose the `asr_task` the application needs. Check the returned
  language, `no_speech_prob`, and `avg_logprob` before keeping or retrying a transcription.
- When the application translates speech into English, use Whisper small or medium, because
  Whisper large-v3-turbo ignores `ASRTask::Translate` and returns the spoken language without an
  error.
- When `audio` holds a tensor, tag it as 16 kHz mono PCM: in Python set `tensor.semantic.audio`
  to an `AudioSpec` with `sample_rate = 16000`, `channels = 1`, and `interleaved = True`. A new
  `AudioSpec` has `sample_rate` and `channels` at `0`, and the request fails with
  `GenerationRequest::audio requires mono PCM`.
- When the audio runs longer than 30 s, send it to Whisper as clips of at most 30 s, because a
  request transcribes only its first 30 s and drops the rest without an error. Cut each clip at the
  quietest 100 ms in its last 5 s, so long audio needs few cuts and a cut falls between words when
  the speaker pauses. Skip clips without speech: Whisper writes text such as "you" for silence.
  A request's time grows with the text Whisper writes: on a DevKit, Whisper small took 0.28 s for
  2 s of speech and 1.6 s for 30 s.
- Core has no audio input node. To transcribe a microphone, run `arecord -D <device> -f S16_LE
  -r 16000 -c 1 -t raw -` and read its output. `arecord -L` lists the device names, and a
  `plughw:` device converts the rate and channels. Read the pipe in a thread: it holds about 2 s,
  and audio is lost while a model loads or decodes. One program records from a device at a time.
- Set `enable_thinking` only for a model that supports reasoning. Read
  `GenerationResult.reasoning` or `TokenSample.reasoning` separately from the answer text.
  `reasoning_effort` (`low` by default, `medium`, or `high`) sets how much the model reasons,
  independent of `enable_thinking`, and only models whose chat template reads it respond.
- For tool-calling models, set `tools` and read the parsed calls from `tool_calls`.
  `tool_choice` accepts only `"auto"` or `"none"`, and any other value fails the request.

## GenAIServer

1. Create `GenAIServerOptions`. The defaults are `host = "0.0.0.0"`, every network interface,
   and `port = 9998`. Set `host = "127.0.0.1"` when only programs on the board call the server.
2. Construct `GenAIServer` and add one or more model directories with stable served names.
3. Call `start()` and `stop()` to manage its lifetime. C++ also has `serve()`, which blocks
   until `stop()`. Python has no `serve()`: call `start()`, then wait on the application's stop
   flag.
4. Manage models with `model_names()` and `remove_model(...)`.

`stop()` also removes the registered models, so add them again before restarting the same
server object.

`GenAIServer` has no authentication or TLS and allows CORS requests from any origin. Bind it
only to a trusted interface, or put it behind a network layer that controls access and
encrypts traffic.

## GenAI in a graph

GenAI graph fragments follow the same named-endpoint rules as other graphs:
[graph topologies](graph-topologies.md). In Python they are
`pyneat.genai.graphs.vision_language(...)` and `pyneat.genai.graphs.speech_transcriber(...)`.
