# Sophon-Realtime-4B-Flash (`qwen3`)

[← back to model index](README.md) | [中文](sophon-realtime_zh-cn.md)

Sophon-Realtime-4B-Flash by Adventists AI holds spoken conversations in Chinese and English. It hears the
user's voice itself (nothing is transcribed first), judges from what it hears whether the user has finished,
and speaks its reply while it is still writing it. The user can talk over it at any time. Its larger successor,
[Sophon-Realtime v2 29B](sophon-realtime-v2.md), also thinks while it speaks, sees pictures, writes down what the user
said and calls functions.

It has three parts, which run together on one device:

- the **thinker**, a fine-tuned Qwen3-4B, writes the replies. It is the GGUF you load as the model;
- the **ear**, the Qwen3-ASR audio encoder and a projector, turns speech into input rows for the thinker. It
  is what `--mmproj` names;
- the **talker**, a fine-tuned Qwen3-TTS decoder with its code predictor and codec, speaks the text.
  TensorSharp finds it, and the voices, beside the ear. Its file also has the encoder that takes the voice from a
  recording.

| Property | Value |
|---|---|
| GGUF architecture | `qwen3` (the thinker). Other dense Qwen3 text models load through the same class, with the position scaling their file names (linear or YaRN) and the reasoning their template asks for (hybrid, Instruct or Thinking) |
| Model class | `Qwen3Model` on the shared decoder runtime; ear, talker, predictor and codec in [`TensorSharp.Models/Models/Sophon/`](../../TensorSharp.Models/Models/Sophon/) |
| Input | text; speech, as a live stream on `/v1/realtime` or a WAV, MP3 or Ogg Vorbis clip on the other routes |
| Output | text; 24 kHz speech |
| Languages | Chinese and English |
| Voices | `chelsie` (the default) and `brand`, each with a Chinese and an English vector, and [voices from recordings](sophon-realtime-v2.md#voices-from-recordings) |
| Live conversations | [`/v1/realtime`](../../TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime), OpenAI's Realtime protocol over WebSocket |
| Thinking | `<think>`, off unless asked for |
| Tool calling | the protocol works, but the 4B thinker was not trained for it ([Limits](#limits)) |
| Ready-made configs | [`config/sophon-realtime-4b-flash.json`](../../config/sophon-realtime-4b-flash.json) (Q8_0 thinker), [`config/sophon-realtime-4b-flash-q4.json`](../../config/sophon-realtime-4b-flash-q4.json) (Q4_K_M) |
| TensorAgent | `sophon-realtime-4b-flash-q8-0` (experimental, 24 GB tier) |
| License | Apache-2.0, weights and code |

## Run it

The config downloads its pinned files (9.2 GB) on the first run and checks their SHA-256.

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-4b-flash.json
```

The server then offers:

- live conversations on `ws://localhost:5000/v1/realtime`. OpenAI's SDKs and Microsoft.Extensions.AI's
  `IRealtimeClient` connect to it unchanged; see the
  [C# and Python examples](../../TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime);
- text to speech on `/v1/audio/speech`;
- spoken questions and spoken replies on `/v1/chat/completions`, `/v1/responses` and in the Web UI
  (**Speak replies**);
- voices from recordings, as [with v2](sophon-realtime-v2.md#voices-from-recordings): 3 to 12 seconds of speech become a
  voice with a name. Use only your own voice, or one whose owner agreed. Each of the two models speaks with the voices
  that were made with the other.

One question from a file, answered into another:

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/sophon-realtime-4b-flash.json --audio question.wav --speech-out reply.wav
```

A clip given without `--input` is the user's turn, and the model answers it. With `--input`, the text and the
clip make one turn. The Web UI and TensorAgent do the same with a recording that is sent without words.

In the Web UI, TensorAgent and the CLI, typed chats included, the model has its project's system prompt in place
of the skills and tools that other models get. Behind those, 6,000 tokens of English, it answered 23 of 45 Chinese
questions in English, and under its own prompt it calls no tool ([Limits](#limits)). A chat that asks for a skill
(picked in the page, `--skill`, `/skill`), that holds a picture or an Office file, which only a tool can open, or
that asks for tools in the CLI (`--code-exec`, `--tools`, `--mcp`) gets them without the prompt. So does a chat with
your own system prompt (`--system`), which replaces the model's. MCP servers ticked in the page, as they are by default,
do not ask for tools: they are used in such chats only, whatever the page's count says. The HTTP APIs add the prompt
only to a request for a spoken reply.

The config names no backend: a Mac runs `ggml_metal`, a machine with an NVIDIA GPU `ggml_cuda`. On NVIDIA,
prefer `ggml_cuda` to the direct `cuda` backend for this model ([Speed](#speed)).

## Files

| Part | File | Size | From |
|---|---|---:|---|
| Thinker, Q8_0 | `Sophon-Realtime-4B-Flash-Q8_0.gguf` | 4.28 GB | [Xylolabs/Sophon-Realtime-4B-Flash-GGUF](https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF) |
| Thinker, Q4_K_M | `Sophon-Realtime-4B-Flash-Q4_K_M.gguf` | 2.50 GB | the same |
| Ear | `ear/ear.safetensors` | 0.39 GB | [adventists-ai/Sophon-Realtime-4B-Flash-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-MLX) |
| Voices | `voices/{chelsie,brand}_{zh,en}.npy` | 33 KB | the same |
| Talker | `talker/model.safetensors` | 3.86 GB | [adventists-ai/Sophon-Realtime-4B-Flash](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash) |
| Codec | `talker/speech_tokenizer/model.safetensors` | 0.68 GB | the same |

The safetensors are read as published; nothing is converted. Keep the folders above, or put everything in one
folder as `ear.safetensors`, `talker.safetensors`, `speech_tokenizer.safetensors` and `chelsie_zh.npy` … (as the
configs do). The `.pt` voices of the main repository work too. With the ear alone the model listens and writes,
and the log says which file its speech lacks.

**Which thinker.** Q8_0, unless memory is short. Over 80 recorded conversations, the Q8_0 thinker chose the
original BF16 weights' next word 99% of the time and Q4_K_M 93%. The mean negative log-likelihood of the original
replies is 0.221 for BF16, 0.222 to 0.224 for Q8_0 and 0.261 for Q4_K_M.

**Memory.** About 7 GB of weights with Q8_0 or 5.2 GB with Q4_K_M, plus 147 KB for each token of conversation. A
second of the user's speech is about 6 tokens. The talker is requantized to Q8_0 as it loads; its code
predictor and the codec stay in F16.

## A live conversation

A client opens `/v1/realtime`, streams the microphone without stopping, silence included, and plays what comes
back. The rules are the project's own:

- **The end of a turn.** When the user falls silent, the model is asked whether they have finished, are still
  talking, are only humming along, or are hesitating. It is asked 0.2 s into the pause and again at 0.35, 0.5,
  0.8, 1.3 and 2.0 s, and each time a lower probability (from 95% down to 25%) is enough to end the turn. After
  2 s of silence the turn ends in any case.
- **Early replies.** A reply is begun 0.1 s into every pause and kept back until the turn is known to be over.
  If the user goes on within 2 s of its end, the reply is dropped and the two parts become one turn.
- **Talking over the model.** The reply stops as soon as the user is heard to speak, and the conversation keeps
  only the part they had heard. A short "mm-hm" does not count: the model recognises it, and the reply is taken
  up again where it stopped.
- **The language.** Name it if you know it: `audio.input.transcription.language` or `audio.output.language`, in
  Microsoft.Extensions.AI `TranscriptionOptions.SpeechLanguage`. It picks the language of the system prompt and of
  the question about the end of a turn. A session that names none has the project's English prompt, under which the
  model answers users in their own language: it did for all of 497 test questions in Chinese and in English.
- **A change of language.** By itself the model goes on in the language of the conversation. After two turns in the
  other language it answered 58 of 102 questions in that one, and so it often did a turn later. So while a reply is
  being begun, TensorSharp also has the model begin one to the new turn alone, which tells the language it heard. If
  that is not the language of the last reply, the turn gets a note, `(The user is speaking English now.)`, and the
  reply is begun again: then 2 of 102 were in the wrong one. The turn keeps its note in the later prompts, and a user
  who comes back to their language gets one as well. A turn without a change is answered about 40 ms later for it on an
  M5 Pro, which the pause at the end of a turn hides. There are notes for Chinese, English, Japanese and Korean. A named
  language and your own instructions switch them off.
- **Instructions** replace the project's system prompt. Without any, the model is told that it is Sophon and that
  its replies are spoken, so they are short and free of markdown.

A client can choose otherwise with `turn_detection`: `server_vad` with a `silence_duration_ms` ends turns by silence
alone, and `null` leaves them to the client. The
[protocol reference](../../TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime) has the details.

## Quality

The reference is the project's own server (commit `a236102c1afa`; vLLM and vLLM-Omni) with the published BF16
weights on an NVIDIA A40, and its encoder and talker run in PyTorch.

**The ear.** Relative L2 distance of its output rows from the reference's in F32, for six clips of 1 to 31 s:

| Backend | Distance | Encoding a 2 s clip |
|---|---:|---:|
| `ggml_metal` (M5 Pro) | 0.6-1.2e-3 | 10.1 ms |
| `mlx` (M5 Pro) | 1.4-4.2e-3 | 20.3 ms |
| `ggml_cuda` (A40) | 0.65-1.7e-3 | 6.5 ms |
| `cuda` (A40) | 0.57-1.4e-3 | 10.3 ms |
| `ggml_vulkan` (A40) | 0.65-0.95e-3 | 14.4 ms |
| `ggml_cpu` (M5 Pro) | 1.4-2.1e-6 | 99 ms |
| `cpu` (M5 Pro) | 3e-6 | 138 ms |

**The end of a turn.** On 132 questions about recorded pauses, the Q8_0 thinker decides otherwise than BF16 once
at the 50% threshold, three times at 35% and never at 25%; Q4_K_M twice, five times and twice. Neither takes a
turn for a hum where BF16 does not.

**The replies.** Spoken questions sent over HTTP have the reference's token count in every prompt. Greedy replies of the
Q8_0 thinker are the BF16 reference's word for word for 16 of 19 questions on `ggml_metal`, `ggml_cuda` and
`ggml_vulkan` and for 17 on `cuda`; those of Q4_K_M for 7 of 20. The others begin alike and part where two words are
nearly equally likely.

**The speech.** The hidden rows of the Q8_0 talker have a cosine of 0.9997 to 0.9999 with the reference's. Whisper
medium, writing down what was spoken, disagrees with the text in:

| Speech | English words | Chinese characters |
|---|---:|---:|
| The talker alone, on each of `ggml_cuda`, `cuda` and `ggml_vulkan` | 0.00% (of 163) | 0.99% (of 404) |
| Live conversations, TensorSharp | 0.93% | 2.99% |
| Live conversations, the reference | not measured | 3.21% |

Most of the Chinese differences are numbers written in another way and homophones, on both sides.

In a few of a hundred replies the talker misses the end of its text and goes on in silence, up to 16 s long with the
reference. TensorSharp ends a reply two seconds after its last sound. No pause between words was that long: the longest
one measured was 1.4 s.

## Speed

One conversation at a time, Q8_0 thinker. "Live" is the time from the user's last word to the first sound of the reply,
for the four questions of a Chinese conversation. The second one sounds to the model as if more were coming, so it
waits; the project's own server does so too. "Over HTTP" is the median over 21 spoken questions from the request to the
first text and to the first sound.

| Server | Live, s | Over HTTP, ms | Speech made, × real time |
|---|---|---:|---:|
| A40, `ggml_cuda` | 0.29, 1.46, 0.47, 0.35 | 93 / 169 | 4.8-6.2 |
| A40, `ggml_vulkan` | 0.45, 0.96, 0.38, 0.36 | 121 / 230 | 4.5-5.2 |
| A40, `cuda` | 0.36, 1.96, 0.78, 0.45 | 96 / 221 | 2.4-3.2 |
| A40, the project's own server | 0.39, 2.43, 0.58, 0.46 | 116 / 377 | |
| M5 Pro, `ggml_metal` | 0.31, 1.96, 0.31, 0.32 | 40 / 152 | 3.5-3.7 |
| M5 Pro, `mlx` | 0.40, 1.26, 0.37, 0.40 | | 1.7-2.3 |
| M5 Pro, `ggml_cpu` | 0.73, 1.96, 0.81, 0.87 | | 1.0-2.5 |

**Several conversations at once.** Replies that are spoken at the same time share the talker's steps: four at once make
10 to 15 seconds of speech a second on `ggml_cuda` and 10 on `ggml_metal`, but 4.4 to 5.9 on `cuda`. With four live
conversations there was no gap over 0.04 s in what the users heard on `ggml_cuda` and `ggml_metal`. On `ggml_vulkan` 3 of
16 replies had gaps of up to 0.5 s, and on `cuda` there were gaps of up to 1.4 s: use `cuda` for one conversation at a
time.

**Memory in use.** On the A40, after four conversations at once: 15.1 GB with `ggml_vulkan`, 16.4 GB with `ggml_cuda` and
21.0 GB with `cuda`. On the Mac, the server's process: 8.8 GB with `ggml_metal`, 7.8 GB with `mlx`, and 13 GB with
`ggml_cpu`, which keeps the weights in its own layout beside the file.

**The very first start with Vulkan** takes some 12 s longer to be ready for speech: the driver compiles the shaders and
keeps them for later starts.

## How it runs

The model has no engine of its own:

- The thinker is a `StandardDecoderModel`: the graph IR, continuous batching, prefix cache and tensor executors that
  every decoder shares. The ear, the code predictor, the codec and the encoder of voices are `NetworkGraph` programs on
  the same executors. The codec's SnakeBeta activation is the graph operation `Snake`, which every executor implements.
- The ear encodes a clip 8 s at a time and remembers what it encoded last, so that of a turn that goes on only the last
  8 s are encoded again.
- A spoken turn is a prompt whose `<|audio|>` places take the ear's rows, one row for each 160 ms. The question about
  the end of a turn is a request of one prompt whose answer is read from the last logits, so it is batched with
  whatever else the engine is doing.
- `SophonSpeaker` works in rounds. A round takes every reply that has text one 80 ms frame further: a step of the
  talker, the predictor's 15 codes, the codec. While the thinker writes, its steps and the rounds take turns on the
  device, so a reply is spoken while it is written, and several conversations share each round.
- The talker gets the numbers of Chinese and English texts in words (`SpokenNumbers`); what the client reads keeps its
  digits. After digits the talker sometimes goes on past its last word, for up to 15 s: v2's in 64 of 720 readings of
  nine short sums, and in 1 of 2,240 once the numbers were words.
- The server builds the programs of the ear and the talker once it has been idle for 2 s after its port opened, so
  the first conversation need not wait for them.

Sources: `Qwen3Model.cs` and `Qwen3Model.Sophon.cs` in `TensorSharp.Models/Models/Qwen3/`; the ear, the talker and the
questions about turns in `TensorSharp.Models/Models/Sophon/`; the conversation in `TensorSharp.Chat/Realtime/`; the protocol
in `TensorSharp.Server/ProtocolAdapters/OpenAIRealtime*.cs`. Tests: `Sophon*Tests`, `Realtime*Tests`,
`OpenAIRealtimeProtocolTests` and `LiveReplyTests`. The probes behind the tables above are in `eng/sophon/`;
`eng/validation/MeaiRealtimeProbe` drives a running server with Microsoft.Extensions.AI's client.

## Limits

- **No transcript of the user.** Asked to write down what it hears, the model got 23% of the characters wrong, so a
  request for input transcription is answered with `transcription_not_supported`. The project runs a separate speech
  recogniser for this.
- **Tools.** The project says that the 4B thinker "does not support tool calling". A client's functions are offered to it
  and its calls are parsed, but under the project's prompt, or any that says its words will be spoken, it called none of
  three functions for 24 questions that needed one. Without a prompt it called the right one for 11 of them spoken and
  16 typed. Use another model where tools matter.
- **Knowledge.** It is a 4B model. The project recommends its larger models where answers must be right. A knowledge
  library is searched for the words that the user typed; a spoken question has none, so nothing is found for it.
- **The time.** It does not know it, and asked for it mostly says that it cannot hear you: 19 of 30 replies in Chinese,
  25 of 30 in English. The project's own server answers the same clips in the same words. With the time in your
  instructions it told it in all of 90 replies.
- **Voices from recordings** were tested only with quiet recordings of synthetic voices
  ([what was measured](sophon-realtime-v2.md#voices-from-recordings)).
- **Other languages.** The talker has language codes for German, Spanish, French, Italian, Japanese, Korean,
  Portuguese and Russian too. They are passed on but not checked.
- **Sound tags.** Replies may hold tags such as `[laughter]` or `<strong>…</strong>`. They shape the speech and stay in
  the transcript; strip them if you show it.
- **One device.** With `--tp` or `--layer-split` the thinker loads, but it does not speak.
- **Images.** The published 4B takes none, although its system prompt says that it can see.
  [v2](sophon-realtime-v2.md#pictures) does.
