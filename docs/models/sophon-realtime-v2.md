# Sophon-Realtime v2 29B (`qwen35`)

[← back to model index](README.md) | [中文](sophon-realtime-v2_zh-cn.md)

Sophon-Realtime v2 29B by Adventists AI holds spoken conversations. It hears the user's voice itself (nothing is
transcribed first), judges from what it hears whether the user has finished, and answers at once: it thinks about the
question while it already speaks. The user can talk over it at any time. It also sees [pictures](#pictures), writes down
[what the user said](#transcripts), and speaks in its own voice or in
[one made from a recording](#voices-from-recordings). Its small sibling,
[Sophon-Realtime-4B-Flash](sophon-realtime.md), answers without thinking.

It has four parts, which run together on one device:

- the **thinker**, DuplexJev-27B, a fine-tuned Qwen3.8-27B, writes the replies and the thoughts behind them. It is the
  GGUF you load as the model;
- the **ear**, the Qwen3-ASR audio encoder and a projector, turns speech into input rows for the thinker. It is what
  `--mmproj` names;
- the **picture encoder**, Qwen 3.5's vision tower, turns pictures into input rows. TensorSharp finds it beside the ear;
- the **talker**, Sophon-TTS-Flash, a fine-tuned Qwen3-TTS decoder with its code predictor and codec, speaks the text.
  TensorSharp finds it beside the ear too. Its file also has the encoder that takes the voice from a recording.

| Property | Value |
|---|---|
| GGUF architecture | `qwen35` (the thinker) |
| Model class | [`Qwen35RuntimeModel`](../../TensorSharp.Models/Models/Qwen35/Runtime/Qwen35RuntimeModel.Sophon.cs) on the shared decoder runtime; ear, talker, predictor and codec in [`TensorSharp.Models/Models/Sophon/`](../../TensorSharp.Models/Models/Sophon/), as for the 4B |
| Input | text; [pictures](#pictures); speech, as a live stream on `/v1/realtime` or a WAV, MP3 or Ogg Vorbis clip on the other routes |
| Output | text; 24 kHz speech |
| Languages | it answers in the language it is spoken to; tested in Chinese and English ([Limits](#limits)) |
| Voice | `chelsie`, and [voices from recordings](#voices-from-recordings) |
| Live conversations | [`/v1/realtime`](../../TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime), OpenAI's Realtime protocol over WebSocket |
| Transcripts | on `/v1/realtime`, [of what the user said](#transcripts), when the client asks for them |
| Thinking | in a live conversation, while it speaks; elsewhere `<think>`, off unless asked for |
| Tool calling | yes, in live conversations too |
| Speculative decoding | n-gram drafts. The file's metadata counts an MTP block, but it holds none |
| Ready-made configs | [`config/sophon-realtime-v2-29b.json`](../../config/sophon-realtime-v2-29b.json) (Q8_0 thinker), [`config/sophon-realtime-v2-29b-q4.json`](../../config/sophon-realtime-v2-29b-q4.json) (Q4_K_M) |
| TensorAgent | `sophon-realtime-v2-29b-q4km` (experimental, 48 GB tier) |
| License | Apache-2.0, weights and code |

## Run it

A config downloads its pinned files on the first run and checks their SHA-256: 34.8 GB with the Q8_0 thinker, 23.0 GB
with Q4_K_M.

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-v2-29b-q4.json
```

The server then offers what it does [with the 4B](sophon-realtime.md#run-it): live conversations on
`ws://localhost:5000/v1/realtime`, to which OpenAI's SDKs and Microsoft.Extensions.AI's `IRealtimeClient` connect
unchanged, text to speech on `/v1/audio/speech`, and spoken questions and replies on `/v1/chat/completions`,
`/v1/responses` and in the Web UI (**Speak replies**).

One question from a file, answered into another:

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/sophon-realtime-v2-29b-q4.json --audio question.wav --speech-out reply.wav
```

In the Web UI, TensorAgent and the CLI, a chat with the model has the skills and tools that every model gets, behind one
line that says that it is Sophon: without that line it said that it was Qwen. The [4B](sophon-realtime.md#run-it) has the
project's system prompt in their place, but under that prompt v2 made up the output of a program it was asked to run. The
prompt is used for live conversations, for spoken replies over HTTP and with `--speech-out`, and in chats where the host has
no skill and no tool to offer. Your own system prompt (`--system`) replaces either.

The configs name no backend: a Mac runs `ggml_metal`, a machine with an NVIDIA GPU `ggml_cuda`.

## Files

| Part | File | Size | From |
|---|---|---:|---|
| Thinker, Q8_0 | `DuplexJev-27B-Q8_0.gguf` | 28.60 GB | [adventists-ai/Sophon-Realtime-v2-29B-GGUF](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF) |
| Thinker, Q4_K_M | `DuplexJev-27B-Q4_K_M.gguf` | 16.74 GB | the same |
| Ear | `ear/ear.safetensors` | 0.78 GB | [adventists-ai/Sophon-Realtime-v2-29B-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-MLX) |
| Picture encoder | `vision/visual.safetensors` | 0.92 GB | [adventists-ai/Sophon-Realtime-v2-29B](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B) |
| Talker | `talker/model.safetensors` | 3.86 GB | the same |
| Codec | `talker/speech_tokenizer/model.safetensors` | 0.68 GB | the same |
| The talker's vocabulary | `talker/vocab.json`, `talker/merges.txt` | 4.4 MB | the same |

The files are read as published; nothing is converted. Keep the folders above, or put everything in one folder as
`ear.safetensors`, `visual.safetensors`, `talker.safetensors`, `speech_tokenizer.safetensors`, `talker_vocab.json` and
`talker_merges.txt` (as the configs do). With the ear alone the model listens and writes, and the log says which file its
speech lacks. Without the picture encoder it refuses pictures; the rest works.

**Which thinker.** Q4_K_M is the one to begin with. It answers as many questions correctly as Q8_0
([below](#questions-with-one-right-answer)) and thinks over 40% faster, so its replies wait less for their
conclusions. Q8_0 is closer to the original weights: in 66 spoken conversations
its likeliest next word was that of the BF16 weights in 98.9% of 10,685 places, Q4_K_M's in 95.7%.

**Memory.** Everything runs on one device. On an A40 the Q4_K_M preset takes 23.8 GiB of GPU memory once it is loaded
and at most 30.0 GiB with four conversations at once; the Q8_0 preset takes 36.1 GiB and 42.0 GiB. What the prefix cache
keeps is given up when the memory is needed. With 23.0 GiB free, what a card with 24 GB has, Q4_K_M fills them once it
is loaded: one conversation is answered as fast, and of four at once each hears the answer to a puzzle begin after 1.5 s
instead of 1.1 s (median). On a Mac the Q4_K_M preset used up to 25.4 GiB, with four conversations at once. It was
tested on 48 GB; smaller Macs were not. `--kv-cache-dtype q4_0` or `q8_0` makes the thinker's cache smaller; the talker
keeps f16 where q4_0 is asked for, over which it draws its words out.

## A live conversation

A client opens `/v1/realtime`, streams the microphone without stopping, silence included, and plays what comes back. The
rules are those of the project's own server unless this section says otherwise.

- **It thinks while it speaks.** The first clause of a reply is written at once, and the talker speaks it while it is being
  written. Then the model is asked within the conversation, with one token for an answer, whether the user wants something
  worked out, such as a sum, a date or a puzzle, or only told. What is only to be told follows in one go, however long it
  is. Otherwise a request thinks about the user's turn, up to 1,600 tokens. It hears the turn and also reads what the model
  itself has written down of it: tried on 130 spoken puzzles outside a conversation, that made the thoughts a third
  shorter, and 127 answers were right instead of 121. Each later clause is written when the listener is about to run out of
  speech, from as much of the thought as there is, and once the thought is whole the rest follows in one go. An answer, a
  verdict or a number is not said before the thought is over: the reply first says a few words such as "Let me …" that buy
  time and then waits, telling a listener who has heard nothing for 5 s that it is still thinking, and after three times
  every 10 s. It concludes from an unfinished thought only when that has gone on for 400 more tokens or 30 s. The project's
  server thinks about every turn and waits for 3 s, which [was too short here](#questions-with-one-right-answer).
- **The end of a turn.** When the user falls silent, the model is asked within the conversation whether they have
  finished. It is asked 0.2 s into the pause and again at 0.6, 0.9, 1.2, 1.5 and 2.0 s, and each time a lower probability
  (from 95% down to 15%) is enough. After a long turn the reply also waits a little for more, 0.15 s for every second the
  user has spoken and at most 1.1 s in all: a listener who has heard a whole sentence cannot tell from it that another
  one follows. If the user goes on after a pause that was taken for the end, the next one has to be longer. These numbers
  are TensorSharp's own ([why](#the-end-of-a-turn)).
- **Early replies.** The reply and the thought are begun 0.1 s into a pause and kept back until the turn is known to be
  over. If the user goes on within 2 s of its end, both are dropped and the two parts become one turn.
- **A voice that does not break off.** On a Mac a token of the reply takes about as long to write and to speak as its
  speech is heard: 61 and 24 ms on an M5 Pro, for 80 ms. So while the text is being written the voice has next to nothing
  in hand. Once it has all the text of a passage it waits for nothing more and gets ahead of its listener, and there it
  therefore speaks clause by clause. Where the next words have to wait, for a number that is not whole yet or until the
  model has been asked something, the voice first says the words before them to their end: a short pause between two words
  is heard as one, a break within a word is not. A device that keeps up, such as an A40, speaks longer passages.
- **Talking over the model.** The reply stops as soon as the user is heard to speak, and the conversation keeps only the
  part they had heard. A short "mm-hm" does not count: the model recognises it, and the reply is taken up again.
- **Functions.** In a session with functions the model answers or calls at once, without a thought. The project's server
  thinks before it calls, which [did not make the calls better](#functions). For a question that has to be thought about
  the model has one more function, which the client neither declares nor sees: when it calls that, or only says that it
  will work something out, the reply goes on as one that is thought about. So does an answer with a number in its first
  sentence, or an explanation that goes on for long, if the model finds, asked as above, that there was something to work
  out. Where a short reply ends without a call, the model is asked in the same way whether it has only announced what it
  was to give, such as a story or an explanation: then the reply goes on and gives it. Before the first call of a turn the
  model says "One moment." in the user's language, so that the call is not met with silence. The client sends the results
  and a `response.create`, as with OpenAI's models.
- **Text only.** With `output_modalities: ["text"]` nobody waits for a first sound, so the model thinks to the end and
  then writes the reply.
- **The language.** The model answers in the language it hears. One named in the session
  (`audio.input.transcription.language` or `audio.output.language`) picks the talker's. Instructions of the client's own
  can hold it to the language they are written in: with `audio.output.language: "auto"` it follows the user all the same.
- **Instructions** replace the project's system prompt in front of the replies. The thinking request has the project's
  facts about Sophon before the conversation, as on the project's server, and after them the client's
  `reasoning.instructions`, or its `instructions` if there are none. In `reasoning.instructions` belongs what an answer may
  depend on, such as the date or the user's name, but no rules for speaking.
- **The time.** Instructions tell when a conversation began. If the session names what the user's clock shows
  (`"user_time": "2026-12-31T17:05:00+09:00"`), the model reads the time as "(17:12)" beside what the user says, whenever
  a minute has passed since it was told last. Say in the instructions what that is.
- **The history.** The last 8 turns or 2 minutes of speech stay in the model's view (`truncation: auto`).

Live replies are not sampled: the model takes the likeliest next word unless the client sets a `temperature`. Typed chats
use the config's sampling, which is what the thinker's own card asks for.

## Pictures

With the picture encoder beside the ear the model sees. It takes pictures in every chat API, in the Web UI and
TensorAgent, and with `--image` in the CLI, as
[other models that see](../../TensorSharp.Server.Host/API_EXAMPLES.md#chat-completions-with-image-multimodal-openai-format)
do. A conversation can hold pictures and speech together. On `/v1/realtime` a picture is part of a message of the user, as
a data URL:

```json
{"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
  {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."}]}}
```

The model reads the picture as soon as it comes. A picture without words belongs to what the user says next, so a client
can send it and leave the question to the user's voice. The
[API examples](../../TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime) say which pictures are refused.

On an NVIDIA A40 the model answered 12 of 12 questions about pictures correctly, and 3 of 3 later questions about the same
pictures. In a live conversation with pictures all its answers were right. The first sound came after 1.96 s for the first
picture after the start, when the encoder is used for the first time, and after 0.19 to 0.39 s for the later ones. The
encoder's rows differ little from those of Hugging Face's implementation, the resizing of the picture included: the signal is
53 to 61 dB over the difference there, and on an M5 Pro 58 to 64 dB on `ggml_metal` and 54 to 60 dB on `mlx`. (A photograph in a
JPEG file is less alike, 36 dB: the two read such files a little differently.)

## Transcripts

A client that shows what the user said asks for it in the session:

```json
{"type": "session.update", "session": {"type": "realtime", "audio": {"input": {"transcription": {}}}}}
```

The model then writes down each spoken turn, in `conversation.item.input_audio_transcription.delta` and `.completed`. The
first words come while the user still speaks: again and again the model writes down what was said so far, and the words
that will stay are sent. The reply does not wait for the rest, which comes in its first seconds: once the voice is a little
ahead of its listener, and 5 s after its first sound at the latest. Then the model writes down the whole turn once more,
when the voice has the time, and `.completed` has the result. Show that in place of the deltas. In 23 of 146 recordings it put something right: 8 times only a mark or a capital letter, 8 times
how a number is written, and 7 times a word.

The words are in the language that was spoken. Measured with 115 clips that macOS voices spoke, without noise, on a Mac
(`ggml_metal`, Q4_K_M): 0.5% of the Chinese characters were wrong and 3.0% of the English words, all of them numbers. Most
were digits for words ("10" for "ten"), once the number itself was wrong ("1000" for "ten thousand"). A clip took about
0.7 s. In 18 clips in eight other languages the errors were not counted, and real microphones and rooms with noise were not
measured. Replies began as soon with transcripts as without, after about 0.6 s (median of the [short questions](#speed)).

## Voices from recordings

The model speaks as `chelsie`, or in a voice made from 3 to 12 seconds of a recording in which one person speaks clearly,
in a quiet room. **Use only your own voice, or one whose owner agreed.**

In the Web UI and in TensorAgent, press **＋ My voice** beside **Speak replies**. The dialog records you or takes a file, and
replies and calls then use the voice. Over HTTP:

```bash
curl http://localhost:5000/v1/audio/voices -F name=Anna -F consent=true -F audio_sample=@anna.wav
curl http://localhost:5000/v1/audio/speech -H "content-type: application/json" \
  -d '{"model":"DuplexJev-27B-Q4_K_M","input":"Good morning!","voice":"Anna"}' -o morning.wav
```

`consent=true` is your statement that the voice is your own or that its owner agreed. The name then works wherever a voice
is chosen: in `/v1/audio/speech`, in spoken replies over HTTP and in the pages, and as `audio.output.voice` on
`/v1/realtime`. The recording is not kept. What is kept is a list of numbers that the talker speaks with, in
`~/.tensorsharp/voices.json`; TensorAgent has a file of its own in its data folder. The
[4B](sophon-realtime.md) speaks with the same voices, and the CLI with none. The
[API examples](../../TensorSharp.Server.Host/API_EXAMPLES.md#voices-from-recordings-v1audiovoices) have the routes and
their rules.

Measured on an A40, only with recordings of synthetic voices: a voice was made in 0.12 to 0.16 s, and the first byte of
`/v1/audio/speech` in it came after 0.7 to 0.9 s. The speech is like the recorded voice, not the same: its cosine likeness
was 0.58 to the recorded speaker and 0.44 to the others, and in 83% of the clips the right speaker was the nearest one.
Whisper large-v3-turbo read 20 of 790 words (2.5%) otherwise than the text. 3 s of recording were as good as 12 s. Compared
with the project's own code, the encoder's signal is 125 to 133 dB over the difference on `cuda`, `cpu` and `ggml_cpu`, 70 to
79 dB on `ggml_cuda`, `ggml_vulkan` and `ggml_metal`, and 56 to 59 dB on `mlx`.

## Quality

Measured on 30 December 2026 on a Mac with an M5 Pro and 48 GB (`ggml_metal`) and on an NVIDIA A40 with 48 GB
(`ggml_cuda`), with the Q4_K_M thinker unless a line says otherwise. The same client plays the same recordings to
TensorSharp and to the project's own server, at the speed of speech and over a local connection. The *first sound* is the
time from the user's last word to the first sound of the reply that is not taken back. The project's server ran its 4-bit
weights with vLLM 0.30.0 on the same A40.

### Questions with one right answer

130 questions of [Big Bench Audio](https://huggingface.co/datasets/ArtificialAnalysis/big_bench_audio), the ones on which
the project publishes its results: logic puzzles read aloud, 5 to 58 s long, each with one right answer. A script compares
the conclusion of the reply with it; no other model judges. *Heard to the end* is when a listener has heard the whole reply,
from the last word of the question.

| Server | At once | Questions | Right | First sound, median and 90% | Heard to the end, median |
|---|---:|---:|---:|---:|---:|
| A40, `ggml_cuda` | 1 | 40 | 39 | 1.08 s, 1.08 s | 14.0 s |
| the same with Q8_0 | 1 | 40 | 39 | 1.08 s, 1.08 s | 19.4 s |
| A40, the project's server | 1 | 40 | 39 | 1.83 s, 2.28 s | 19.2 s |
| A40, `ggml_cuda` | 4 | 130 | 127 | 1.19 s, 1.88 s | 24.0 s |
| A40, the project's server | 4 | 130 | 125 | 2.84 s, 4.77 s | 26.3 s |
| M5 Pro, `ggml_metal` | 1 | 16 | 16 | 1.08 s, 1.31 s | 28.2 s |

A conclusion waits for the thought behind it, and the reply is silent for that long once it has said its first sentences:
for 0.5 s in the median question on the A40 with one conversation, for 8.6 s with four, and for 8.1 s on the Mac. The
project's server gives the thought 3 s. With that rule the answers that TensorSharp drew from the whole thought were right in
59 of 59 questions, and those from an unfinished one in 33 of 37. The project's server also said its conclusion a second time in
37 of the 130 replies.

### Functions

74 spoken questions in Chinese and English to a session with eight functions; 60 of them need one, 14 do not. Times are
medians on the A40, from the user's last word.

| Server | Right calls | Needless calls | Answered from the result | Call after | First sound | Answer after | Answer without a call |
|---|---:|---:|---:|---:|---:|---:|---:|
| TensorSharp | 58 of 60 | 0 | 60 of 60 | 1.65 s | 0.54 s | 1.99 s | 0.43 s |
| The project's server | 58 of 60 | 1 | 48 of 60 | 2.75 s | 2.58 s | 4.94 s | 5.16 s |

The project's server says nothing after some calls, such as one that switches a light. On the Mac 57 of the 60 calls were
right and all results were answered; the call came after 2.59 s.

### Voice calls

[Calls with the agent](../voice_calls.md), held from a script with recorded voices in Chinese and English on 31 December
2026: in the Web UI with the A40, and in TensorAgent on the M5 Pro.

| | A40, Web UI | M5 Pro, TensorAgent |
|---|---:|---:|
| First sound of an answer, median and 90% | 0.70 s, 1.04 s | 0.75 s, 1.17 s |
| Sums and dates, answered correctly | 40 of 40 | 20 of 20 |
| How long it thinks about one, median and most | 6 s, 18 s | 15 s, 39 s |
| Longest silence within an answer | 6.2 s | 12.8 s |
| Orders in a test shop, placed through the browser | 2 of 2 | 2 of 2 |

### The end of a turn

What has been said tells little about whether the user has finished: a pause between two sentences sounds much like the end.
At the ends of the 130 questions above the model was at least 90% sure in 128, but it was as sure in 197 of the 566 pauses
within them, in 103 of the questions. A higher threshold would not help: 95% still takes 112 of the pauses for the end, and
misses a fifth of the ends. What tells them apart is how long the silence lasts, so a longer turn has to be silent for longer.
Replayed over these answers, a reply would have been heard too early in 74 of the 130 questions without that wait, and in 17 with it. In
the measured conversations it happened in 2 of 40 and, four at once, in 15 of 130. Such a reply stops as soon as the user goes on,
and the parts become one turn. In the short questions, which hold no such pauses, it never happened.

### The networks, piece by piece

Compared with the project's own networks in PyTorch: the ear on six clips of 3 to 37 s (382 rows), the talker, its code
predictor and the codec on five texts (418 frames of 80 ms) that the project's talker spoke, each frame from the project's
input. The ear's error is the relative one of a row, in the median row and in the worst. The project's own ear, run in BF16
instead of F32, is 1.0% to 2.6% from itself in the median row and up to 88% in the worst.

| Backend | Ear | Talker, first codes alike | Predictor, the 15 other codes alike | Codec, signal over difference |
|---|---:|---:|---:|---:|
| `ggml_metal` (M5 Pro) | 0.05-0.10%, 6% | 99.5% | 100% | 60-61 dB |
| `mlx` (M5 Pro) | 0.14-0.31%, 9% | 99.5% | 100% | 41-43 dB |
| `ggml_cuda` (A40) | 0.05-0.10%, 6% | 99.0% | 99.2% | 52-55 dB |
| `cuda` (A40) | 0.05-0.09%, 5% | 98.8% | 99.3% | 61-66 dB |
| `ggml_vulkan` (A40) | 0.06-0.14%, 4% | 99.5% | 99.8% | 61-66 dB |

The talker runs in Q8_0, to which it is converted while it loads; in its own precision every backend chose the project's first
code in every frame. The codes that differ are near ties.

### The speech

Whisper large-v3-turbo wrote down what was spoken. It disagrees with the text, once numbers and variant characters are
written alike, in:

| Speech | English words | Chinese characters |
|---|---:|---:|
| The talker alone, five texts three times over | 0 of 480 | 3 of 2,448 (0.1%) |
| Replies to short questions, TensorSharp | 5 of 327 (1.5%) | 4 of 766 (0.5%) |
| Replies to short questions, the project's server | 0 of 357 | 22 of 880 (2.5%) |
| Replies to 40 puzzles, TensorSharp | 21 of 1,384 (1.5%) | |
| Replies to 40 puzzles, the project's server | 22 of 1,632 (1.3%) | |

Most of these are not errors of the voice: Whisper writes "time zone" for "timezone", and "Carmelo" for the puzzles' "Carmello".
Most of the project's 22 characters come from one joke.

## Speed

The first sound after short questions (1.3 to 5.3 s; 26 in Chinese, 16 in English), one conversation at a time, and how
fast the model thinks while it speaks:

| Server | Thinker | First sound, Chinese: median, 90% | English: median, 90% | Thoughts, tokens a second |
|---|---|---:|---:|---:|
| A40, `ggml_cuda` | Q4_K_M | 0.54 s, 0.72 s | 0.41 s, 0.68 s | 24 |
| A40, `ggml_cuda` | Q8_0 | 0.54 s, 0.72 s | 0.45 s, 0.68 s | 17 |
| A40, `ggml_vulkan` | Q4_K_M | 0.66 s, 0.77 s | 0.64 s, 0.72 s | 21 |
| A40, `cuda` | Q4_K_M | 0.73 s, 0.82 s | 0.71 s, 0.82 s | 18 |
| A40, the project's server | 4-bit | 0.87 s, 1.06 s | 0.91 s, 1.06 s | |
| M5 Pro, `ggml_metal` | Q4_K_M | 0.60 s, 0.72 s | 0.64 s, 0.68 s | 14 |
| M5 Pro, `mlx` | Q4_K_M | 0.79 s, 0.92 s | 0.83 s, 1.18 s | 11 |

Prefer `ggml_cuda` to `cuda` and `ggml_metal` to `mlx`: they are faster at every step.

On `ggml_vulkan`, set `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`, a switch of ggml's own. The ear and the talker get ready
once the server has opened its port, and a question asked in that time waits for them. On the A40 this took 27 s, nearly
all of it for copying the ear's weights to the card. With the switch it took 2.6 s, and one reply at a time came as fast
as without it. Two at a time need it too: over 150 s they made 44 to 45 tokens a second with it, and without it 35 with
ggml 1.3.0 and 26 with 1.4.0, fast for a while and then slow. The very first start takes longer, because the driver
compiles its shaders then and keeps them for the next start. With ggml 1.4.0 the port opened after 49 s and the voice was
ready 22 s later; the second start took 20 s and 3 s. An NVIDIA card needs none of this on `ggml_cuda`.

## How it runs

The model has no engine of its own:

- The thinker is the same `Qwen35RuntimeModel` that runs the Qwen 3.5, 3.6 and 3.8 models: the graph IR, continuous
  batching, prefix cache and tensor executors that every decoder shares. The ear, the code predictor, the codec and the
  encoder of voices are `NetworkGraph` programs on the same executors, the 4B's, some with other sizes. The picture
  encoder is the `QwenVLVisionTower` of the other Qwen 3.5-family models.
- A reply is a set of ordinary requests that begin with the same conversation: the question about the end of the turn, the
  thought, and one request for each clause, whose prompt holds the thought so far as its reasoning. Prompts with clips
  share a step with each other and with the replies that are being written. The states of the delta-net layers after the
  user's speech and after the thought so far are kept, so a clause reads only what is new.
- After each reply the conversation is read ahead, up to where the user's next turn begins. When that comes, only the
  turn itself is left to read.
- On Apple GPUs a prompt's rows use the INT8 products of the Metal tensor API for this thinker
  (`--prompt-products f16` keeps them in floating point), and the delta-net layers of every Qwen 3.5-family model a
  kernel for whole prompts.
- `SophonSpeaker` speaks the clauses as they come, as for the [4B](sophon-realtime.md#how-it-runs).

Sources: `Qwen35RuntimeModel.Sophon.cs`; `SophonRealtime*.cs`, `SophonThoughts.cs`, `SophonTurns.cs` and
`SophonVoiceEncoder.cs` in `TensorSharp.Models/Models/Sophon/`; `ThoughtfulReply.cs`,
`ChatGenerationPipeline.ThoughtfulReplies.cs`, `VoiceLibrary.cs` and `Realtime/` in `TensorSharp.Chat/`. Tests:
`SophonV2ReplyTests`, `ThoughtfulReplyTests`, `SophonThoughtTests`, `MediaPromptsTogetherTests`, `VoiceLibraryTests` and the
4B's. The probes behind the tables above are in `eng/sophon/`.

## Limits

- **Transcripts** may have numbers as digits, "12" for "twelve", and a foreign word translated: "你好" for a "Hello" within a
  Chinese sentence. Only clear clips of synthetic voices [were measured](#transcripts).
- **Waits for the thought.** A question that takes long to think about makes the reply stand still after its first
  sentence or two ([Speed](#speed)): on a slower device longer, for the thought is written at the speed of the thinker.
- **Long replies.** A spoken reply stops at the end of the sentence in which it passes 2,500 characters, about three minutes
  of English. Its status is then `incomplete`.
- **What is thought about.** The model itself decides that, and now and then it answers a hard question at once or stops to
  think about an easy one ("How many days are there in a year?"). What waits for the thought then, TensorSharp finds by its
  words: digits and "the answer is" in ten languages, but verdicts, days of the week and numbers in words only in English
  and Chinese.
- **The date.** Where the instructions do not tell it, the model may state a wrong one with confidence: it took the day of
  the test for 22 June 2026. The calls of the Web UI and of TensorAgent tell it.
- **No video.** A live conversation takes pictures only, and video in chats was not tested.
- **Voices from recordings** were tested only with quiet recordings of synthetic voices. A reply in such a voice needs
  Sophon-Realtime, v2 or the 4B, as the loaded model: no other model speaks with it.
- **Other languages.** The model answers in German, Spanish, French, Italian, Japanese, Korean, Portuguese and Russian
  too, and the talker has codes for them. They were not tested.
- **One device.** With `--tp` or `--layer-split` the thinker loads, but it does not speak.
