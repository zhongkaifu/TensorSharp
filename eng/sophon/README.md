# Sophon-Realtime validation tools

Tools that compare TensorSharp's Sophon-Realtime models (the 4B-Flash on `Qwen3Model` and v2 29B on `Qwen35RuntimeModel`, both
with `SophonEar`, `SophonSpeaker` and the live conversation) with the project's own code, piece by piece and end to end. Outputs
belong in the ignored `artifacts/sophon/`. The results are in the models' pages: [4B-Flash](../../docs/models/sophon-realtime.md),
[v2 29B](../../docs/models/sophon-realtime-v2.md).

## The reference

The project's code runs in the environment that its `flash/install.sh` makes (torch, transformers, vllm-omni, soundfile,
soxr). The tools find it, and the published files, by three variables:

```bash
export SOPHON_SOURCE=~/src/sophon-realtime         # a checkout of https://github.com/adventists-ai/sophon-realtime
export SOPHON_MODEL=~/models/Sophon-Realtime-4B-Flash        # adventists-ai/Sophon-Realtime-4B-Flash
export SOPHON_EAR=~/models/Sophon-Realtime-4B-Flash-MLX/ear/ear.safetensors
```

For v2, `SOPHON_MODEL` is a download of adventists-ai/Sophon-Realtime-v2-29B (which holds its own code) and `SOPHON_EAR` the ear of
adventists-ai/Sophon-Realtime-v2-29B-MLX; `reference.py ear`, `talker`, `thoughts` and `context` run for it, and `voice` and
`picture` for nothing else.

The clips are the project's examples (`live/cases/*.wav`, `flash/examples/hello_zh.wav`) as 16 kHz mono
(`ffmpeg -i X.wav -ar 16000 -ac 1 clips/X.wav`). A name that begins with `en_` is English, any other Chinese.

- `reference.py ear|talker|conversations|context|turns` writes what the project's networks compute: the ear's rows, the
  talker's greedy replies with every hidden row, whole conversations and the thinker's answers to them, and whether the user has
  finished speaking. All but `turns` run without its server. The codec's rotary table is a buffer that no file holds, and
  `from_pretrained` leaves it unset; the script sets it, since the samples are wrong without it.
- `reference.py thoughts` makes conversations for `context` of what v2's own server thought and said (`spoken-questions.py
  --reference`), so that the thinker is scored on both of its jobs.
- `reference.py voice OUT_DIR WAV...` writes the features of each recording and the vector that the project's encoder takes from
  its first 12 seconds. The encoder is the same in both releases; the script takes it, and its code, from v2's.
- `reference.py picture OUT_DIR IMAGE...` writes each picture as the processor of v2 prepares it, and the rows of the picture
  encoder in Hugging Face's transformers (`qwen3_5`).
- `http-replies.py URL OUT_DIR WAV... --reference` keeps the replies of its server (`flash/start.sh`): `greedy.json` and the
  speech.

## Piece by piece

`SophonProbe` (`dotnet build eng/sophon/SophonProbe -c Release`) runs TensorSharp's side on any backend; its header lists
every mode's arguments.

| Mode | Compared with | What it tells |
|---|---|---|
| `ear` | `reference.py ear`, by `compare-ear.py` | the relative error of the rows the thinker takes, the encode's times |
| `codec` | `reference.py talker` | the samples' signal over difference, at once and N frames a call |
| `predictor` | `reference.py talker` | how many of a frame's 15 codes are the project's, the logits' largest difference |
| `talker` | `reference.py talker` | the hidden rows' cosine and the logits' difference, teacher forced, N replies a step |
| `speak` | `reference.py talker` | whole texts spoken: codes, samples, time to the first samples, speed |
| `turns` | `reference.py turns` | how many turn decisions differ at each threshold a conversation uses |
| `context` | `reference.py context` | how likely the project's own answer is, token by token (`--force`), and how often the likeliest token is its |
| `hear` | | a model that writes down what it hears (LFM3-Omni, Sophon-Realtime v2): the language and the words found in each clip. With `--every SECONDS` as a live conversation has it: again and again while the clip goes on, with the words that were told before its end, beside those of the whole clip |
| `voice` | `reference.py voice` | the signal over the difference of the features and of the vector of each recording's voice, the times |
| `picture` | `reference.py picture` | the same of the prepared pixels and of the rows of each picture that v2 sees |

```bash
python reference.py ear artifacts/sophon/ref clips/*.wav
dotnet SophonProbe.dll ear ear.safetensors ggml_metal artifacts/sophon/ear clips/*.wav
python compare-ear.py artifacts/sophon/ref artifacts/sophon/ear
```

`voice` and `picture` look for the reference in the folder they write to, so give both sides the same one. They need the parts
beside the ear: the talker's file, or `visual.safetensors`.

```bash
python reference.py voice artifacts/sophon/voice recordings/*.wav
dotnet SophonProbe.dll voice ear.safetensors ggml_metal artifacts/sophon/voice recordings/*.wav
python reference.py picture artifacts/sophon/picture pictures/*.png
dotnet SophonProbe.dll picture ear.safetensors ggml_metal artifacts/sophon/picture pictures/*.png
```

## End to end

- `spoken-questions.py URL OUT_DIR CLIP...` asks a realtime server spoken questions as a client with a microphone does, each in a
  conversation of its own, and keeps the replies with their times: the first sound after the last word, for how long a player stood
  still, how many replies were begun, what was heard of a wrong one. `--set DIR` asks the questions of Big Bench Audio (a folder with
  its `metadata.jsonl`), `--par 4` four at once, `--reference` speaks the protocol of v2's own gateway. `--tools function-questions.json`
  gives the model eight functions and asks 74 questions, 60 of which need them.
- `score-answers.py puzzles|functions replies.jsonl` scores what it kept, by rules and without a judge model: which of the Big Bench
  Audio answers are right, or whether the right functions were called with the right arguments and their results told.
- `http-replies.py URL OUT_DIR WAV... --against REF/greedy.json --think` asks TensorSharp.Server the same questions: the texts
  and the prompts' token counts against the project's, the times to the first text and the first audio, and the speech. The
  server must let a request choose its sampling: a preset wants `--sampling-precedence request`. `--think` leaves out the
  empty think block, as the project's chat endpoint does.
- `duplex-client.py URL OUT.json CLIP_DIR CLIP...` holds a live conversation over `/v1/realtime` in real time, 20 ms of
  microphone at a time, and cuts a reply off where the script says so; with `--reference` over the project's own protocol,
  with `--tools function-questions.json` in a session with functions.
  `duplex-times.py OUT.json...` gives the time from the user's last word to each reply's first audio, and whether a player would
  have run dry. Run several clients at once for several conversations.
- `speech-silences.py URL OUT_DIR` speaks short texts and measures the silence at their ends (the talker's own habit of going
  on without a word, which `SophonSpeaker` ends).
- Whether the speech says what the text says: `eng/lfm3/speech-whisper.py` on the `manifest.tsv` that `http-replies.py`,
  `speech-silences.py`, `SophonProbe speak --out` and `MeaiRealtimeProbe` write.
- `eng/validation/MeaiRealtimeProbe` holds the same conversations through Microsoft.Extensions.AI's `IRealtimeClient`, with
  LFM3-Omni or Sophon-Realtime.
