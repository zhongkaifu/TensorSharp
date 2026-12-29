# Sophon-Realtime validation tools

Tools that compare TensorSharp's Sophon-Realtime (`Qwen3Model` with `SophonEar`, `SophonSpeaker` and the live conversation)
with the project's own code, piece by piece and end to end. Outputs belong in the ignored `artifacts/sophon/`. The results are
in [the model's page](../../docs/models/sophon-realtime.md).

## The reference

The project's code runs in the environment that its `flash/install.sh` makes (torch, transformers, vllm-omni, soundfile,
soxr). The tools find it, and the published files, by three variables:

```bash
export SOPHON_SOURCE=~/src/sophon-realtime         # a checkout of https://github.com/adventists-ai/sophon-realtime
export SOPHON_MODEL=~/models/Sophon-Realtime-4B-Flash        # adventists-ai/Sophon-Realtime-4B-Flash
export SOPHON_EAR=~/models/Sophon-Realtime-4B-Flash-MLX/ear/ear.safetensors
```

The clips are the project's examples (`live/cases/*.wav`, `flash/examples/hello_zh.wav`) as 16 kHz mono
(`ffmpeg -i X.wav -ar 16000 -ac 1 clips/X.wav`). A name that begins with `en_` is English, any other Chinese.

- `reference.py ear|talker|conversations|context|turns` writes what the project's networks compute: the ear's rows, the
  talker's greedy replies with every hidden row, whole conversations and the thinker's answers to them, and whether the user has
  finished speaking. All but `turns` run without its server. The codec's rotary table is a buffer that no file holds, and
  `from_pretrained` leaves it unset; the script sets it, since the samples are wrong without it.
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
| `context` | `reference.py context` | how likely the project's own answer is, token by token (`--force`) |
| `hear` | | a model that writes down what it hears (LFM3-Omni): the language and the words found in each clip |

```bash
python reference.py ear artifacts/sophon/ref clips/*.wav
dotnet SophonProbe.dll ear ear.safetensors ggml_metal artifacts/sophon/ear clips/*.wav
python compare-ear.py artifacts/sophon/ref artifacts/sophon/ear
```

## End to end

- `http-replies.py URL OUT_DIR WAV... --against REF/greedy.json --think` asks TensorSharp.Server the same questions: the texts
  and the prompts' token counts against the project's, the times to the first text and the first audio, and the speech. The
  server must let a request choose its sampling: a preset wants `--sampling-precedence request`. `--think` leaves out the
  empty think block, as the project's chat endpoint does.
- `duplex-client.py URL OUT.json CLIP_DIR CLIP...` holds a live conversation over `/v1/realtime` in real time, 20 ms of
  microphone at a time, and cuts a reply off where the script says so; with `--reference` over the project's own protocol.
  `duplex-times.py OUT.json...` gives the time from the user's last word to each reply's first audio, and whether a player would
  have run dry. Run several clients at once for several conversations.
- `speech-silences.py URL OUT_DIR` speaks short texts and measures the silence at their ends (the talker's own habit of going
  on without a word, which `SophonSpeaker` ends).
- Whether the speech says what the text says: `eng/lfm3/speech-whisper.py` on the `manifest.tsv` that `http-replies.py`,
  `speech-silences.py`, `SophonProbe speak --out` and `MeaiRealtimeProbe` write.
- `eng/validation/MeaiRealtimeProbe` holds the same conversations through Microsoft.Extensions.AI's `IRealtimeClient`, with
  LFM3-Omni or Sophon-Realtime.
