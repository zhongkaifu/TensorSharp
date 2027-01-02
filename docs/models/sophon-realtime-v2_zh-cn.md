# Sophon-Realtime v2 29B（`qwen35`）

[← 返回模型索引](README_zh-cn.md) | [English](sophon-realtime-v2.md)

Adventists AI 的 Sophon-Realtime v2 29B 用语音进行对话。它直接听用户的声音，不先转写成文字；从听到的内容判断用户是否已经说完，并且立刻
开口：一边说，一边思考问题。用户随时可以打断它。它还能看[图片](#图片)，写下[用户说的话](#转写)，并用自己的音色或
[由录音制作的音色](#用录音制作音色)说话。它的小型号 [Sophon-Realtime-4B-Flash](sophon-realtime_zh-cn.md) 不经思考直接回答。

它由四部分组成，在同一块设备上一起运行：

- **thinker**：DuplexJev-27B，微调过的 Qwen3.8-27B，负责写回复，也负责回复背后的思考。作为模型加载的 GGUF 就是它；
- **ear**：Qwen3-ASR 的音频编码器加一个投影器，把语音变成 thinker 的输入行。`--mmproj` 指定的就是它；
- **图片编码器**：Qwen 3.5 的视觉编码器，把图片变成输入行。TensorSharp 会在 ear 旁边找到它；
- **talker**：Sophon-TTS-Flash，微调过的 Qwen3-TTS 解码器，带编码预测器（code predictor）与编解码器（codec），把文本说出来。
  TensorSharp 也会在 ear 旁边找到它。从录音中提取音色的编码器也在它的文件里。

| 属性 | 值 |
|---|---|
| GGUF 架构 | `qwen35`（thinker） |
| 模型类 | 共享解码运行时上的 [`Qwen35RuntimeModel`](../../TensorSharp.Models/Models/Qwen35/Runtime/Qwen35RuntimeModel.Sophon.cs)；ear、talker、编码预测器与编解码器和 4B 一样，位于 [`TensorSharp.Models/Models/Sophon/`](../../TensorSharp.Models/Models/Sophon/) |
| 输入 | 文本；[图片](#图片)；语音：在 `/v1/realtime` 上为实时流，在其他路由上为 WAV、MP3 或 Ogg Vorbis 片段 |
| 输出 | 文本；24 kHz 语音 |
| 语言 | 用听到的语言回答；已测试中文与英文（见[限制](#限制)） |
| 音色 | `chelsie`，以及[由录音制作的音色](#用录音制作音色) |
| 实时对话 | [`/v1/realtime`](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime)，即 WebSocket 上的 OpenAI Realtime 协议 |
| 转写 | 在 `/v1/realtime` 上，客户端要求时提供[用户说的话](#转写) |
| 思考 | 实时对话中边说边想；其他情况为 `<think>`，不请求则关闭 |
| 工具调用 | 支持，实时对话中也可用 |
| 推测解码 | n-gram 草稿。文件的元数据声明了一个 MTP 块，但文件里并没有它 |
| 现成配置 | [`config/sophon-realtime-v2-29b.json`](../../config/sophon-realtime-v2-29b.json)（thinker 为 Q8_0）、[`config/sophon-realtime-v2-29b-q4.json`](../../config/sophon-realtime-v2-29b-q4.json)（Q4_K_M） |
| TensorAgent | `sophon-realtime-v2-29b-q4km`（实验性，48 GB 档） |
| 许可证 | 权重与代码均为 Apache-2.0 |

## 运行

配置在首次运行时下载固定版本的文件，并核对 SHA-256：thinker 为 Q8_0 时 34.8 GB，为 Q4_K_M 时 23.0 GB。

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-v2-29b-q4.json
```

服务随即提供与 [4B](sophon-realtime_zh-cn.md#运行) 相同的功能：`ws://localhost:5000/v1/realtime` 上的实时对话（OpenAI 的 SDK 与
Microsoft.Extensions.AI 的 `IRealtimeClient` 无需改动即可连接）、`/v1/audio/speech` 上的语音合成，以及 `/v1/chat/completions`、
`/v1/responses` 与 Web UI（**Speak replies**）中的语音提问和语音回复。

从文件读入一个问题，把回答写入另一个文件：

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/sophon-realtime-v2-29b-q4.json --audio question.wav --speech-out reply.wav
```

在 Web UI、TensorAgent 与 CLI 的聊天中，它与其他模型一样有技能与工具，前面只加一句话，说明它是 Sophon：没有这句话时，它说自己是通义千问。
[4B](sophon-realtime_zh-cn.md#运行) 在这些地方用原项目的系统提示代替技能与工具；而在那个提示下，v2 被要求运行程序时编造了程序的输出。
那个提示用于实时对话、HTTP 与 `--speech-out` 的语音回复，以及宿主没有任何技能与工具可提供的聊天。你自己的系统提示（`--system`）会替换这两者。

配置没有指定后端：Mac 上使用 `ggml_metal`，有 NVIDIA GPU 的机器上使用 `ggml_cuda`。

## 文件

| 部分 | 文件 | 大小 | 来源 |
|---|---|---:|---|
| Thinker，Q8_0 | `DuplexJev-27B-Q8_0.gguf` | 28.60 GB | [adventists-ai/Sophon-Realtime-v2-29B-GGUF](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF) |
| Thinker，Q4_K_M | `DuplexJev-27B-Q4_K_M.gguf` | 16.74 GB | 同上 |
| Ear | `ear/ear.safetensors` | 0.78 GB | [adventists-ai/Sophon-Realtime-v2-29B-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-MLX) |
| 图片编码器 | `vision/visual.safetensors` | 0.92 GB | [adventists-ai/Sophon-Realtime-v2-29B](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B) |
| Talker | `talker/model.safetensors` | 3.86 GB | 同上 |
| 编解码器 | `talker/speech_tokenizer/model.safetensors` | 0.68 GB | 同上 |
| Talker 的词表 | `talker/vocab.json`、`talker/merges.txt` | 4.4 MB | 同上 |

这些文件按发布时的原样读取，不做任何转换。可以保留上面的文件夹，也可以把所有文件放在同一个文件夹里，命名为 `ear.safetensors`、
`visual.safetensors`、`talker.safetensors`、`speech_tokenizer.safetensors`、`talker_vocab.json` 与 `talker_merges.txt`（配置就是
这样做的）。只有 ear 时，模型能听、能写，日志会说明语音缺了哪个文件。没有图片编码器时，它会拒绝图片，其他功能照常。

**选哪个 thinker。** 先用 Q4_K_M。它答对的问题与 Q8_0 一样多（见[下文](#有唯一答案的问题)），思考速度快四成以上，因此回复等待结论的时间更短。Q8_0 更接近
原始权重：在 66 段语音对话的 10,685 个位置上，它最可能的
下一个词有 98.9% 与 BF16 权重相同，Q4_K_M 为 95.7%。

**内存。** 所有部分都在一块设备上运行。在 A40 上，Q4_K_M 的配置加载后占 23.8 GiB 显存，四个对话同时进行时最多 30.0 GiB；Q8_0 的配置分别为
36.1 GiB 与 42.0 GiB。前缀缓存保留的内容在需要内存时会让出来。只有 23.0 GiB 可用时（相当于一块 24 GB 的显卡），Q4_K_M 加载后会占满它：
单个对话回答得一样快；四个对话同时进行时，逻辑题回答的第一声从 1.1 秒变为 1.5 秒（中位数）。在 Mac 上，
Q4_K_M 的配置在四个对话同时进行时最多用了 25.4 GiB。测试用的是 48 GB 的 Mac，更小的没有测试。
`--kv-cache-dtype q4_0` 或 `q8_0` 可以缩小 thinker 的缓存；要求 q4_0 时 talker 仍用 f16，因为用 q4_0 时它会把字拖得很长。

## 一次实时对话

客户端打开 `/v1/realtime`，不间断地发送麦克风的声音（包括静音），并播放收到的声音。除下面特别说明之外，规则与原项目自己的服务一致。

- **边想边说。** 回复的第一个分句立刻开始写，talker 在它写出的同时就把它说出来。随后在同一段对话里问模型：用户要的是需要推算的东西（算术、日期、逻辑题
  等），还是只要讲给他听？模型用一个 token 回答。只需要讲的内容会一口气说完，不论多长。需要推算时，才有一个请求思考用户的问题，最多 1,600 个 token。它既听这一轮
  的声音，也读模型自己写下的文字。在对话之外用 130 道语音逻辑题试验时，这样思考短了三分之一，答对的从 121 道增加到 127 道。之后的每个分句，
  都在用户快要没有声音可听时才写，依据是到那时为止的思考；思考一旦完成，其余部分一次写完。答案、判断或数字不会在思考结束之前说出来：回复先说几个字
  争取时间，例如“让我……”，然后等待；用户 5 秒没有听到声音时，会告诉用户它还在想，说过三次之后改为每隔 10 秒说一次。只有当思考又继续了 400 个 token 或 30 秒仍未结束时，它才依据未完
  成的思考下结论。原项目的服务每一轮都思考，但只等 3 秒，在这里[太短](#有唯一答案的问题)。
- **一轮何时结束。** 用户停下来时，会在对话之中询问模型：用户说完了没有。停顿 0.2 秒时询问第一次，之后在 0.6、0.9、1.2、1.5 和 2.0 秒各问
  一次，所需的概率逐次降低（从 95% 到 15%）。用户说得长时，回复还会多等一会儿，用户每说一秒多等 0.15 秒，总共不超过 1.1 秒：听完一整句话的
  人，无法从这句话本身知道后面还有一句。如果用户在一次被当作结束的停顿之后又接着说，下一次停顿就必须更长。这些数值是 TensorSharp
  自己的（[原因](#一轮的结束)）。
- **提前准备回复。** 停顿 0.1 秒后就开始生成回复和思考，但在确定这一轮已经结束之前不发出。如果用户在结束后 2 秒内又接着说，两者都会被
  丢弃，前后两部分合成一轮。
- **声音不中断。** 在 Mac 上，写出回复的一个 token 再把它说出来，所需的时间和听它的时间差不多：在 M5 Pro 上是 61 和 24 毫秒，对应 80 毫秒的声音。因此文字还在写的时候，
  声音几乎没有富余。一段话的文字到齐之后，它不用再等什么，就能说在播放前面，所以在这种设备上它按分句来说。后面的字需要等待时，例如数字还没有写完，或者正在
  问模型一个问题，声音会先把前面的字说完整：两个词之间的短暂停顿听起来很自然，一个字中间断开则不然。A40 这样跟得上的设备，仍然一次说较长的一段。
- **打断模型。** 一听到用户说话，回复就停止，对话中只保留用户已经听到的部分。简短的“嗯嗯”不算打断：模型能认出它，并接着说下去。
- **函数。** 会话中有函数时，模型不经思考，直接回答或调用。原项目的服务在调用之前先思考，[调用却没有因此更准](#函数)。对需要思考的
  问题，模型另有一个函数，客户端不用声明，也看不到它：模型调用它，或者只说自己要算一算时，回复就转为边想边说。两者都没有、但第一句话里就有数字，或者讲了很久的回复，也会像上面那样问模型一次，需要推算的话同样转为边想边说。
  较短的回复没有调用函数就结束时，会用同样的方式问模型：它是不是只预告了要讲的内容（例如故事或说明），却还没有讲？如果是，回复就接着讲下去。在一轮的第一次调用之前，
  模型会用用户的语言说一句“好的，稍等。”，以免用户在调用期间什么也听不到。客户端发送结果和一个 `response.create`，与 OpenAI 的模型相同。
- **只要文字。** 使用 `output_modalities: ["text"]` 时，没有人在等第一个声音，因此模型先想完再写回复。
- **语言。** 模型用听到的语言回答。会话中指明的语言（`audio.input.transcription.language` 或 `audio.output.language`）决定 talker 的语言。
  客户端自己的指令可能让模型只用指令所用的语言；设为 `audio.output.language: "auto"` 后，它仍然跟着用户换语言。
- **指令**（`instructions`）会替换回复所用的原项目系统提示。与原项目的服务一样，负责思考的请求在对话之前有关于 Sophon 的事实，其后是客户端的
  `reasoning.instructions`；没有它时，则是 `instructions`。`reasoning.instructions` 里应当写回答可能用到的内容，例如日期或用户的名字，不要写
  说话的规则。
- **时间。** 指令只能说明会话是什么时候开始的。如果会话给出用户时钟上的时间（`"user_time": "2026-12-31T17:05:00+09:00"`），那么距上次告知每满
  一分钟，模型就会在用户说的话旁边读到当时的时间，形如“(17:12)”。请在指令里说明它的含义。
- **历史。** 模型能看到最近 8 轮或 2 分钟的语音（`truncation: auto`）。

实时回复不做采样：除非客户端设置了 `temperature`，模型总是取最可能的下一个词。文字聊天使用配置中的采样参数，即 thinker 自己的模型卡所要求的
参数。

## 图片

ear 旁边有图片编码器时，模型就能看图。所有聊天 API、Web UI、TensorAgent 以及 CLI 的 `--image` 都可以给它图片，方法与
[其他能看图的模型](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#chat-completions--图片多模态openai-格式)相同。同一段对话里可以既有
图片又有语音。在 `/v1/realtime` 上，图片是用户消息的一部分，以 data URL 发送：

```json
{"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
  {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."}]}}
```

图片一到，模型就开始读。不带文字的图片属于用户接下来说的话，因此客户端可以先发送图片，再让用户用语音提问。哪些图片会被拒绝，见
[API 示例](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime)。

在一块 NVIDIA A40 上，关于图片的 12 个问题和之后关于同样图片的 3 个问题，模型全部答对。在带图片的实时对话中，所有回答都正确。启动后的第一张
图片要等编码器第一次运行，第一声在 1.96 秒后出现；之后的图片为 0.19 到 0.39 秒。编码器输出的行（包括图片的缩放）与 Hugging Face 的实现相差很小：信号与差异之比
在 A40 上为 53 到 61 dB，在 M5 Pro 上，`ggml_metal` 为 58 到 64 dB，`mlx` 为 54 到 60 dB。（JPEG 照片为 36 dB：两者读取这种文件的方式略有不同。）

## 转写

客户端要显示用户说的话时，在会话中提出要求：

```json
{"type": "session.update", "session": {"type": "realtime", "audio": {"input": {"transcription": {}}}}}
```

模型会写下用户说的每一轮话，以 `conversation.item.input_audio_transcription.delta` 和 `.completed` 发送。用户还在说话时，前面的字就会到：
模型反复写下目前为止说的内容，把不会再变的部分发出去。回复不等待其余的字：它们在回复的头几秒里到达，时机是声音已经比播放超前一点的时候，最迟在第一声之后 5 秒。
然后在声音有富余的时候，模型把整轮话重新写一遍，结果在 `.completed` 中，请用它替换之前的 `delta`。146 段录音中有 23 段因此得到更正：8 段只是标点或大小写，8 段是
数字的写法，7 段是字词。

用户说什么语言，就写成什么语言。用 macOS 的语音朗读的 115 段录音测量，没有噪声，设备为 Mac（`ggml_metal`，Q4_K_M）：中文有 0.5% 的字写错，
英文有 3.0% 的词与原文不同，全部是数字：大多只是写成了阿拉伯数字（“ten” 写成 “10”），有一处数值写错了（“ten thousand” 写成 “1000”）。
每段约需 0.7 秒。另有八种语言的 18 段录音，没有统计其中的错误；真实的麦克风和有噪声的房间没有测量过。要不要转写，回复都一样快开始，
第一声约 0.6 秒（[短问题](#速度)的中位数）。

## 用录音制作音色

模型用 `chelsie` 的音色说话，也可以用由录音制作的音色。录音需要 3 到 12 秒，只有一个人说话，吐字清楚，环境安静。**只能使用你自己的声音，
或者声音的主人已经同意你使用的声音。**

在 Web UI 与 TensorAgent 中，点击 **Speak replies** 旁边的 **＋ My voice**（TensorAgent 的中文界面为 **＋ 我的声音**）。在对话框里可以录音，也可以选择文件。之后朗读回复和通话都使用这个音色。通过 HTTP：

```bash
curl http://localhost:5000/v1/audio/voices -F name=Anna -F consent=true -F audio_sample=@anna.wav
curl http://localhost:5000/v1/audio/speech -H "content-type: application/json" \
  -d '{"model":"DuplexJev-27B-Q4_K_M","input":"Good morning!","voice":"Anna"}' -o morning.wav
```

`consent=true` 是你的声明：这是你自己的声音，或者声音的主人已经同意。之后，凡是选择音色的地方都可以使用这个名称：`/v1/audio/speech`、HTTP 与
页面中的语音回复，以及 `/v1/realtime` 的 `audio.output.voice`。录音不会保留。保留的只是 talker 说话时使用的一组数值，位于
`~/.tensorsharp/voices.json`；TensorAgent 在自己的数据文件夹里另有一个文件。[4B](sophon-realtime_zh-cn.md) 使用同样的音色，CLI 则没有这些音色。
各个路由及其规则见 [API 示例](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#用录音制作音色v1audiovoices)。

在 A40 上测量，只用了合成语音的录音：制作一个音色需要 0.12 到 0.16 秒；用这个音色请求 `/v1/audio/speech`，第一个字节在 0.7 到 0.9 秒后到达。
说出的声音与录音相似，但不相同：与录音说话人的余弦相似度为 0.58，与其他说话人为 0.44；在 83% 的片段中，最接近的就是正确的说话人。Whisper
large-v3-turbo 听写的 790 个词中有 20 个与文本不同（2.5%）。3 秒的录音与 12 秒的一样好。与原项目自己的代码相比，编码器输出的信号与差异之比在
`cuda`、`cpu` 与 `ggml_cpu` 上为 125 到 133 dB，在 `ggml_cuda`、`ggml_vulkan` 与 `ggml_metal` 上为 70 到 79 dB，在 `mlx` 上为 56 到 59 dB。

## 质量

测量于 2026 年 12 月 30 日，设备为一台 M5 Pro、48 GB 的 Mac（`ggml_metal`）和一块 48 GB 的 NVIDIA A40（`ggml_cuda`）；除非另有说明，
thinker 为 Q4_K_M。同一个客户端把同样的录音以说话的速度、通过本机连接播放给 TensorSharp 和原项目自己的服务。*第一声*指从用户的最后一个字到
回复的第一个声音（且之后没有被收回）的时间。原项目的服务在同一块 A40 上用 vLLM 0.30.0 运行它的 4-bit 权重。

### 有唯一答案的问题

[Big Bench Audio](https://huggingface.co/datasets/ArtificialAnalysis/big_bench_audio) 的 130 个问题，也是原项目公布成绩所用的那些：朗读出来的
逻辑题，每题 5 到 58 秒，都有唯一的正确答案。用脚本比较回复的结论与答案，不用其他模型评判。*听完*指用户说完最后一个字之后，多久听完整个回复。

| 服务 | 同时进行 | 问题 | 答对 | 第一声，中位数与 90% | 听完，中位数 |
|---|---:|---:|---:|---:|---:|
| A40，`ggml_cuda` | 1 | 40 | 39 | 1.08 秒，1.08 秒 | 14.0 秒 |
| 同上，Q8_0 | 1 | 40 | 39 | 1.08 秒，1.08 秒 | 19.4 秒 |
| A40，原项目的服务 | 1 | 40 | 39 | 1.83 秒，2.28 秒 | 19.2 秒 |
| A40，`ggml_cuda` | 4 | 130 | 127 | 1.19 秒，1.88 秒 | 24.0 秒 |
| A40，原项目的服务 | 4 | 130 | 125 | 2.84 秒，4.77 秒 | 26.3 秒 |
| M5 Pro，`ggml_metal` | 1 | 16 | 16 | 1.08 秒，1.31 秒 | 28.2 秒 |

结论要等背后的思考完成，因此回复说完开头几句之后会安静下来。安静的时间（各题的中位数）：A40 上一个对话时 0.5 秒，四个对话时 8.6 秒，Mac 上
8.1 秒。原项目的服务只给思考 3 秒。TensorSharp 采用这条规则时，依据完整思考得出的答案 59 题全对，依据未完成的思考得出的答案 37 题中对了 33 题。
原项目的服务还在 130 个回复中的 37 个里把结论说了两遍。

### 函数

对一个有八个函数的会话提出 74 个中文与英文语音问题，其中 60 个需要调用函数，14 个不需要。时间为 A40 上的中位数，从用户的最后一个字算起。

| 服务 | 调用正确 | 多余的调用 | 依据结果回答 | 发出调用 | 第一声 | 说出答案 | 无需调用时的答案 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TensorSharp | 60 中的 58 | 0 | 60 中的 60 | 1.65 秒 | 0.54 秒 | 1.99 秒 | 0.43 秒 |
| 原项目的服务 | 60 中的 58 | 1 | 60 中的 48 | 2.75 秒 | 2.58 秒 | 4.94 秒 | 5.16 秒 |

原项目的服务在某些调用之后什么也不说，例如开关灯。在 Mac 上，60 个调用中 57 个正确，所有结果都得到了回答；调用在 2.59 秒后发出。

### 语音通话

[与智能体的通话](../voice_calls_zh-cn.md)，于 2026 年 12 月 31 日按脚本用中文和英文录音进行：A40 上用 Web UI，M5 Pro 上用 TensorAgent。

| | A40，Web UI | M5 Pro，TensorAgent |
|---|---:|---:|
| 回答的第一声，中位数与 90% | 0.70 秒，1.04 秒 | 0.75 秒，1.17 秒 |
| 算术题和日期题答对 | 40 中的 40 | 20 中的 20 |
| 每题思考时间，中位数与最长 | 6 秒，18 秒 | 15 秒，39 秒 |
| 回答中途最长的静音 | 6.2 秒 | 12.8 秒 |
| 通过浏览器在测试商店下单 | 2 中的 2 | 2 中的 2 |

### 一轮的结束

从已经说出的内容很难判断用户是否说完：两句话之间的停顿听起来很像结束。在上面 130 个问题的结尾，模型有 128 次至少有 90% 的把握；但在问题中间的
566 次停顿里，它也有 197 次同样有把握，涉及 103 个问题。提高阈值没有用：95% 仍会把 112 次停顿当作结束，同时漏掉五分之一的真正结束。能区分两者的
是静音持续多久，所以说得越长，需要的静音也越长。按这些判断重新推演：不等待时，130 个问题中有 74 个会过早听到回复；等待时为 17 个。实际测量的对话
中，40 个里有 2 个，四个对话同时进行时 130 个里有 15 个。用户接着说时，这样的回复会立即停下，前后两部分合成一轮。短问题中没有这样的停顿，也从没有
发生过。

### 逐个网络的对照

与原项目自己的网络（PyTorch）对照：ear 用六段 3 到 37 秒的录音（382 行）；talker、它的编码预测器与编解码器用原项目的 talker 说出的五段文本（418 个
80 ms 的帧），每一帧都使用原项目的输入。ear 的误差为一行的相对误差，分别取中位数的行与最差的行。
作为参照，原项目自己的 ear 用 BF16 代替 F32 运行时，与它自己的差异在中位数的行为 1.0% 到 2.6%，最差的行达 88%。

| 后端 | Ear | Talker，首个编码相同 | 预测器，其余 15 个编码相同 | 编解码器，信号与差异之比 |
|---|---:|---:|---:|---:|
| `ggml_metal`（M5 Pro） | 0.05-0.10%，6% | 99.5% | 100% | 60-61 dB |
| `mlx`（M5 Pro） | 0.14-0.31%，9% | 99.5% | 100% | 41-43 dB |
| `ggml_cuda`（A40） | 0.05-0.10%，6% | 99.0% | 99.2% | 52-55 dB |
| `cuda`（A40） | 0.05-0.09%，5% | 98.8% | 99.3% | 61-66 dB |
| `ggml_vulkan`（A40） | 0.06-0.14%，4% | 99.5% | 99.8% | 61-66 dB |

talker 以 Q8_0 运行，加载时转换；使用它自己的精度时，每个后端在每一帧都选出与原项目相同的首个编码。不同的编码都出现在几乎同样可能的选项之间。

### 语音

让 Whisper large-v3-turbo 把说出的内容写下来。统一数字与异体字的写法之后，与文本不一致的有：

| 语音 | 英文单词 | 汉字 |
|---|---:|---:|
| 单独运行 talker，五段文本各三遍 | 480 中的 0 | 2,448 中的 3（0.1%） |
| 短问题的回复，TensorSharp | 327 中的 5（1.5%） | 766 中的 4（0.5%） |
| 短问题的回复，原项目的服务 | 357 中的 0 | 880 中的 22（2.5%） |
| 40 道逻辑题的回复，TensorSharp | 1,384 中的 21（1.5%） | |
| 40 道逻辑题的回复，原项目的服务 | 1,632 中的 22（1.3%） | |

其中大多不是发音的错误：Whisper 把 “timezone” 写成 “time zone”，把题目里的人名 “Carmello” 写成 “Carmelo”。原项目的 22 个字大多来自
同一个笑话。

## 速度

短问题（1.3 到 5.3 秒；中文 26 个，英文 16 个）之后的第一声，每次一个对话，以及模型边说边想时思考的速度：

| 服务 | Thinker | 第一声，中文：中位数，90% | 英文：中位数，90% | 思考，每秒 token 数 |
|---|---|---:|---:|---:|
| A40，`ggml_cuda` | Q4_K_M | 0.54 秒，0.72 秒 | 0.41 秒，0.68 秒 | 24 |
| A40，`ggml_cuda` | Q8_0 | 0.54 秒，0.72 秒 | 0.45 秒，0.68 秒 | 17 |
| A40，`ggml_vulkan` | Q4_K_M | 0.66 秒，0.77 秒 | 0.64 秒，0.72 秒 | 21 |
| A40，`cuda` | Q4_K_M | 0.73 秒，0.82 秒 | 0.71 秒，0.82 秒 | 18 |
| A40，原项目的服务 | 4-bit | 0.87 秒，1.06 秒 | 0.91 秒，1.06 秒 | |
| M5 Pro，`ggml_metal` | Q4_K_M | 0.60 秒，0.72 秒 | 0.64 秒，0.68 秒 | 14 |
| M5 Pro，`mlx` | Q4_K_M | 0.79 秒，0.92 秒 | 0.83 秒，1.18 秒 | 11 |

优先使用 `ggml_cuda` 而不是 `cuda`，优先使用 `ggml_metal` 而不是 `mlx`：它们的每一步都更快。

在 `ggml_vulkan` 上，请设置 ggml 自带的开关 `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`。ear 和 talker 在服务打开端口之后才做好准备，
这段时间里提出的问题要等它们。在 A40 上这需要 27 秒，几乎全部用来把 ear 的权重拷贝到显卡。打开这个开关后只需 2.6 秒，之后一次
一个回复时与不打开同样快。同时有两个回复时也需要它：在 150 秒里，打开时每秒 44 到 45 个 token；不打开时 ggml 1.3.0 为 35 个，1.4.0 为
26 个，而且时快时慢。第一次启动更慢，因为驱动要编译着色器，编译结果会留给以后的启动。用 ggml 1.4.0 时，端口在 49 秒后打开，再过
22 秒声音才准备好；第二次启动分别只需 20 秒和 3 秒。NVIDIA 显卡使用 `ggml_cuda` 时没有这些问题。

## 如何运行

这个模型没有自己的引擎：

- thinker 就是运行 Qwen 3.5、3.6 与 3.8 模型的 `Qwen35RuntimeModel`，使用所有解码器共用的图 IR、连续批处理、前缀缓存与张量执行器。ear、
  编码预测器、编解码器与音色编码器是同一批执行器上的 `NetworkGraph` 程序，与 4B 的相同，有些尺寸不同。图片编码器就是其他 Qwen 3.5 家族
  模型所用的 `QwenVLVisionTower`。
- 一次回复是一组普通的请求，它们都以同一段对话开头：询问一轮是否结束、思考，以及每个分句各一个请求，后者的提示把到那时为止的思考作为自己的
  推理内容。带有录音的提示彼此共用一步，也与正在写的回复共用一步。用户的话之后与目前的思考之后的 delta-net 层状态会保留下来，因此每个分句
  只需读取新增的部分。
- 每次回复之后，对话会预先读到用户下一轮开始的地方。下一轮到来时，只剩这一轮本身需要读取。
- 在 Apple GPU 上，这个 thinker 的提示行使用 Metal tensor API 的 INT8 乘积（`--prompt-products f16` 使其保持浮点）；所有 Qwen 3.5 家族模型的
  delta-net 层都使用处理整段提示的 kernel。
- `SophonSpeaker` 在分句写出的同时把它们说出来，与 [4B](sophon-realtime_zh-cn.md#如何运行) 相同。

源码：`Qwen35RuntimeModel.Sophon.cs`；`TensorSharp.Models/Models/Sophon/` 中的 `SophonRealtime*.cs`、`SophonThoughts.cs`、`SophonTurns.cs`
与 `SophonVoiceEncoder.cs`；`TensorSharp.Chat/` 中的 `ThoughtfulReply.cs`、`ChatGenerationPipeline.ThoughtfulReplies.cs`、`VoiceLibrary.cs`
与 `Realtime/`。测试：`SophonV2ReplyTests`、`ThoughtfulReplyTests`、`SophonThoughtTests`、`MediaPromptsTogetherTests`、`VoiceLibraryTests`
以及 4B 的测试。得出上面各表的探针在 `eng/sophon/`。

## 限制

- **转写**里的数字可能写成阿拉伯数字，例如把 “twelve” 写成 “12”；句子里夹带的外语词可能被翻译，例如中文句子里的 “Hello” 写成“你好”。
  只[测量过](#转写)清晰的合成语音。
- **等待思考。** 需要想很久的问题，会让回复在开头一两句之后停下来（见[速度](#速度)）；设备越慢，停得越久，因为思考的速度就是 thinker 的
  速度。
- **很长的回复。** 语音回复超过 2,500 个字符后，会在当前这句话结束时停下（英语大约三分钟）。这时它的状态是 `incomplete`。
- **哪些问题需要思考**由模型自己决定。它偶尔会不经思考就回答一道难题，或者为一道简单的问题停下来想（例如“一年有多少天”）。需要思考时，哪些内容要等
  思考结束，TensorSharp 按词语判断：数字和十种语言里的“答案是”；判断、星期几和用文字写的数目只认中文和英语。
- **日期。** 如果指令里没有写今天的日期，模型可能很肯定地说出一个错误的日期：测试那天它以为是 2026 年 6 月 22 日。Web UI 和 TensorAgent 的通话会告诉它日期。
- **没有视频。** 实时对话只接受图片，聊天中的视频没有测试过。
- **由录音制作的音色**只用合成语音的安静录音测试过。用这样的音色回复时，加载的模型必须是 Sophon-Realtime（v2 或 4B）：其他模型不能用它说话。
- **其他语言。** 模型也能用德语、西班牙语、法语、意大利语、日语、韩语、葡萄牙语和俄语回答，talker 有它们的语言代码，但没有测试过。
- **单设备。** 使用 `--tp` 或 `--layer-split` 时 thinker 可以加载，但不能说话。
