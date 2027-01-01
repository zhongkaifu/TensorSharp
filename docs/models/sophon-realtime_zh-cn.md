# Sophon-Realtime-4B-Flash（`qwen3`）

[← 返回模型索引](README_zh-cn.md) | [English](sophon-realtime.md)

Adventists AI 的 Sophon-Realtime-4B-Flash 用中文和英文进行语音对话。它直接听用户的声音，不先转写成文字；从听到的内容判断用户
是否已经说完；回复一边写一边说。用户随时可以打断它。更大的后继型号 [Sophon-Realtime v2 29B](sophon-realtime-v2_zh-cn.md) 还能边想边说、
看图片、写下用户说的话，并调用函数。

它由三部分组成，在同一块设备上一起运行：

- **thinker**：微调过的 Qwen3-4B，负责写回复。作为模型加载的 GGUF 就是它；
- **ear**：Qwen3-ASR 的音频编码器加一个投影器，把语音变成 thinker 的输入行。`--mmproj` 指定的就是它；
- **talker**：微调过的 Qwen3-TTS 解码器，带编码预测器（code predictor）与编解码器（codec），把文本说出来。TensorSharp 会在
  ear 旁边找到它和音色文件。从录音中提取音色的编码器也在它的文件里。

| 属性 | 值 |
|---|---|
| GGUF 架构 | `qwen3`（thinker）。其他稠密 Qwen3 文本模型也用同一个类加载，按文件写明的位置缩放（linear 或 YaRN）和模板的思考方式（混合、Instruct 或 Thinking）运行 |
| 模型类 | 共享解码运行时上的 `Qwen3Model`；ear、talker、编码预测器与编解码器位于 [`TensorSharp.Models/Models/Sophon/`](../../TensorSharp.Models/Models/Sophon/) |
| 输入 | 文本；语音：在 `/v1/realtime` 上为实时流，在其他路由上为 WAV、MP3 或 Ogg Vorbis 片段 |
| 输出 | 文本；24 kHz 语音 |
| 语言 | 中文、英文 |
| 音色 | `chelsie`（默认）与 `brand`，各有一个中文向量和一个英文向量；以及[由录音制作的音色](sophon-realtime-v2_zh-cn.md#用录音制作音色) |
| 实时对话 | [`/v1/realtime`](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime)，即 WebSocket 上的 OpenAI Realtime 协议 |
| 思考 | `<think>`，不请求则关闭 |
| 工具调用 | 协议可用，但这个 4B thinker 没有为此训练过（见[限制](#限制)） |
| 现成配置 | [`config/sophon-realtime-4b-flash.json`](../../config/sophon-realtime-4b-flash.json)（thinker 为 Q8_0）、[`config/sophon-realtime-4b-flash-q4.json`](../../config/sophon-realtime-4b-flash-q4.json)（Q4_K_M） |
| TensorAgent | `sophon-realtime-4b-flash-q8-0`（实验性，24 GB 档） |
| 许可证 | 权重与代码均为 Apache-2.0 |

## 运行

配置在首次运行时下载固定版本的文件（9.2 GB），并核对 SHA-256。

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-4b-flash.json
```

服务随即提供：

- `ws://localhost:5000/v1/realtime` 上的实时对话。OpenAI 的 SDK 与 Microsoft.Extensions.AI 的 `IRealtimeClient` 无需改动即可
  连接，见 [C# 与 Python 示例](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime)；
- `/v1/audio/speech` 上的语音合成；
- `/v1/chat/completions`、`/v1/responses` 与 Web UI（**Speak replies**）中的语音提问和语音回复；
- 用录音制作音色，方法与 [v2](sophon-realtime-v2_zh-cn.md#用录音制作音色) 相同：3 到 12 秒的录音就能制作一个有名称的音色。只能使用你自己的
  声音，或者声音的主人已经同意你使用的声音。两个模型都能用对方制作的音色说话。

从文件读入一个问题，把回答写入另一个文件：

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/sophon-realtime-4b-flash.json --audio question.wav --speech-out reply.wav
```

不带 `--input` 时，音频片段就是用户说的话，由模型回答；带 `--input` 时，文本与片段合成一轮。在 Web UI 与 TensorAgent 中，不带文字发送的
录音也是如此。

在 Web UI、TensorAgent 与 CLI 中（包括打字聊天），模型使用原项目的系统提示，代替其他模型会得到的技能与工具。排在那 6,000 个 token 的
英文之后时，45 个中文问题中有 23 个得到了英文回答；而在自己的提示下，它不会调用任何工具（见[限制](#限制)）。对话要求使用技能时
（在页面上选中、`--skill`、`/skill`）、带有只有工具才能打开的图片或 Office 文件时，或在 CLI 中要求使用工具时（`--code-exec`、`--tools`、`--mcp`），
模型得到技能与工具，但没有这个提示。给出自己的系统提示（`--system`，替换模型的提示）时也是如此。页面上勾选的 MCP 服务器（默认全部勾选）不算
要求使用工具：不论页面上显示几个，它们只在上述对话中可用。HTTP API 只在请求语音回复时加上这个提示。

配置没有指定后端：Mac 上使用 `ggml_metal`，有 NVIDIA GPU 的机器上使用 `ggml_cuda`。在 NVIDIA 上，这个模型请优先用
`ggml_cuda`，而不是直连的 `cuda` 后端（见[速度](#速度)）。

## 文件

| 部分 | 文件 | 大小 | 来源 |
|---|---|---:|---|
| Thinker，Q8_0 | `Sophon-Realtime-4B-Flash-Q8_0.gguf` | 4.28 GB | [Xylolabs/Sophon-Realtime-4B-Flash-GGUF](https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF) |
| Thinker，Q4_K_M | `Sophon-Realtime-4B-Flash-Q4_K_M.gguf` | 2.50 GB | 同上 |
| Ear | `ear/ear.safetensors` | 0.39 GB | [adventists-ai/Sophon-Realtime-4B-Flash-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-MLX) |
| 音色 | `voices/{chelsie,brand}_{zh,en}.npy` | 33 KB | 同上 |
| Talker | `talker/model.safetensors` | 3.86 GB | [adventists-ai/Sophon-Realtime-4B-Flash](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash) |
| 编解码器 | `talker/speech_tokenizer/model.safetensors` | 0.68 GB | 同上 |

safetensors 按发布时的原样读取，不做任何转换。可以保留上面的文件夹，也可以把所有文件放在同一个文件夹里，命名为
`ear.safetensors`、`talker.safetensors`、`speech_tokenizer.safetensors`、`chelsie_zh.npy`……（配置就是这样做的）。主仓库里的
`.pt` 音色同样可用。只有 ear 时，模型能听、能写，日志会说明语音缺了哪个文件。

**选哪个 thinker。** 内存够用就选 Q8_0。在 80 段录制的对话上，Q8_0 的 thinker 有 99% 的时候选出与原始 BF16 权重相同的下一个词，
Q4_K_M 为 93%。原始回复的平均负对数似然：BF16 为 0.221，Q8_0 为 0.222 到 0.224，Q4_K_M 为 0.261。

**内存。** 权重在 Q8_0 下约 7 GB，在 Q4_K_M 下约 5.2 GB；对话每个 token 另占 147 KB，用户说一秒话约为 6 个 token。talker 在加载时
重新量化为 Q8_0；它的编码预测器和编解码器保持 F16。

## 一次实时对话

客户端打开 `/v1/realtime`，不间断地发送麦克风的声音（包括静音），并播放收到的声音。规则与原项目一致：

- **一轮何时结束。** 用户停下来时，会询问模型：用户是说完了、还在说、只是在附和，还是在犹豫。停顿 0.2 秒时询问第一次，之后在
  0.35、0.5、0.8、1.3 和 2.0 秒各问一次；越往后，结束这一轮所需的概率越低（从 95% 降到 25%）。静音满 2 秒，这一轮无论如何都会结束。
- **提前准备回复。** 每次停顿 0.1 秒后就开始生成回复，但在确定这一轮已经结束之前不发出。如果用户在结束后 2 秒内又接着说，
  这个回复会被丢弃，前后两部分合成一轮。
- **打断模型。** 一听到用户说话，回复就停止，对话中只保留用户已经听到的部分。简短的“嗯嗯”不算打断：模型能认出它，并从停下的地方
  继续说。
- **语言。** 知道语言就请指明：`audio.input.transcription.language` 或 `audio.output.language`，在 Microsoft.Extensions.AI 中是
  `TranscriptionOptions.SpeechLanguage`。它决定系统提示的语言，以及询问“是否说完”时所用的语言。没有指明时使用原项目的英文提示，在它之下
  模型用用户自己的语言回答：497 个中文与英文测试问题全部如此。
- **换语言。** 模型自己会沿用对话的语言：两轮另一种语言之后，102 个问题中有 58 个用那种语言回答，再下一轮也常常如此。因此在开始生成回复的
  同时，TensorSharp 还让模型单独对这一轮话开始一个回复，由此得知它听到的是哪种语言。如果与上一次回复的语言不同，就在这一轮旁边加上一句
  `(The user is speaking English now.)` 之类的说明，并重新开始生成：之后 102 个中只有 2 个用错语言。这句说明在以后的提示中一直留在那一轮旁边；
  用户换回原来的语言时，也会有一句。没有换语言的一轮因此在 M5 Pro 上晚约 40 毫秒得到回答，被一轮话末尾的停顿所掩盖。中文、英文、日文与韩文
  有这样的说明。指明语言或自己给出指令时，不会这样做。
- **指令**（`instructions`）会替换原项目的系统提示。不给指令时，模型得知自己是 Sophon、回复会被说出来，因此回答简短，也不带 markdown。

客户端可以用 `turn_detection` 改变这些行为：`server_vad` 加上 `silence_duration_ms` 时只按静音结束一轮，`null` 则由客户端自己决定。
细节见[协议说明](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime)。

## 质量

参照物是原项目自己的服务（提交 `a236102c1afa`；vLLM 与 vLLM-Omni），使用发布的 BF16 权重，运行在 NVIDIA A40 上；它的编码器和 talker
则在 PyTorch 中运行。

**Ear。** 输出行与参照（F32）的相对 L2 距离，共六段 1 到 31 秒的音频：

| 后端 | 距离 | 编码一段 2 秒音频 |
|---|---:|---:|
| `ggml_metal`（M5 Pro） | 0.6-1.2e-3 | 10.1 ms |
| `mlx`（M5 Pro） | 1.4-4.2e-3 | 20.3 ms |
| `ggml_cuda`（A40） | 0.65-1.7e-3 | 6.5 ms |
| `cuda`（A40） | 0.57-1.4e-3 | 10.3 ms |
| `ggml_vulkan`（A40） | 0.65-0.95e-3 | 14.4 ms |
| `ggml_cpu`（M5 Pro） | 1.4-2.1e-6 | 99 ms |
| `cpu`（M5 Pro） | 3e-6 | 138 ms |

**一轮的结束。** 在关于录制停顿的 132 次询问中，Q8_0 的 thinker 与 BF16 判断不同的次数：阈值为 50% 时 1 次，35% 时 3 次，25% 时
没有；Q4_K_M 依次为 2、5、2 次。凡是 BF16 没有当作附和的，两者也都没有。

**回复。** 通过 HTTP 发送的语音提问，每个提示的 token 数都与参照相同。贪心解码时，Q8_0 的 thinker 在 `ggml_metal`、`ggml_cuda` 与
`ggml_vulkan` 上对 19 个问题中的 16 个给出与 BF16 参照逐字相同的回复，在 `cuda` 上为 17 个；Q4_K_M 为 20 个中的 7 个。其余的回复开头相同，
在两个词几乎同样可能的地方分开。

**语音。** Q8_0 talker 的隐藏行与参照的余弦相似度为 0.9997 到 0.9999。让 Whisper medium 把说出的内容写下来，与文本不一致的比例为：

| 语音 | 英文单词 | 汉字 |
|---|---:|---:|
| 单独运行 talker，`ggml_cuda`、`cuda` 与 `ggml_vulkan` 各自 | 0.00%（共 163） | 0.99%（共 404） |
| 实时对话，TensorSharp | 0.93% | 2.99% |
| 实时对话，参照 | 未测量 | 3.21% |

中文的差异大多是数字写法不同和同音字，两边都是如此。

每一百个回复里有几个，talker 会错过文本的结尾，继续输出静音，参照中最长达 16 秒。TensorSharp 在最后一个声音之后两秒结束回复。词与词
之间的停顿从没有这么长：测得的最长一次是 1.4 秒。

## 速度

每次一个对话，thinker 为 Q8_0。“实时”指从用户的最后一个字到听见回复的第一个声音，依次为一段中文对话的四个问题。第二个问题在模型听来像是
还有下文，所以它会等，原项目自己的服务也是如此。“HTTP”指从请求到第一个文字、到第一个声音的时间，为 21 个语音提问的中位数。

| 服务 | 实时，秒 | HTTP，毫秒 | 生成语音的速度，实时倍数 |
|---|---|---:|---:|
| A40，`ggml_cuda` | 0.29、1.46、0.47、0.35 | 93 / 169 | 4.8-6.2 |
| A40，`ggml_vulkan` | 0.45、0.96、0.38、0.36 | 121 / 230 | 4.5-5.2 |
| A40，`cuda` | 0.36、1.96、0.78、0.45 | 96 / 221 | 2.4-3.2 |
| A40，原项目自己的服务 | 0.39、2.43、0.58、0.46 | 116 / 377 | |
| M5 Pro，`ggml_metal` | 0.31、1.96、0.31、0.32 | 40 / 152 | 3.5-3.7 |
| M5 Pro，`mlx` | 0.40、1.26、0.37、0.40 | | 1.7-2.3 |
| M5 Pro，`ggml_cpu` | 0.73、1.96、0.81、0.87 | | 1.0-2.5 |

**同时进行多个对话。** 同时说出的回复共用 talker 的每一步：四个一起时，`ggml_cuda` 每秒生成 10 到 15 秒的语音，`ggml_metal` 为 10 秒，
而 `cuda` 只有 4.4 到 5.9 秒。四个实时对话同时进行时，在 `ggml_cuda` 与 `ggml_metal` 上，用户听到的声音中没有超过 0.04 秒的间断；在
`ggml_vulkan` 上，16 个回复中有 3 个出现最长 0.5 秒的间断；在 `cuda` 上间断最长 1.4 秒，因此 `cuda` 一次只适合一个对话。

**实际占用的内存。** A40 上四个对话同时进行之后：`ggml_vulkan` 15.1 GB，`ggml_cuda` 16.4 GB，`cuda` 21.0 GB。Mac 上服务进程占用：
`ggml_metal` 8.8 GB，`mlx` 7.8 GB，`ggml_cpu` 13 GB，后者除了文件本身，还按自己的布局保存一份权重。

**在 Vulkan 上第一次启动**时，语音要晚大约 12 秒才能就绪：驱动需要编译着色器，编译结果会留给以后的启动使用。

## 如何运行

这个模型没有自己的引擎：

- thinker 是一个 `StandardDecoderModel`，使用所有解码器共用的图 IR、连续批处理、前缀缓存与张量执行器。ear、编码预测器、编解码器与音色编码器
  是同一批执行器上的 `NetworkGraph` 程序。编解码器的 SnakeBeta 激活函数是图运算 `Snake`，每个执行器都实现了它。
- ear 每次编码 8 秒，并记住最近编码过的内容，因此用户继续说话时，只需重新编码最后的 8 秒。
- 语音轮次就是一个提示，其中的 `<|audio|>` 位置填入 ear 的输出行，每 160 ms 一行。询问一轮是否结束，是一个只有提示的请求，答案从最后的
  logits 读出，因此它会与引擎正在做的其他工作合批。
- `SophonSpeaker` 按轮推进。每一轮把所有有文本可读的回复各推进一个 80 ms 的帧：talker 的一步、预测器的 15 个编码、编解码器。thinker 写作
  期间，它的步骤与这些轮次交替使用设备，所以回复能边写边说，多个对话也共用每一轮。
- 中文和英文文本里的数字先写成文字再交给 talker（`SpokenNumbers`），客户端收到的文字仍是数字。直接给数字时，talker 说完最后一个词后有时停不下来，
  最长多说 15 秒：v2 的 talker 把九个简短的算式读了 720 次，有 64 次如此；数字写成文字后，2,240 次里有 1 次。
- 服务端口打开并空闲 2 秒之后，服务会构建 ear 与 talker 的程序，这样第一个对话就不必等待。

源码：`TensorSharp.Models/Models/Qwen3/` 中的 `Qwen3Model.cs` 与 `Qwen3Model.Sophon.cs`；ear、talker 与关于一轮是否结束的询问在
`TensorSharp.Models/Models/Sophon/`；对话逻辑在 `TensorSharp.Chat/Realtime/`；协议在 `TensorSharp.Server/ProtocolAdapters/OpenAIRealtime*.cs`。
测试：`Sophon*Tests`、`Realtime*Tests`、`OpenAIRealtimeProtocolTests` 与 `LiveReplyTests`。得出上面各表的探针在 `eng/sophon/`；
`eng/validation/MeaiRealtimeProbe` 用 Microsoft.Extensions.AI 的客户端测试一个运行中的服务。

## 限制

- **不提供用户的转写。** 让模型把听到的内容写下来时，23% 的字是错的，所以请求输入转写会得到 `transcription_not_supported`。原项目为此
  另外运行一个语音识别模型。
- **工具。** 原项目说明这个 4B thinker 不支持工具调用。客户端的函数会提供给模型，它的调用也会被解析，但在原项目的提示下，或在任何说明
  “回复会被说出来”的提示下，24 个需要用到函数（共三个）的问题它一次也没有调用。没有提示时，语音提问有 11 个、文字提问有 16 个调用了正确的
  函数。需要工具时请换用其他模型。
- **知识。** 它是一个 4B 模型。需要答案准确时，原项目建议使用其更大的模型。知识库按用户输入的文字检索；语音提问没有文字，因此检索不到内容。
- **时间。** 它不知道现在几点，被问到时多半回答听不见你说话：中文 30 次中有 19 次，英文 30 次中有 25 次；原项目的服务对同样的录音也给出同样的
  回答。在自己的指令中写明时间之后，90 次回答全部说对了。
- **由录音制作的音色**只用合成语音的安静录音测试过（见[测量结果](sophon-realtime-v2_zh-cn.md#用录音制作音色)）。
- **其他语言。** talker 还有德语、西班牙语、法语、意大利语、日语、韩语、葡萄牙语和俄语的语言代码。这些代码会传给它，但效果没有检查过。
- **声音标签。** 回复中可能带有 `[laughter]` 或 `<strong>…</strong>` 这样的标签。它们影响说话的方式，并留在转写文本里；显示时请自行去掉。
- **单设备。** 使用 `--tp` 或 `--layer-split` 时 thinker 可以加载，但不能说话。
- **图像。** 发布的 4B 模型不接受图像，尽管它的系统提示说它看得见。[v2](sophon-realtime-v2_zh-cn.md#图片) 可以。
