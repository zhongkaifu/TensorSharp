# Voice calls with the agent

[English](voice_calls.md) | [中文](voice_calls_zh-cn.md)

In the Web UI and in TensorAgent you can call the chat's agent as on the phone. You speak whenever you like, it answers
at once, and you can interrupt it at any time. What you want done it hands to the agent, which works in the same chat with
the same tools as for a typed message: files and code, [skills](agent_skills.md), [MCP servers](mcp.md) such as a
[browser](playwright_agent.md) or [this computer's programs](computer_use.md). While the agent works you go on talking: ask
how far it is, change the task, or have it stop. The voice tells you the result, and all of it stands in the chat as text.

Everything runs on the machine that TensorSharp runs on. No sound leaves it, and none is kept: the recordings are deleted
when the call ends, and where the program was ended before that, when it starts the next time.

## What it needs

- **A model that holds spoken conversations.** [Sophon-Realtime v2 29B](models/sophon-realtime-v2.md) hears, thinks while
  it speaks, and can use the agent. It is the one to use: 23.0 GB with Q4_K_M, for a Mac with 48 GB or a GPU with 24 GB.
  Any other model that hears and speaks ([Sophon-Realtime-4B-Flash](models/sophon-realtime.md),
  [LFM3-Omni](models/lfm3.md)) can be called too, but with the 4B you can only talk: it calls no functions in a spoken
  conversation, so it has no agent.
- **A microphone.** A browser gives a page the microphone only at `localhost` or over HTTPS. For a server on another
  machine use an SSH tunnel (`ssh -L 5000:localhost:5000 …`) or a proxy with HTTPS. TensorAgent uses the microphone of the
  Mac, iPhone or iPad itself and asks for the permission at the first call.

## Calling

**Web UI.** Start the server with a model that can be called, open the page, and click **📞 Call** above the message box:

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-v2-29b-q4.json
```

**TensorAgent.** Choose *Sophon-Realtime v2 29B* under **☰ → Models** and tap the telephone beside the message box.

The button is there only while such a model is loaded. A bar shows what happens (listening, thinking, speaking, and what
the agent is doing), with one button for the microphone and one to hang up.

| | |
|---|---|
| **Speak at any time** | A pause is not the end of your turn: the model judges from what it hears whether you have finished. If you speak while it does, it stops, and it knows how much of its answer you heard. A short "mm-hm" does not stop it |
| **Give the agent work** | "Make a file called shopping list with milk, eggs and bread." "Open example.com and tell me the headline." The voice says that it is on it and passes your request on in full |
| **Go on meanwhile** | Talk about something else, ask "How is it going?", add "and two bottles of soy sauce", or say "stop". What you add reaches the agent between two steps of its work |
| **Read along** | The chat shows what was said in the order in which it was said: your words, then the answer. In a longer turn yours appear while you speak; the last ones, and those of a short turn, in the first seconds of the answer. A little later a word of yours may still be put right |
| **Hear the result** | The voice says it in one to three sentences. Tables, code, links and files are in the chat. If the agent needs to know something, the voice asks you |
| **Type and show** | What you type or paste during a call is read by the voice. Pictures too, if the model sees. Other files are for the agent, and so is what has no answer yet when the call ends |
| **Hang up** | The agent finishes what it has begun, and then does what else you asked for. The next call in the chat knows what was said and what the agent is doing |

The voice answers in the language you have just spoken, and follows when you change it. It was tested in Chinese and English.
The chat's choices hold for its calls: the skills and MCP servers that are switched on, and the voice, which can be
[one made from a recording](models/sophon-realtime-v2.md#voices-from-recordings).

## If it does not go well

- **It interrupts itself or answers its own words.** The microphone hears the loudspeaker. The browser and TensorAgent
  remove that echo, but not perfectly in every room: use headphones or lower the volume. This removal needs the first
  words of a call to adapt. During the first two seconds of its voice, therefore, it takes about a second of speech to
  interrupt it, not a short "stop".
- **It breaks off when somebody else speaks.** It cannot tell voices apart. Switch the microphone off in the bar while you
  talk with others.
- **It pauses in the middle of an answer.** It thinks before it states what it has to work out, and says that it is still
  thinking while that takes long. A sum or a date took [6 s on an A40 and 15 s on an M5 Pro](models/sophon-realtime-v2.md#voice-calls),
  and up to 39 s there.
- **The voice breaks off.** The computer has to write the answer and speak it in the time in which you hear it, and a Mac has
  little to spare for that. Close what else keeps its GPU busy, such as a game, a video editor or another model. When the
  voice has broken off within a word for 0.1 s or longer, TensorSharp's log says how often and for how long.
- **The agent stops before it is done.** A step of its work has reached the limit of a reply, its thinking included. It then
  goes on with less thinking or in smaller steps, and when that does not help, the voice says what is done so far and asks
  whether it is to go on. More room helps: `--max-tokens` on the server, which has no limit without it, or *Reply output limit* in
  TensorAgent's settings.
- **The button is missing.** The loaded model cannot be called.
- **The first answer in TensorAgent is slow.** Once a model is loaded, the app has it read what every call begins with. The
  first time that takes a Mac about ten seconds, and a call within them waits for it. The result is kept on the disk, so
  later starts are ready at once.

## Limits

- One call at a time in a page. Several pages can call at the same time; they share the GPU.
- Before it sends, buys, deletes or publishes anything, the voice makes sure that you want just that. That is an
  instruction to the model, not a lock. What the tools themselves refuse is in [their guides](computer_use.md#what-it-does-not-do).
- Everyone who can open the page can call, and with a call use the tools that are switched on.

## For developers

The page holds the call; the server has no notion of one. Two things run beside each other:

1. **The voice** is a live conversation on
   [`/v1/realtime`](../TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime) with three functions:
   `ask_agent`, `check_agent` and `stop_agent`.
2. **The agent** is an ordinary turn of [`/api/chat`](../TensorSharp.Server.Host/API_EXAMPLES.md), which the page starts when
   the voice asks for it. A turn that is running already, begun by a message or by an earlier call, is the call's too. Its
   answer goes back to the voice as the result of `check_agent`.

[API_EXAMPLES.md](../TensorSharp.Server.Host/API_EXAMPLES.md#voice-calls) has the routes: `POST /api/voice/call` describes the
session and all that goes between the two, `POST /api/chat/add` says more to a running turn, and `calls` in `/api/models` says
whether the model can be called. The page's part is [`voice.js`](../TensorSharp.Chat/WebUi/voice.js), the same in both programs.

Requests of a live conversation go before all others: with an agent at work the voice waits for at most the step that is
running, and while it has less than half a second of speech left the agent pauses, except for
[one step in 64](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#which-prompt-a-step-computes). On a Mac that is most of the time
that the voice speaks. The model reads its prompts ahead: those that every call begins with at the server's start, and what
was said since the last answer while you are still speaking.

[`eng/voice/call.mjs`](../eng/voice/README.md) holds calls from a script, in a browser that nobody sees or in the Mac app, and
measures them.
