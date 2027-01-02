# Checks of the pages' voice features

Tools that hold a voice call with the agent, or make a voice from a recording, on the real chat page of TensorSharp.Server.Host or
TensorAgent, in a browser that nobody sees or hears. The page's microphone says the clips that a script hands it; the server, the model
and the agent's tools are the real ones. Outputs belong in the ignored `artifacts/`.

They need Node 22 or later and no packages. The browser (`--browser`) is `chrome`, a headless Chromium that Playwright has installed
(`npx playwright install chromium`; `--chrome` or `CHROME` names another), or `webkit`, macOS's own web view, which TensorAgent shows
its page in (`webkit.swift`; it needs Xcode's command-line tools), or `app`, TensorAgent itself on a Mac (see below). None of them uses
the machine's microphone or loudspeaker, so echo, noise and the systems' permissions are not tested here.

## Calls

```bash
node eng/voice/call.mjs --url http://127.0.0.1:5000 --script calls.json --output artifacts/calls [--only NAME,NAME] [--times 3] [--shots] [--sound] [--browser webkit]
```

`calls.json` lists calls. Each has a name and steps, which run one after another; paths are relative to the file:

```json
[
  { "name": "headline", "steps": [
    { "say": "hello.wav" }, { "wait": "quiet" },
    { "say": "open-example-com.wav" }, { "wait": "agent" }, { "wait": "done", "seconds": 240, "shot": "done" },
    { "say": "thanks.wav" }, { "wait": "quiet" }, { "hangup": true } ] }
]
```

| Step | What it does |
|---|---|
| `say` | The user says a clip (any audio file that the browser reads); the next step begins when it has ended. With `answer`, a regular expression, what the voice says before the user's next clip has to match it: `".{300}"` asks for a story instead of its announcement |
| `wait` | `speaking`: the voice speaks; `quiet`: it has nothing more to say; `agent`: the agent works; `done`: neither speaks nor works. `seconds` is the longest |
| `pause` | So many seconds pass: a `say` after it can fall into the voice's words |
| `attach` | The user attaches a file, which goes with what they `type` in the same step or a later one |
| `type` | The user types and sends a text during the call |
| `shot` | Beside another step: a picture of the page after it (with `--shots`) |
| `hangup` | The user hangs up |

A line for each call says how long after each of the user's clips the voice was heard, and for how long a player would have stood still
because speech came later than it was played, in all and at once. A voice that says nothing for more than 15 seconds in the middle of an
answer fails the call (`--silence SECONDS`): one that thinks for long says so. So does one that takes more than twice as long as its words
usually do: a voice that draws them out. Nothing else is judged of what the voice says but the `answer` that a step asks for: read the rest. `NAME.json` has everything with its time: what went over the call's connection, what the
bar showed, what the agent was asked and answered and which tools it used, the chat's messages, and errors of the page. Each `all audio` in
it lists where the voice stood still, as `[seconds into the answer, for how long, how loud the quieter side of it is]`: in `stands` for a
player that plays each piece as it comes, in `dry` for the page's own, or TensorAgent's loudspeaker. With `--sound`
`NAME.wav` is the call as the user hears it, themselves on the left and the voice on the right.

TensorAgent's page wants its cookie: `eng/validation/TensorAgentHost` prints an entry URL with a token, which sets it (`--url`).

### In TensorAgent itself

A web view in a Mac app has no microphone of its own: the app gives the page its sound. To hold the calls in the real app:

```bash
CONFIGURATION=Release TensorAgentTestHooks=true TensorAgent/scripts/build-mac.sh
```

```bash
node eng/voice/call.mjs --browser app --app PATH/TensorAgent.app --home FOLDER --model CATALOG-ID --script calls.json --output artifacts/calls
```

`TensorAgentTestHooks` lets a script drive the app and must not be in a build that is given to anybody. `FOLDER` is the app's home, so
that its chats, settings and models are apart from your own; the model has to be in `FOLDER/Library/Caches/TensorAgent/models/CATALOG-ID`
already, and the clips are WAV files of 24 kHz, mono, 16 bits. The app's window opens on the screen for as long as the calls last; there are
no pictures of it (`--shots`). It opens no microphone, hears the script's clips instead, and plays at volume 0. Its log is `app.log` beside
the results.

With `--aloud` the calls are held with the Mac's own microphone and loudspeaker, for which macOS asks: this shows whether the voice hears and
interrupts itself in a room. The clips come on top of what the microphone hears, and with `--sound` the left side of `NAME.wav` is what the
session was sent.

On macOS `say` makes clips in many languages:

```bash
say -v Samantha -o hello.aiff "Hello, who are you?" && ffmpeg -i hello.aiff -ar 24000 -ac 1 hello.wav
```

## Voices

```bash
node eng/voice/voices.mjs --url http://127.0.0.1:5000 --clip SPEECH.wav --output artifacts/voice [--width 400 --height 780] [--browser webkit] [--keep]
```

Records the clip in the page's dialog and makes a voice of it, tries a name that is taken, makes another voice from the file, and
deletes both (`--keep` leaves them). Use a recording of a synthetic voice, or of your own, 4 to 12 seconds long. The server needs a model
that makes voices: Sophon-Realtime, v2 or the 4B.
