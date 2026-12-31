# Checks of the pages' voice features

A tool that makes a voice from a recording on the real chat page of TensorSharp.Server.Host or TensorAgent, in a browser that nobody
sees or hears. The page's microphone says the clip that the script hands it; the server and the model are the real ones. Outputs belong
in the ignored `artifacts/`.

It needs Node 22 or later and no packages. The browser is a headless Chromium that Playwright has installed (`npx playwright install
chromium`), else an installed Chrome; `--chrome` or `CHROME` names another. It does not use the machine's microphone, so echo, noise and
the systems' permissions are not tested here.

## Voices

```bash
node eng/voice/voices.mjs --url http://127.0.0.1:5000 --clip SPEECH.wav --output artifacts/voice [--width 400 --height 780] [--keep]
```

Records the clip in the page's dialog and makes a voice of it, tries a name that is taken, makes another voice from the file, and
deletes both (`--keep` leaves them). Use a recording of a synthetic voice, or of your own, 4 to 12 seconds long. The server needs a model
that makes voices: Sophon-Realtime, v2 or the 4B.

TensorAgent's page wants its cookie: `eng/validation/TensorAgentHost` prints an entry URL with a token, which sets it (`--url`).
