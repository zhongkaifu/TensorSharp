# DeepSeek runtime host

Runs `TensorSharp.Server.Host` (or, with `cli` first, `TensorSharp.Cli`) with its own arguments and code, except that a
DeepSeek V4 (`deepseek4`) or V4.1 (`deepseek41`) GGUF loads as the unified-runtime family (`DeepSeek4RuntimeModel` /
`DeepSeek41RuntimeModel`) instead of the legacy `DeepSeek4Model` / `DeepSeek41Model`. Until stage S10 of
`docs/design/deepseek-unified.md` points the architecture descriptors at the runtime families, this is how the serving gates
of stage S4 (multi-turn prefix reuse with and without thinking, identical resends, concurrent requests) run through the real
server, its OpenAI and Ollama routes, and the CLI. It sets the internal seam
`DeepSeek4Architecture.DescriptorBuildsTheRuntimeFamily` before the host's entry point runs; no option, switch or environment
variable of the shipped hosts reaches it. A `--draft-model` loads the DSpark drafter onto the shared block drafter's
family-block backbone (stage S6; V4: `deepseek4-dspark`, V4.1: `deepseek41-dspark` or the 1017's `dflash` export), and V4.1's
vision tower is stage S7's (`--mmproj none`). Stage S10 deletes the seam and this tool.

Build it into the server's output directory, which holds the Web UI, the skills and the native libraries the hosts load from
their base directory:

```bash
TENSORSHARP_GGML_NO_UPDATE=1 dotnet build eng/validation/DeepSeekRuntimeHost -c Release -o TensorSharp.Server.Host/bin
H=TensorSharp.Server.Host/bin/DeepSeekRuntimeHost.dll
M=DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf

# The server (every TensorSharp.Server.Host option), the agent loop off for plain generations:
dotnet $H --model $M --backend ggml_cuda --layer-split 4 --port 5120 --no-multi-agent --no-skills --mmproj none --no-spec

# The CLI (every TensorSharp.Cli option):
dotnet $H cli --model $M --backend ggml_cuda --layer-split 4 --no-skills --multi-turn-jsonl turns.jsonl
```

The first stderr line says which family loads. On Linux and macOS, `kill -USR1 <pid>` prints one `[gcinfo]` line on stderr: the
managed heap (`GC.GetGCMemoryInfo`) and the JIT's totals, for a host-memory breakdown beside `/proc/<pid>/smaps`. The legacy arm of an A/B is the shipped host itself
(`dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll ...`), from the same build.
`eng/validation/multiturn-reuse.py` and `parallel-multiturn-webui.py` drive either.
