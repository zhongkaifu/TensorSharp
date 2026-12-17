# GLM-5.3 Flash runtime host

Runs `TensorSharp.Server.Host` (or, with `cli` first, `TensorSharp.Cli`) with its own arguments and code, except that a GLM-5.3
Flash GGUF (`glm5next`) loads as the unified-runtime family (`Glm5NextRuntimeModel`) on **every** lane. Since stage S10 of
`docs/design/glm53flash-unified.md` the shipped hosts build the runtime family too, except on the lanes the switch holds on the
legacy `GlmDsaModel` until their gates close (`GlmDsaArchitecture.LegacyHolds`, section 7.11; empty since 2026-12-16, when
the last, multi-node ggml_cuda, was released). This tool lifts any hold, so a held lane's gates (stage S6c) still go through the real server, its
OpenAI and Ollama routes, and the CLI. It sets the internal seam `GlmDsaArchitecture.FlashDescriptorBuildsTheRuntimeFamily`
before the host's entry point runs; no option, switch or environment variable of the shipped hosts reaches it. glm-dsa GGUFs
load as before. Stage S11 deletes the holds, the seam and this tool.

Build it into the server's output directory, which holds the Web UI, the skills and the native libraries the hosts load from
their base directory:

```bash
TENSORSHARP_GGML_NO_UPDATE=1 dotnet build eng/validation/Glm5NextRuntimeHost -c Release -o TensorSharp.Server.Host/bin
H=TensorSharp.Server.Host/bin/Glm5NextRuntimeHost.dll
M=GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf

# The server (every TensorSharp.Server.Host option), the agent loop off for plain generations:
MAX_CONTEXT=16384 dotnet $H --model $M --backend ggml_cuda --layer-split 4 --port 5120 --no-multi-agent --no-skills \
    --sampling-precedence request

# The CLI (every TensorSharp.Cli option):
dotnet $H cli --model $M --backend ggml_cuda --layer-split 4 --no-skills --input prompt.txt

# An eng/ tool that loads through ModelBase (built from the same tree), e.g. the teacher-forced NLL of stage S3:
dotnet build eng/TeacherForcedNll -c Release -o out/tfnll
TENSORSHARP_LAYER_SPLIT_DEGREE=4 dotnet $H tool out/tfnll/TeacherForcedNll.dll $M ggml_cuda runs/rt corpus.txt --ctx 4608 --chunks 20
```

The first stderr line says which family loads. The legacy arm of an A/B is the shipped host on a held lane, or a build of a tree
before the switch (main 94e7ffdc) on any lane. `eng/validation/glm5next-serving-vm.sh`
runs stage S4's VM part through both (with `eng/concurrent-parity.py` and `eng/validation/multiturn-reuse.py`).
